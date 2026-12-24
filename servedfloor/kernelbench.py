"""Grouped-MoE, decode-attention, and batched-GEMM micro-benchmarks for servedfloor-collect.

Each implementation is probed once per shape on its smallest case; one that cannot run is skipped with the recorded
reason, never retried.  Records (docs/measurement-records.md): `moe`, `attn`, `attn_prefill`, `bmm`, and `bench_skipped` for
what was left out.  The PyTorch implementations (`moe_torch`, `attn_sdpa`, `attn_indexer_torch`, `bmm_bf16`) run anywhere,
including on the CPU as a smoke test; AITER and vLLM implementations only where those packages import and accept the
call.  When `graph_replay=True` on a GPU, each benchmarked callable is captured as a chain of calls in a CUDA/HIP graph
and timed by replaying the graph, removing Python and eager-launch overhead.
"""

from __future__ import annotations

import inspect
import math
import time

BLOCK = 128


def _skipped(section: str, what: str, reason: str, **fields) -> dict:
    """`fields` (family/experts/n/k) identify the skipped unit so a table never has to parse `what`."""
    return {"type": "bench_skipped", "section": section, "what": what, "reason": str(reason)[:300]} | {
        k: v for k, v in fields.items() if v is not None}


def _free_bytes(b) -> float:
    if b.cuda:
        try:
            return float(b.torch.cuda.mem_get_info()[0])
        except Exception:
            pass
    return 4e9 if not b.cuda else 16e9


def _time_fn(b, fn, graph_replay: bool = False, chain: int = 8, fns: list | None = None) -> float:
    """Seconds per call: eager via `b.time(fn)`, or captured as `chain` chained calls in one CUDA/HIP graph.

    When `fns` has multiple callables (e.g. rotated cold-MALL weight slots), consecutive calls rotate across them.
    """
    call_list = fns if (fns and len(fns) > 1) else None
    if not (graph_replay and b.cuda):
        if call_list is None:
            sec, _ = b.time(fn)
            return sec
        idx = [0]

        def rotated():
            f = call_list[idx[0] % len(call_list)]
            idx[0] += 1
            return f()

        sec, _ = b.time(rotated)
        return sec
    torch = b.torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        if call_list is not None:
            for f in call_list:
                f()
        else:
            for _ in range(3):
                fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for j in range(chain):
            (call_list[j % len(call_list)] if call_list is not None else fn)()
    torch.cuda.current_stream().wait_stream(s)
    sec, _ = b.time(g.replay)
    return sec / chain


def _balanced_zipf_ranks(n_exp: int, local_routed: int, alpha: float) -> list[int]:
    """Assign Zipf popularity ranks 1..n_exp across EP shards so `[0, local_routed)` gets ~1/EP routing mass
    with a representative hot-to-cold Zipf tail instead of concentrating all hot experts on rank 0."""
    ep = max(2, round(n_exp / max(1, local_routed)))
    base_cap = n_exp // ep
    rem = n_exp % ep
    caps = [local_routed]
    left = n_exp - local_routed
    for bi in range(1, ep):
        c = min(left, base_cap + (1 if bi < rem else 0)) if bi < ep - 1 else left
        caps.append(max(0, c))
        left -= caps[-1]
    buckets: list[list[int]] = [[] for _ in range(ep)]
    sums = [0.0] * ep
    for r in range(1, n_exp + 1):
        w = float(r) ** (-alpha)
        best = min((bi for bi in range(ep) if len(buckets[bi]) < caps[bi]), key=lambda bi: (sums[bi], bi))
        buckets[best].append(r)
        sums[best] += w
    out: list[int] = []
    for bkt in buckets:
        out.extend(bkt)
    return out


def _shift_local_routed_ids(b, ids, shift: int, local_routed: int):
    """Cyclically permute routed expert IDs in `[0, local_routed)` by `shift` while leaving fused-shared
    IDs (`>= local_routed`) and remote EP IDs untouched, preserving routing skew and distinct count."""
    if shift == 0 or local_routed <= 1:
        return ids
    return b.torch.where(ids < local_routed, (ids + shift) % local_routed, ids)


# ------------------------------------------------------------------------------------------------ routed experts
def routing(b, tokens: int, experts: int, top_k: int, seed: int = 0, shared_fused: int = 0,
            distribution: str = "uniform", zipf_alpha: float = 1.1, local_experts: int | None = None):
    """Top-k routing: (router logits [T, E], ids [T, k], weights [T, k], distinct local experts touched).

    `distribution`: `"uniform"` (default) or `"powerlaw"` / `"zipf"` (hot-expert Zipfian sampling via Gumbel-top-k
    with exponent `zipf_alpha`, matching skewed real-world MTP/DSpark expert popularity).
    When `shared_fused > 0` (e.g. GLM-5.3 with AITER fused shared experts: E=257, top_k=9, shared_fused=1), routes
    `top_k - shared_fused` routed experts and deterministically appends the `shared_fused` shared expert IDs with
    weight 1.0 (placed inside `[local_experts - shared_fused, local_experts)` under EP > 1 so they stay local).
    When `local_experts` is given (< `experts`, EP > 1), routes over all `experts` (`global_experts`), balances
    Zipf ranks across EP shards (~1/EP local mass), and counts distinct experts landing in `[0, local_experts)`.
    """
    if distribution not in ("uniform", "powerlaw", "zipf"):
        raise ValueError(f"unsupported routing distribution {distribution!r} (expected 'uniform', 'powerlaw', or 'zipf')")
    torch = b.torch
    g = torch.Generator(device="cpu").manual_seed(seed + tokens)
    is_ep = local_experts is not None and 0 < local_experts < experts

    def _draw_logits(n_exp: int, local_n: int | None):
        u = torch.rand(tokens, n_exp, generator=g).clamp_(min=1e-7, max=1.0 - 1e-7)
        if distribution in ("powerlaw", "zipf"):
            if local_n is not None and 0 < local_n < n_exp:
                ranks = torch.tensor(_balanced_zipf_ranks(n_exp, local_n, float(zipf_alpha)), dtype=torch.float32)
            else:
                ranks = torch.arange(1, n_exp + 1, dtype=torch.float32)
            log_p = -float(zipf_alpha) * torch.log(ranks)
            # Gumbel-top-k samples top-k without replacement proportional to p_i = i^(-alpha).
            gumbel = -torch.log(-torch.log(u))
            return (log_p.unsqueeze(0) + gumbel).to(b.dev)
        return u.to(b.dev)

    if shared_fused > 0 and shared_fused < experts and shared_fused < top_k:
        r_e = experts - shared_fused
        r_k = top_k - shared_fused
        local_routed = (local_experts - shared_fused) if (is_ep and local_experts > shared_fused) else None
        logits = _draw_logits(r_e, local_routed)
        rw, rids = torch.topk(logits, r_k, dim=-1)
        rw = torch.softmax(rw, dim=-1).to(torch.float32)
        if local_routed is not None:
            # Place local fused shared experts at [local_routed, local_experts) and shift remote routed IDs up.
            rids = torch.where(rids >= local_routed, rids + shared_fused, rids)
            sids = torch.arange(local_routed, local_experts, device=b.dev, dtype=rids.dtype).unsqueeze(0).expand(tokens, -1)
        else:
            sids = torch.arange(r_e, experts, device=b.dev, dtype=rids.dtype).unsqueeze(0).expand(tokens, -1)
        sw = torch.ones((tokens, shared_fused), device=b.dev, dtype=torch.float32)
        ids = torch.cat([rids, sids], dim=-1).contiguous()
        w = torch.cat([rw, sw], dim=-1).contiguous()
    else:
        logits = _draw_logits(experts, local_experts if is_ep else None)
        w, ids = torch.topk(logits, top_k, dim=-1)
        w = torch.softmax(w, dim=-1).to(torch.float32)
    if is_ep:
        local_ids = ids[ids < local_experts]
        distinct = int(local_ids.unique().numel()) if local_ids.numel() else 0
    else:
        distinct = int(ids.unique().numel())
    return logits, ids, w, distinct


def _randn_into(b, shape, dtype, chunk_bytes=256 << 20):
    """A tensor of N(0, 0.02) values created directly in `dtype`, filled in slices of the first axis through a bf16
    staging buffer of at most `chunk_bytes`: no float32 copy of the whole weight is ever alive."""
    torch = b.torch
    out = torch.empty(*shape, device=b.dev, dtype=dtype)
    per = max(1, math.prod(shape[1:]))
    step = max(1, chunk_bytes // (2 * per))
    for i in range(0, shape[0], step):
        j = min(shape[0], i + step)
        tmp = torch.empty(j - i, *shape[1:], device=b.dev, dtype=torch.bfloat16)
        tmp.normal_(0.0, 0.02)
        out[i:j] = tmp.to(dtype) if dtype != torch.bfloat16 else tmp
        del tmp
    return out


def _moe_weights(b, shape: dict, fmt: str):
    """w1 [E, 2n, k] (gate and up fused), w2 [E, k, n]; bf16, or fp8 with 128x128 block scales.  Generated in the
    target dtype, a slice at a time (peak = final bytes + one 256 MiB staging slice)."""
    torch, e, n, k = b.torch, shape["experts"], shape["n"], shape["k"]
    if fmt == "bf16":
        return _randn_into(b, (e, 2 * n, k), torch.bfloat16), _randn_into(b, (e, k, n), torch.bfloat16), None, None
    f8 = b.fp8()
    ceil = lambda a: math.ceil(a / BLOCK)  # noqa: E731
    return (_randn_into(b, (e, 2 * n, k), f8), _randn_into(b, (e, k, n), f8),
            torch.ones(e, ceil(2 * n), ceil(k), device=b.dev, dtype=torch.float32),
            torch.ones(e, ceil(k), ceil(n), device=b.dev, dtype=torch.float32))


def _aiter_shuffle(w1, w2):
    """AITER-preshuffled weights (vLLM: rocm_aiter_ops.shuffle_weights, layout (16, 16)); the CK / ASM expert kernels
    read this layout, so unshuffled weights would be timed on (or crash) a different path.  Done once per shape."""
    from aiter.ops.shuffle import shuffle_weight
    return shuffle_weight(w1, layout=(16, 16)), shuffle_weight(w2, layout=(16, 16))


def _ep_masks(b, shape: dict, ep_mask: bool = True):
    """Build (aiter_expert_mask, vllm_expert_map, global_experts) for EP > 1 shapes, or (None, None, None)."""
    ep = int(shape.get("ep", 1))
    local_e = int(shape["experts"])
    global_e = int(shape.get("global_experts", local_e))
    if not ep_mask or ep <= 1 or global_e <= local_e:
        return None, None, None
    torch = b.torch
    mask = torch.zeros(global_e, device=b.dev, dtype=torch.int32)
    mask[:local_e] = 1
    emap = torch.full((global_e,), -1, device=b.dev, dtype=torch.int32)
    emap[:local_e] = torch.arange(local_e, device=b.dev, dtype=torch.int32)
    return mask, emap, global_e


def _torch_moe(b, shape, x, ids, w, w1, w2):
    """Reference: sort token-expert pairs by expert, loop over the experts that have tokens (two GEMMs and SiLU-and-mul
    each), scatter-add weighted rows back.  Weights bf16. Ignores remote EP expert IDs >= shape['experts']."""
    torch, F = b.torch, b.torch.nn.functional
    t, k_top = ids.shape
    local_e = shape["experts"]
    flat = ids.reshape(-1)
    flat_w = w.reshape(-1).to(x.dtype)
    tok_all = torch.arange(t, device=ids.device).repeat_interleave(k_top)
    keep = flat < local_e
    flat = flat[keep]
    flat_w = flat_w[keep]
    tok_all = tok_all[keep]
    if flat.numel() == 0:
        return lambda: torch.zeros_like(x)
    order = torch.argsort(flat)
    tok = tok_all[order]
    counts = torch.bincount(flat, minlength=local_e).tolist()
    wsort = flat_w[order]
    n = shape["n"]

    def fn():
        xs = x[tok]
        outs, i = [], 0
        for e, c in enumerate(counts):
            if not c:
                continue
            h = xs[i:i + c] @ w1[e].t()
            outs.append((F.silu(h[:, :n]) * h[:, n:]) @ w2[e].t())
            i += c
        y = torch.cat(outs) * wsort[:, None]
        return torch.zeros_like(x).index_add_(0, tok, y)
    return fn


def _aiter_moe(b, shape, fmt, x, logits, ids, w, w1, w2, s1, s2, shuffled=False, quant_type: str = "per_1x128",
               swiglu_limit: float | None = None, expert_mask=None):
    import aiter  # noqa: F401
    from aiter.fused_moe import fused_moe
    kw = {}
    params = inspect.signature(fused_moe).parameters
    if fmt == "fp8":
        from aiter import QuantType
        qt = getattr(QuantType, quant_type, None)
        if qt is None:
            raise RuntimeError(f"aiter.QuantType lacks {quant_type!r}")
        kw["quant_type"] = qt
        kw["w1_scale"], kw["w2_scale"] = s1, s2
        missing = [p for p in ("quant_type", "w1_scale", "w2_scale") if p not in params]
        if missing:
            raise RuntimeError(f"aiter.fused_moe lacks parameters {missing}")
    if swiglu_limit is not None:
        if "swiglu_limit" not in params:
            raise RuntimeError("aiter.fused_moe lacks parameter swiglu_limit")
        kw["swiglu_limit"] = swiglu_limit
    if expert_mask is not None:
        if "expert_mask" not in params:
            raise RuntimeError("aiter.fused_moe lacks parameter expert_mask")
        kw["expert_mask"] = expert_mask
    if not shuffled:  # run_moe shuffles once per shape and implementation and passes shuffled=True
        w1, w2 = _aiter_shuffle(w1, w2)
    ids_i32 = ids.to(b.torch.int32)
    return lambda: fused_moe(x, w1, w2, w, ids_i32, **kw)


def _vllm_moe(b, shape, fmt, x, logits, ids, w, w1, w2, s1, s2, expert_map=None, global_num_experts: int | None = None):
    """vLLM's Triton fused-experts entry point, `fused_experts(x, w1, w2, topk_weights, topk_ids, quant_config=...)`.
    It takes routed ids and weights: the routing is done here, not inside the call."""
    from vllm.model_executor.layers.fused_moe import fused_moe as fm
    if not hasattr(fm, "fused_experts"):
        raise RuntimeError("vllm fused_moe has no fused_experts")
    kw = {}
    if fmt == "fp8":
        from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
        kw["quant_config"] = fp8_w8a8_moe_quant_config(w1_scale=s1, w2_scale=s2, block_shape=[BLOCK, BLOCK])
    if expert_map is not None:
        params = inspect.signature(fm.fused_experts).parameters
        if "expert_map" not in params:
            raise RuntimeError("vllm.fused_experts lacks parameter expert_map")
        kw["expert_map"] = expert_map
        if global_num_experts is not None and "global_num_experts" in params:
            kw["global_num_experts"] = global_num_experts
    return lambda: fm.fused_experts(x, w1, w2, w, ids, **kw)


def moe_impls(b, quant_type: str = "per_1x128", swiglu_limit: float | None = None,
              *, ep_mask: bool = True) -> list[tuple[str, str, object]]:
    """(family label, weight format, builder) in the order they are attempted.  With `swiglu_limit` only the AITER
    families run: the torch reference and vLLM's fused_experts do not clamp, so their times would be for another layer."""
    def _aiter_builder(fmt):
        def _build(shape, x, lg, ids, w, w1, w2, s1, s2):
            emask, _, _ = _ep_masks(b, shape, ep_mask=ep_mask)
            return _aiter_moe(b, shape, fmt, x, lg, ids, w, w1, w2, s1, s2, shuffled=True,
                              quant_type=quant_type, swiglu_limit=swiglu_limit, expert_mask=emask)
        return _build

    def _vllm_builder(fmt):
        def _build(shape, x, lg, ids, w, w1, w2, s1, s2):
            _, emap, ge = _ep_masks(b, shape, ep_mask=ep_mask)
            return _vllm_moe(b, shape, fmt, x, lg, ids, w, w1, w2, s1, s2, expert_map=emap, global_num_experts=ge)
        return _build

    if swiglu_limit is not None:
        if not b.cuda:
            return []
        return [(f"moe_aiter_{fmt}", fmt, _aiter_builder(fmt)) for fmt in ("fp8", "bf16")]
    out = [("moe_torch", "bf16", lambda shape, x, lg, ids, w, w1, w2, s1, s2: _torch_moe(b, shape, x, ids, w, w1, w2))]
    if b.cuda:
        for fmt in ("fp8", "bf16"):
            out.append((f"moe_aiter_{fmt}", fmt, _aiter_builder(fmt)))
        for fmt in ("fp8", "bf16"):
            out.append((f"moe_vllm_{fmt}", fmt, _vllm_builder(fmt)))
    return out


class _Budget:
    """`cap_s` is the ceiling for a whole section; each (shape, implementation) unit gets an equal share of what is
    left over the units still to run, so the last shapes are not starved by the first (unused time rolls forward)."""

    def __init__(self, cap_s: float, units: int):
        self.end, self.left = time.perf_counter() + cap_s, max(1, units)

    def unit(self) -> float:
        """Deadline (perf_counter value) of the next unit."""
        now = time.perf_counter()
        d = now + max(0.0, self.end - now) / self.left
        self.left = max(1, self.left - 1)
        return d

    def skip(self) -> None:
        """Consume a skipped unit slot so its unused share rolls forward to the remaining units."""
        self.left = max(1, self.left - 1)

    def over(self) -> bool:
        return time.perf_counter() > self.end


def _moe_weight_slot_count(w_bytes: int, free_bytes: float, cold_mall_mib: float, cuda: bool,
                           *, shuffle_extra: float = 0.0) -> int:
    """Number of rotated MoE weight slots to exceed >256 MiB MALL / L2 cache on GPU without exceeding VRAM budget."""
    if not cuda or cold_mall_mib <= 0 or w_bytes <= 0:
        return 1
    target_bytes = cold_mall_mib * (1 << 20)
    # Require at least 2 slots when 2x fits in 45% free VRAM so small-T subsets stay cold across replays.
    want = max(2, math.ceil(target_bytes / max(1, w_bytes)))
    usable = max(0.0, 0.45 * free_bytes - shuffle_extra - (256 << 20))
    cap = max(1, int(usable // max(1, w_bytes)))
    return max(1, min(want, cap, 8))


def _moe_cold_chain_len(active_bytes: int, cold_mall_mib: float, nb: int, cuda: bool) -> int:
    """Number of chained calls (8..32) rotating weight slots + expert-ID shifts so cumulative active bytes
    exceed `cold_mall_mib` even at tiny T (e.g. T=1 or skewed Zipf routing)."""
    if not cuda or cold_mall_mib <= 0 or active_bytes <= 0:
        return max(8, nb)
    need = math.ceil((cold_mall_mib * (1 << 20)) / max(1, active_bytes))
    return max(8, nb, min(need, 32))


def run_moe(b, shapes: list[dict], tokens: list[int], cap_s: float, only: list[str] | None = None,
            emit=None, graph_replay: bool = False, quant_type: str = "per_1x128",
            swiglu_limit: float | None = None, routing_dist: str = "uniform", zipf_alpha: float = 1.1,
            cold_mall_mib: float = 384.0, ep_mask: bool = True) -> list[dict]:
    """Time one full routed-expert layer per implementation, shape and token count (T tokens x top_k experts).
    Every record goes to `emit(rec)` the moment it exists (collect.py writes it to disk), so a native crash later
    loses nothing already measured; a Python exception in one unit is recorded and the next unit runs."""
    torch, recs = b.torch, []

    def put(r):
        recs.append(r)
        if emit:
            emit(r)
    if not shapes:
        put(_skipped("moe", "all", "no expert shape: give --model with experts or --moe-shape E,top_k,N,K"))
        return recs
    impls = moe_impls(b, quant_type, swiglu_limit) if ep_mask else moe_impls(b, quant_type, swiglu_limit, ep_mask=False)
    units = [(sh, im) for sh in shapes for im in impls if not only or any(o in im[0] for o in only)]
    if not units:
        why = "no implementation" + (" supports a SwiGLU limit" if swiglu_limit is not None else "")
        put(_skipped("moe", "all", why + (f" matching --bench-impl {' '.join(only)}" if only else "") + " on this backend"))
        return recs
    budget = _Budget(cap_s, len(units))
    for shape, (fam, fmt, build) in units:
        tag = f"{fam} E={shape['experts']} n={shape['n']} k={shape['k']}"
        ident = {"family": fam, "experts": shape["experts"], "n": shape["n"], "k": shape["k"]}
        slots: list[tuple] = []
        deadline = None
        try:
            w_bytes = shape["experts"] * 3 * shape["n"] * shape["k"] * (1 if fmt == "fp8" else 2)
            free_b = _free_bytes(b)
            # peak: final bytes + staging slice; AITER shuffles w1 then w2 into copies (one tensor alive twice)
            peak = w_bytes * (1 + (2 / 3 if fam.startswith("moe_aiter") else 0)) + (256 << 20)
            if peak > 0.5 * free_b:
                budget.skip()
                put(_skipped("moe", tag, f"weights peak {peak / 2**30:.1f} GiB exceed half of free memory", **ident))
                continue
            if budget.over():
                budget.skip()
                put(_skipped("moe", tag, "time cap", **ident))
                continue
            shuffle_extra = w_bytes * (2 / 3) if fam.startswith("moe_aiter") else 0.0
            nb = _moe_weight_slot_count(w_bytes, free_b, cold_mall_mib, b.cuda, shuffle_extra=shuffle_extra)
            for _ in range(nb):
                w1_i, w2_i, s1_i, s2_i = _moe_weights(b, shape, fmt)
                if fam.startswith("moe_aiter"):
                    w1_i, w2_i = _aiter_shuffle(w1_i, w2_i)
                slots.append((w1_i, w2_i, s1_i, s2_i))
            # The unit's deadline starts after weight setup and shuffle, so setup does not eat the token sweep.
            deadline = budget.unit()
            dead, ok = None, 0
            shared_fused = int(shape.get("shared_fused", 0))
            ep_val = int(shape.get("ep", 1))
            global_e = int(shape.get("global_experts", shape["experts"]))
            use_ep_mask = bool(ep_mask and ep_val > 1 and global_e > shape["experts"])
            local_routed = max(1, shape["experts"] - shared_fused)
            elem_bytes = 1 if fmt == "fp8" else 2
            per_expert_bytes = 3 * shape["n"] * shape["k"] * elem_bytes
            for t in tokens:
                if (ok > 0 and time.perf_counter() > deadline) or budget.over():
                    put(_skipped("moe", f"{tag} T>={t}", "time cap", **ident))
                    break
                try:
                    x = torch.randn(t, shape["k"], device=b.dev).to(torch.bfloat16)
                    route_e = global_e if use_ep_mask else shape["experts"]
                    r_kw: dict = {}
                    if shared_fused:
                        r_kw["shared_fused"] = shared_fused
                    if routing_dist != "uniform":
                        r_kw["distribution"] = routing_dist
                        r_kw["zipf_alpha"] = zipf_alpha
                    if use_ep_mask:
                        r_kw["local_experts"] = shape["experts"]
                    if r_kw:
                        lg, ids, w, distinct = routing(b, t, route_e, shape["top_k"], **r_kw)
                    else:
                        lg, ids, w, distinct = routing(b, t, route_e, shape["top_k"])
                    active_bytes = max(1, distinct) * per_expert_bytes
                    chain_n = _moe_cold_chain_len(active_bytes, cold_mall_mib, nb, b.cuda)
                    if b.cuda and cold_mall_mib > 0 and (nb > 1 or active_bytes < cold_mall_mib * (1 << 20)):
                        passes_per_slot = max(1, math.ceil(chain_n / nb))
                        id_stride = max(1, local_routed // passes_per_slot)
                        slot_fns = []
                        for j in range(chain_n):
                            w1_i, w2_i, s1_i, s2_i = slots[j % nb]
                            shift_j = ((j // nb) * id_stride) % local_routed
                            ids_j = _shift_local_routed_ids(b, ids, shift_j, local_routed)
                            slot_fns.append(build(shape, x, lg, ids_j, w, w1_i, w2_i, s1_i, s2_i))
                    else:
                        slot_fns = [build(shape, x, lg, ids, w, w1_i, w2_i, s1_i, s2_i) for w1_i, w2_i, s1_i, s2_i in slots]
                    slot_fns[0]()
                    b.sync()
                    sec = _time_fn(b, slot_fns[0], graph_replay=graph_replay, chain=chain_n,
                                   fns=slot_fns if len(slot_fns) > 1 else None)
                except Exception as e:
                    dead = f"{'probe' if not ok else 'point'} failed at T={t}: {e!r}"
                    if ok:
                        put(_skipped("moe", f"{tag} T={t}", dead, **ident))
                        dead = None
                        continue
                    break
                ok += 1
                dist_tag = f"{routing_dist}(a={zipf_alpha:g})" if routing_dist != "uniform" else "uniform"
                route_desc = (f"{dist_tag} top-{shape['top_k'] - shared_fused} + {shared_fused} fused shared"
                              if shared_fused else f"{dist_tag} random top-{shape['top_k']}")
                local_e_n = shape["experts"]
                ep_note = f", EP{ep_val} local_expert_mask ({global_e}->{local_e_n})" if use_ep_mask else ""
                slot_note = f", {nb} cold-MALL slots" if nb > 1 else ""
                rec = {"type": "moe", "family": fam, "tokens": t, "top_k": shape["top_k"],
                       "experts": local_e_n, "n": shape["n"], "k": shape["k"], "distinct": distinct,
                       "us": round(sec * 1e6, 2), "label": shape.get("label"),
                       "routing": routing_dist,
                       "what": f"{fam}: one routed-expert layer (gate/up, SiLU-and-mul, down, weighted combine), "
                               f"{route_desc} routing, weights {fmt}"
                               f"{f', quant {quant_type}' if fam == 'moe_aiter_fp8' else ''}"
                               f"{f', SwiGLU limit {swiglu_limit:g}' if swiglu_limit is not None else ''}"
                               f"{ep_note}{slot_note}"
                               f"{', graph replay' if (graph_replay and b.cuda) else ''}"}
                if shared_fused:
                    rec["shared_fused"] = shared_fused
                if routing_dist != "uniform":
                    rec["zipf_alpha"] = zipf_alpha
                if use_ep_mask:
                    rec["ep"] = ep_val
                    rec["global_experts"] = global_e
                if nb > 1:
                    rec["weight_slots"] = nb
                if fam == "moe_aiter_fp8":
                    rec["quant_type"] = quant_type
                if swiglu_limit is not None:
                    rec["swiglu_limit"] = swiglu_limit
                if graph_replay and b.cuda:
                    rec["graph_replay"] = True
                put(rec)
            if dead:
                put(_skipped("moe", tag, dead, **ident))
        except Exception as e:  # keep going with the next shape / implementation
            if deadline is None:
                budget.skip()
            put(_skipped("moe", tag, f"unit failed: {e!r}", **ident))
        finally:
            slots = []
            if b.cuda:
                torch.cuda.empty_cache()
    return recs


# ------------------------------------------------------------------------------------------------ decode attention
def _sdpa_fn(b, shape, batch, rows, ctx):
    torch = b.torch
    F = torch.nn.functional
    qh, kvh, hd, vd, kind = shape["q_heads"], shape["kv_heads"], shape["head_dim"], shape["v_dim"], shape["kind"]
    dt = torch.bfloat16
    q = torch.randn(batch, qh, rows, hd, device=b.dev, dtype=dt)
    k = torch.randn(batch, kvh, ctx, hd, device=b.dev, dtype=dt)
    v = k[..., :vd] if kind == "mla" else torch.randn(batch, kvh, ctx, vd, device=b.dev, dtype=dt)
    try:
        F.scaled_dot_product_attention(q[:, :, :1], k[:, :, :1], v[:, :, :1], enable_gqa=True)
        gqa = {"enable_gqa": True}
    except TypeError:
        gqa = {}
        if kvh != qh:
            k, v = k.repeat_interleave(qh // kvh, 1), v.repeat_interleave(qh // kvh, 1)
    return lambda: F.scaled_dot_product_attention(q, k, v, **gqa)


def _indexer_fn(b, shape, batch, rows, ctx):
    """Indexer reference: relu(q . k) per head, weighted sum over heads, top-k (2048) over the context."""
    torch = b.torch
    qh, hd = shape["q_heads"], shape["head_dim"]
    dt = torch.bfloat16
    q = torch.randn(batch, rows, qh, hd, device=b.dev, dtype=dt)
    k = torch.randn(batch, ctx, hd, device=b.dev, dtype=dt)
    wts = torch.randn(batch, rows, qh, device=b.dev, dtype=dt)
    topk = min(2048, ctx)

    def fn():
        logits = torch.relu(torch.einsum("brhd,bcd->brhc", q, k))
        return torch.topk((logits * wts[..., None]).sum(2), topk, dim=-1)
    return fn


def _aiter_mla_fn(b, shape, batch, rows, ctx):
    import aiter
    from aiter.mla import mla_decode_fwd
    torch = b.torch
    qh, hd, vd = shape["q_heads"], shape["head_dim"], shape["v_dim"]
    dt = torch.bfloat16
    q = torch.randn(batch * rows, qh, hd, device=b.dev, dtype=dt)
    kv = torch.randn(batch * ctx, 1, 1, hd, device=b.dev, dtype=dt)
    o = torch.empty(batch * rows, qh, vd, device=b.dev, dtype=dt)
    qo_indptr = torch.arange(0, (batch + 1) * rows, rows, device=b.dev, dtype=torch.int32)
    kv_indptr = torch.arange(0, (batch + 1) * ctx, ctx, device=b.dev, dtype=torch.int32)
    kv_indices = torch.arange(0, batch * ctx, device=b.dev, dtype=torch.int32)
    last = torch.ones(batch, device=b.dev, dtype=torch.int32)
    scale = 1.0 / math.sqrt(hd)
    kw = {}
    params = inspect.signature(mla_decode_fwd).parameters
    if "num_kv_splits" in params:
        kw["num_kv_splits"] = None
    del aiter
    # signature: (q, kv_buffer, o, qo_indptr, kv_indptr, kv_indices, kv_last_page_lens, max_seqlen_q, page_size=1,
    # nhead_kv=1, sm_scale=None, ...): the softmax scale is a keyword, the 9th positional is page_size.
    return lambda: mla_decode_fwd(q, kv, o, qo_indptr, kv_indptr, kv_indices, last, rows, page_size=1, nhead_kv=1,
                                  sm_scale=scale, **kw)


def _aiter_pa_fn(b, shape, batch, rows, ctx):
    """aiter.paged_attention_rocm, one query row per request (block size 16, BF16 cache)."""
    import aiter
    torch = b.torch
    if rows != 1:
        raise RuntimeError("aiter paged attention measured for one row per request only")
    qh, kvh, hd = shape["q_heads"], shape["kv_heads"], shape["head_dim"]
    dt, bs, part = torch.bfloat16, 16, 256
    nblk = math.ceil(ctx / bs)
    x = 16 // 2
    kc = torch.randn(batch * nblk, kvh, hd // x, bs, x, device=b.dev, dtype=dt)
    vc = torch.randn(batch * nblk, kvh, hd, bs, device=b.dev, dtype=dt)
    q = torch.randn(batch, qh, hd, device=b.dev, dtype=dt)
    o = torch.empty_like(q)
    nparts = math.ceil(ctx / part)
    ex = torch.empty(batch, qh, nparts, device=b.dev, dtype=torch.float32)
    mx = torch.empty_like(ex)
    tmp = torch.empty(batch, qh, nparts, hd, device=b.dev, dtype=dt)
    tables = torch.arange(batch * nblk, device=b.dev, dtype=torch.int32).view(batch, nblk)
    lens = torch.full((batch,), ctx, device=b.dev, dtype=torch.int32)
    one = torch.tensor(1.0, device=b.dev)
    return lambda: aiter.paged_attention_rocm(o, ex, mx, tmp, q, kc, vc, kvh, 1.0 / math.sqrt(hd), tables, lens, bs, ctx,
                                              None, "auto", one, one)


def _vllm_fa_version(torch, dev) -> int:
    """The FlashAttention version vLLM's FLASH_ATTN backend picks on this GPU, from vLLM's own selector (FA3 on Hopper,
    FA4 on SM100 where built, else FA2); without it, the same default by compute capability."""
    for mod in ("vllm.v1.attention.backends.fa_utils", "vllm.attention.utils.fa_utils"):
        try:
            v = __import__(mod, fromlist=["get_flash_attn_version"]).get_flash_attn_version()
        except Exception:
            continue
        if v:
            return int(v)
    return 3 if torch.cuda.get_device_capability(dev)[0] == 9 else 2


def _vllm_fa_fn(b, shape, batch, rows, ctx, causal=False):
    """vLLM's FLASH_ATTN backend call: `flash_attn_varlen_func` over a paged cache (block size 16, `block_table`,
    `seqused_k`), the call the engine makes for decode and prefill, at the FlashAttention version vLLM's selector picks
    (2 on Ampere and Ada). Only a build without it falls back to `flash_attn_with_kvcache` on a contiguous cache,
    a different kernel launch; the returned callable names its entry point (`.entry`) and each record keeps it."""
    torch = b.torch
    qh, kvh, hd = shape["q_heads"], shape["kv_heads"], shape["head_dim"]
    dt = torch.bfloat16
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
    except ImportError:
        flash_attn_varlen_func = None
    if flash_attn_varlen_func is None:
        from vllm.vllm_flash_attn import flash_attn_with_kvcache
        q = torch.randn(batch, rows, qh, hd, device=b.dev, dtype=dt)
        kc = torch.randn(batch, ctx, kvh, hd, device=b.dev, dtype=dt)
        vc = torch.randn(batch, ctx, kvh, hd, device=b.dev, dtype=dt)
        lens = torch.full((batch,), ctx, device=b.dev, dtype=torch.int32)
        fn = lambda: flash_attn_with_kvcache(q, kc, vc, cache_seqlens=lens, causal=causal)  # noqa: E731
        fn.entry = "flash_attn_with_kvcache(contiguous)"
        return fn
    block_size = 16
    nblk = max(1, math.ceil(ctx / block_size))
    q = torch.randn(batch * rows, qh, hd, device=b.dev, dtype=dt)
    kc = torch.randn(batch * nblk, block_size, kvh, hd, device=b.dev, dtype=dt)
    vc = torch.randn(batch * nblk, block_size, kvh, hd, device=b.dev, dtype=dt)
    cu_q = torch.arange(0, (batch + 1) * rows, rows, device=b.dev, dtype=torch.int32)
    seqused_k = torch.full((batch,), ctx, device=b.dev, dtype=torch.int32)
    block_table = torch.arange(batch * nblk, device=b.dev, dtype=torch.int32).view(batch, nblk).contiguous()
    fa_ver = _vllm_fa_version(torch, b.dev)
    fn = lambda: flash_attn_varlen_func(  # noqa: E731
        q, kc, vc, max_seqlen_q=rows, cu_seqlens_q=cu_q, max_seqlen_k=ctx,
        seqused_k=seqused_k, block_table=block_table, causal=causal, fa_version=fa_ver,
    )
    fn.entry = f"flash_attn_varlen_func(paged,fa{fa_ver})"
    return fn


def _vllm_rocm_fn(b, shape, batch, rows, ctx, causal=False):
    """vLLM's ROCM_ATTN backend call (`chunked_prefill_paged_decode`): its custom paged-attention kernel (or the Triton
    fallback it picks) when every request has one query row, the Triton `context_attention_fwd` prefill kernel when it
    has more, over `ctx` keys of which the last `rows` are the new ones (causal). Block size 16, BF16 cache in the
    backend's split K/V layout ([blocks, kv heads, head dim / 8, 16, 8] and [blocks, kv heads, head dim, 16])."""
    try:
        from vllm.v1.attention.ops.chunked_prefill_paged_decode import chunked_prefill_paged_decode as call
    except ImportError:
        from vllm.attention.ops.chunked_prefill_paged_decode import chunked_prefill_paged_decode as call
    torch = b.torch
    if rows > ctx:
        raise RuntimeError(f"{rows} query rows exceed the {ctx}-key context")
    qh, kvh, hd = shape["q_heads"], shape["kv_heads"], shape["head_dim"]
    dt, bs, x = torch.bfloat16, 16, 8
    nblk = math.ceil(ctx / bs)
    kc = torch.randn(batch * nblk, kvh, hd // x, bs, x, device=b.dev, dtype=dt)
    vc = torch.randn(batch * nblk, kvh, hd, bs, device=b.dev, dtype=dt)
    q = torch.randn(batch * rows, qh, hd, device=b.dev, dtype=dt)
    k = torch.randn(batch * rows, kvh, hd, device=b.dev, dtype=dt)
    v = torch.randn(batch * rows, kvh, hd, device=b.dev, dtype=dt)
    o = torch.empty_like(q)
    one = torch.tensor(1.0, device=b.dev, dtype=torch.float32)
    kw = {"query": q, "key": k, "value": v, "output": o, "kv_cache_dtype": "auto", "key_cache": kc, "value_cache": vc,
          "block_table": torch.arange(batch * nblk, device=b.dev, dtype=torch.int32).view(batch, nblk),
          "query_start_loc": torch.arange(0, (batch + 1) * rows, rows, device=b.dev, dtype=torch.int32),
          "seq_lens": torch.full((batch,), ctx, device=b.dev, dtype=torch.int32),
          "max_seq_len": ctx, "max_query_len": rows, "k_scale": one, "v_scale": one, "sm_scale": 1.0 / math.sqrt(hd)}
    if "causal" in inspect.signature(call).parameters:
        kw["causal"] = True  # decoder self-attention, as the backend passes it (the decode kernel does not read it)
    return lambda: call(**kw)


def _aiter_mla_fp8_fn(b, shape, batch, rows, ctx):
    """AITER FP8 MLA decode: `batch` requests of `rows` query rows, each over its own `ctx` latent rows."""
    torch = b.torch
    return _aiter_mla_fp8_call(
        b, shape, batch, rows, batch * ctx,
        torch.arange(0, (batch + 1) * ctx, ctx, device=b.dev, dtype=torch.int32),
        torch.arange(0, batch * ctx, device=b.dev, dtype=torch.int32), sparse=False)


def sparse_prefill_keys(queries: int, cached: int, span: int) -> tuple[list[int], float]:
    """Keys each query of a sparse prefill chunk attends to (all it can see, at most `span`), and their mean."""
    keys = [min(span, cached + i + 1) for i in range(queries)]
    return keys, sum(keys) / queries


def _aiter_mla_fp8_sparse_prefill_fn(b, shape, queries, cached, span):
    """The same kernel as a sparse-attention model's prefill runs it: `queries` single-row queries over ONE latent cache of
    cached + queries rows, each reading its own min(span, visible) rows, spread evenly over what it can see."""
    torch = b.torch
    seen = torch.arange(cached + 1, cached + queries + 1, device=b.dev, dtype=torch.int64)
    keys = seen.clamp(max=span)
    ptr = torch.zeros(queries + 1, device=b.dev, dtype=torch.int32)
    ptr[1:] = keys.cumsum(0).to(torch.int32)
    owner = torch.repeat_interleave(torch.arange(queries, device=b.dev), keys)
    nth = torch.arange(owner.numel(), device=b.dev) - ptr[owner].to(torch.int64)
    idx = (nth * seen[owner] // keys[owner]).to(torch.int32)
    # vLLM's sparse MLA builder caps the KV splits per query: one per 128 selected keys, a power of two, at most the CU count
    # (AITER's default splits each query across every CU, a different layout).
    splits = min(2 ** math.ceil(math.log2(max(1, span // 128))), _compute_units(b))
    return _aiter_mla_fp8_call(b, shape, queries, 1, cached + queries, ptr, idx, sparse=True, max_split=splits)


def _compute_units(b) -> int:
    return int(b.torch.cuda.get_device_properties(0).multi_processor_count) if b.cuda else 1 << 30


def _aiter_mla_fp8_call(b, shape, batch, rows, kv_rows, kv_indptr, kv_indices, sparse, max_split=None):
    """`mla_decode_fwd` with FP8 q/kv, per-tensor scales, and persistent `a8w8_ps` metadata."""
    import aiter
    from aiter.mla import mla_decode_fwd
    torch = b.torch
    params = inspect.signature(mla_decode_fwd).parameters
    if "q_scale" not in params or "kv_scale" not in params:
        raise RuntimeError("aiter.mla.mla_decode_fwd lacks q_scale/kv_scale for FP8 MLA")
    qh, hd, vd = shape["q_heads"], shape["head_dim"], shape["v_dim"]
    padded_qh = 16 if qh < 16 and 16 % qh == 0 else qh
    f8 = b.fp8()
    q = torch.randn(batch * rows, padded_qh, hd, device=b.dev, dtype=torch.bfloat16).to(f8)
    kv = torch.randn(kv_rows, 1, 1, hd, device=b.dev, dtype=torch.bfloat16).to(f8)
    o = torch.empty(batch * rows, padded_qh, vd, device=b.dev, dtype=torch.bfloat16)
    qo_indptr = torch.arange(0, (batch + 1) * rows, rows, device=b.dev, dtype=torch.int32)
    last = torch.ones(batch, device=b.dev, dtype=torch.int32)
    q_scale = torch.ones(1, device=b.dev, dtype=torch.float32)
    kv_scale = torch.ones(1, device=b.dev, dtype=torch.float32)
    scale = 1.0 / math.sqrt(hd)
    kw = {"q_scale": q_scale, "kv_scale": kv_scale}

    # Precompute persistent a8w8_ps work/reduce metadata outside the timed loop so graph capture works cleanly
    # and the persistent ASM kernel a serving engine uses (mla_a8w8_*_ps) is benchmarked.
    get_info = getattr(aiter, "get_mla_metadata_info_v1", None)
    get_meta = getattr(aiter, "get_mla_metadata_v1", None)
    has_persistent = False
    if get_info is not None and get_meta is not None:
        try:
            meta_info = get_info(batch, rows, padded_qh, f8, f8, is_sparse=sparse, fast_mode=True)
            work = [torch.empty(size, dtype=dt, device=b.dev) for size, dt in meta_info]
            get_meta(
                qo_indptr, kv_indptr, last, padded_qh, 1, True,
                work[0], work[2], work[1], work[3], work[4], work[5],
                page_size=1, kv_granularity=16, max_seqlen_qo=rows, uni_seqlen_qo=rows,
                fast_mode=True, dtype_q=f8, dtype_kv=f8,
                **({} if max_split is None else {"max_split_per_batch": max_split}),
            )
            kw.update(
                work_meta_data=work[0], work_indptr=work[1], work_info_set=work[2],
                reduce_indptr=work[3], reduce_final_map=work[4], reduce_partial_map=work[5],
            )
            has_persistent = True
        except Exception:
            if sparse:  # the engine always runs the persistent kernel here; another one would be mislabelled
                raise
            has_persistent = False
    if sparse and not has_persistent:
        raise RuntimeError("aiter has no get_mla_metadata_v1: the persistent sparse MLA kernel cannot be timed")
    if not has_persistent and "num_kv_splits" in params:
        kw["num_kv_splits"] = None
    del aiter
    return lambda: mla_decode_fwd(q, kv, o, qo_indptr, kv_indptr, kv_indices, last, rows, page_size=1, nhead_kv=1,
                                  sm_scale=scale, **kw)


def _aiter_indexer_fp8_fn(b, shape, batch, rows, ctx):
    """Real sparse indexer: `rocm_fp8_paged_mqa_logits` (or `aiter.fp8_paged_mqa_logits`) + Top-K decode."""
    torch = b.torch
    mqa_fn = None
    using_vllm_mqa = False
    try:
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_fp8_paged_mqa_logits
        mqa_fn = rocm_fp8_paged_mqa_logits
        using_vllm_mqa = True
    except Exception:
        try:
            import aiter
            mqa_fn = getattr(aiter, "fp8_paged_mqa_logits", None)
        except Exception:
            mqa_fn = None
    if mqa_fn is None:
        raise RuntimeError("no fp8_paged_mqa_logits kernel available")
    if using_vllm_mqa:
        # Standalone servedfloor-collect runs outside vLLM's Worker; initialize WorkspaceManager on demand so
        # `rocm_fp8_paged_mqa_logits` -> `current_workspace_manager().get_simultaneous(...)` succeeds.
        try:
            from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized
            if not is_workspace_manager_initialized():
                init_workspace_manager(b.dev)
        except Exception:
            pass
    topk_fn = None
    try:
        from aiter.ops.topk import top_k_per_row_decode
        topk_fn = top_k_per_row_decode
    except Exception:
        topk_fn = None
    qh, hd = shape["q_heads"], shape["head_dim"]
    block_size = 64
    topk = min(2048, ctx)
    max_blocks = max(1, math.ceil(ctx / block_size))
    max_model_len = max_blocks * block_size
    # Give each request distinct KV blocks when memory permits so multi-batch runs don't alias one L2-resident prefix.
    distinct_blocks = batch * max_blocks
    block_bytes = block_size * (hd + 4)
    if (distinct_blocks + 4) * block_bytes <= 0.15 * _free_bytes(b):
        num_blocks = distinct_blocks + 4
        block_table = torch.arange(distinct_blocks, device=b.dev, dtype=torch.int32).view(batch, max_blocks).contiguous()
    else:
        num_blocks = max_blocks + 4
        block_table = torch.arange(max_blocks, device=b.dev, dtype=torch.int32).unsqueeze(0).expand(batch, -1).contiguous()
    f8 = b.fp8()
    q_fp8 = torch.randn(batch, rows, qh, hd, device=b.dev, dtype=torch.bfloat16).to(f8)
    kv_u8 = torch.empty(num_blocks, block_size, 1, hd + 4, device=b.dev, dtype=torch.uint8)
    kv_u8[..., :hd] = torch.randn(num_blocks, block_size, 1, hd, device=b.dev, dtype=torch.bfloat16).to(f8).view(torch.uint8)
    kv_u8[..., hd:] = 127
    weights = torch.rand(batch * rows, qh, device=b.dev, dtype=torch.float32) + 0.1
    seq_lens = torch.full((batch,), ctx, device=b.dev, dtype=torch.int32)
    out_idx = torch.full((batch * rows, topk), -1, device=b.dev, dtype=torch.int32)
    mqa_params = inspect.signature(mqa_fn).parameters
    mqa_kw = {}
    if "max_model_len" in mqa_params:
        mqa_kw["max_model_len"] = max_model_len
    if "compress_ratio" in mqa_params:
        mqa_kw["compress_ratio"] = 1
    if "cache_layout" in mqa_params:
        mqa_kw["cache_layout"] = "NORMAL"

    def fn():
        logits = mqa_fn(q_fp8, kv_u8, weights, seq_lens, block_table, None, **mqa_kw)
        if topk_fn is not None:
            top_n = 1 if seq_lens.numel() == logits.shape[0] else rows
            topk_fn(logits, top_n, seq_lens, out_idx, logits.shape[0], logits.stride(0), logits.stride(1), k=topk)
            return out_idx
        return torch.topk(logits[:, :ctx], topk, dim=-1)
    return fn


def attn_impls(b, shape) -> list[tuple[str, object]]:
    kind = shape["kind"]
    if kind == "indexer":
        out = [("attn_indexer_torch", _indexer_fn)]
        if b.cuda:
            out.insert(0, ("attn_indexer_fp8", _aiter_indexer_fp8_fn))
        return out
    out = [("attn_sdpa", _sdpa_fn)]
    if b.cuda:
        if kind == "mla":
            out.append(("attn_aiter_mla", _aiter_mla_fn))
            out.append(("attn_aiter_mla_fp8", _aiter_mla_fp8_fn))
        else:
            out.append(("attn_aiter_pa", _aiter_pa_fn))
            out.append(("attn_vllm_rocm", _vllm_rocm_fn) if b.torch.version.hip else ("attn_vllm_fa", _vllm_fa_fn))
    return out


def _sdpa_prefill_fn(b, shape, batch, rows, ctx, causal=True):
    """PyTorch SDPA over `ctx` keys, the last `rows` of them new: a causal mask aligned to the end of the keys."""
    torch = b.torch
    F = torch.nn.functional
    qh, hd = shape["q_heads"], shape["head_dim"]  # K and V at every q head: the GQA saving is not the point here
    dt = torch.float32 if not b.cuda else torch.bfloat16
    q = torch.randn(batch, qh, rows, hd, device=b.dev, dtype=dt)
    k = torch.randn(batch, qh, ctx, hd, device=b.dev, dtype=dt)
    v = torch.randn(batch, qh, ctx, hd, device=b.dev, dtype=dt)
    mask = torch.ones(rows, ctx, device=b.dev, dtype=torch.bool).tril(ctx - rows)
    return lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def prefill_attn_impls(b, shape) -> list[tuple[str, object]]:
    """Causal prefill attention: the engine's kernel where vLLM imports (ROCM_ATTN on HIP, flash attention on CUDA),
    PyTorch SDPA everywhere (also the CPU smoke test). GQA shapes only."""
    if shape["kind"] != "gqa":
        return []
    out = [("attn_sdpa", _sdpa_prefill_fn)]
    if b.cuda:
        out.append(("attn_vllm_rocm", _vllm_rocm_fn) if b.torch.version.hip else ("attn_vllm_fa", _vllm_fa_fn))
    return out


def run_attn_prefill(b, shapes: list[dict], tokens: list[int], cached: list[int], cap_s: float,
                     only: list[str] | None = None, emit=None) -> list[dict]:
    """Time one causal prefill-attention layer (one request: `tokens` new queries after `cached` cached keys) per
    implementation and GQA shape. Records (`attn_prefill`) go to `emit(rec)` as they are produced; each (shape,
    implementation) gets a fair share of `cap_s`. Eager: a prefill step runs its attention outside graphs."""
    recs = []

    def put(r):
        recs.append(r)
        if emit:
            emit(r)
    units = [(sh, im) for sh in shapes for im in prefill_attn_impls(b, sh) if not only or any(o in im[0] for o in only)]
    if not units:
        put(_skipped("attn_prefill", "all", "no GQA attention shape: give --model with kv groups or --attn-shape"))
        return recs
    budget = _Budget(cap_s, len(units))
    for shape, (fam, build) in units:
        deadline = budget.unit()
        dead, ok = None, 0
        for c in cached:
            for n in tokens:
                if dead:
                    break
                if time.perf_counter() > deadline or budget.over():
                    put(_skipped("attn_prefill", f"{fam} {shape['label']} tokens={n} cached={c}", "time cap"))
                    continue
                kv = (c + n) * shape["kv_heads"] * shape["head_dim"] * 2 * 2
                if kv + (n * (c + n) * shape["q_heads"] * 4 if fam == "attn_sdpa" else 0) > 0.25 * _free_bytes(b):
                    put(_skipped("attn_prefill", f"{fam} tokens={n} cached={c}", "exceeds a quarter of free memory"))
                    continue
                try:
                    fn = build(b, shape, 1, n, c + n, causal=True)
                    fn()
                    b.sync()
                    sec = _time_fn(b, fn)
                except Exception as e:
                    msg = f"{'probe' if not ok else 'point'} failed at tokens={n} cached={c}: {e!r}"
                    if ok:
                        put(_skipped("attn_prefill", f"{fam} {shape['label']} tokens={n} cached={c}", msg))
                    else:
                        dead = msg
                    continue
                ok += 1
                if ok == 1:  # the first point can carry the kernel's JIT compilation
                    deadline = max(deadline, time.perf_counter() + 60.0)
                put({"type": "attn_prefill", "family": fam, "kind": shape["kind"], "queries": n, "cached": c,
                     "q_heads": shape["q_heads"], "kv_heads": shape["kv_heads"], "head_dim": shape["head_dim"],
                     "flops_per_head_token": shape["flops_per_head_token"], "us": round(sec * 1e6, 2),
                     "label": shape.get("label"),
                     "what": f"{fam}: one causal prefill-attention layer, {n} new tokens after {c} cached"}
                    | ({"entry": fn.entry} if hasattr(fn, "entry") else {}))
                if b.cuda:
                    b.torch.cuda.empty_cache()
        if dead:
            put(_skipped("attn_prefill", f"{fam} {shape['label']}", dead))
    return recs


def run_attn_prefill_sparse(b, shapes: list[dict], tokens: list[int], cached: list[int], cap_s: float,
                            only: list[str] | None = None, emit=None) -> list[dict]:
    """Time one sparse (selected-keys) MLA prefill-attention layer per MLA shape with a `span`: `tokens` new queries after
    `cached` cached rows. Records (`attn_prefill_sparse`) go to `emit(rec)` as they are produced. Eager, as a prefill runs."""
    fam, recs = "attn_aiter_mla_fp8", []

    def put(r):
        recs.append(r)
        if emit:
            emit(r)
    if not b.cuda or (only and not any(o in fam for o in only)):
        return recs
    start = time.perf_counter()
    for shape in shapes:
        for c in cached:
            for n in tokens:
                what = f"{fam} {shape['label']} tokens={n} cached={c}"
                if time.perf_counter() - start > cap_s:
                    put(_skipped("attn_prefill_sparse", what, "time cap"))
                    continue
                try:
                    fn = _aiter_mla_fp8_sparse_prefill_fn(b, shape, n, c, shape["span"])
                    fn()
                    b.sync()
                    sec = _time_fn(b, fn)
                except Exception as e:
                    put(_skipped("attn_prefill_sparse", what, f"{e!r}"))
                    continue
                put({"type": "attn_prefill_sparse", "family": fam, "queries": n, "cached": c, "span": shape["span"],
                     "keys_per_query": round(sparse_prefill_keys(n, c, shape["span"])[1], 3),
                     "q_heads": shape["q_heads"], "head_dim": shape["head_dim"], "us": round(sec * 1e6, 2),
                     "label": shape.get("label"),
                     "what": f"{fam}: one sparse MLA prefill layer, {n} new tokens after {c} cached, "
                             f"at most {shape['span']} keys a query"})
                b.torch.cuda.empty_cache()
    return recs


def run_attn(b, shapes: list[dict], batches: list[int], ctxs: list[int], rows_list: list[int], cap_s: float,
             only: list[str] | None = None, emit=None, graph_replay: bool = False) -> list[dict]:
    """Time one decode-attention layer per implementation, shape, batch, context and rows per request.  Records go
    to `emit(rec)` as they are produced; each (shape, implementation) gets a fair share of `cap_s`."""
    torch, recs = b.torch, []

    def put(r):
        recs.append(r)
        if emit:
            emit(r)
    if not shapes:
        put(_skipped("attention", "all", "no attention shape: give --model with kv groups or --attn-shape QH,KVH,D[,kind]"))
        return recs
    units = [(sh, im) for sh in shapes for im in attn_impls(b, sh) if not only or any(o in im[0] for o in only)]
    budget = _Budget(cap_s, len(units))
    for shape, (fam, build) in units:
        deadline = budget.unit()
        dead, ok, capped = None, 0, False
        kv_b = (float(shape["head_dim"]) if fam == "attn_aiter_mla_fp8" else
                float(shape["head_dim"] + 4) if fam == "attn_indexer_fp8" else shape["kv_bytes"])
        try:
            for ctx in ctxs:
                for batch in batches:
                    for rows in rows_list:
                        if dead or capped:
                            break
                        if time.perf_counter() > deadline or budget.over():
                            put(_skipped("attention", f"{fam} {shape['label']} ctx>={ctx}", "time cap"))
                            capped = True
                            break
                        cache = batch * ctx * kv_b * (1 if fam.startswith("attn_indexer") else 2)
                        scratch = batch * rows * shape["q_heads"] * ctx * 4 * (3 if fam == "attn_indexer_torch" else 0)
                        if cache + scratch > 0.25 * _free_bytes(b):
                            put(_skipped("attention", f"{fam} B={batch} ctx={ctx}", "cache exceeds a quarter of free memory"))
                            continue
                        try:
                            fn = build(b, shape, batch, rows, ctx)
                            fn()
                            b.sync()
                            sec = _time_fn(b, fn, graph_replay=graph_replay)
                        except Exception as e:
                            msg = f"{'probe' if not ok else 'point'} failed at B={batch} rows={rows} ctx={ctx}: {e!r}"
                            if ok:
                                put(_skipped("attention", f"{fam} {shape['label']} B={batch} rows={rows} ctx={ctx}", msg))
                            else:
                                dead = msg
                            continue
                        ok += 1
                        if ok == 1 and not budget.over():
                            # The first point can include one-time AITER/HIP JIT compilation (module_mla_metadata:
                            # ~100 s), so the unit's deadline is extended for the remaining (batch, rows, ctx) points.
                            deadline = max(deadline, time.perf_counter() + min(120.0, max(30.0, cap_s / max(len(units), 1))))
                        rec = {"type": "attn", "family": fam, "kind": shape["kind"], "batch": batch, "rows": rows,
                               "ctx": ctx, "q_heads": shape["q_heads"], "kv_heads": shape["kv_heads"],
                               "head_dim": shape["head_dim"], "kv_bytes": kv_b,
                               "flops_per_head_token": shape["flops_per_head_token"], "us": round(sec * 1e6, 2),
                               "label": shape.get("label"),
                               "what": f"{fam}: one decode-attention layer ({shape['kind']}), {rows} query row(s) per request"
                                       f"{', graph replay' if (graph_replay and b.cuda) else ''}"}
                        if graph_replay and b.cuda:
                            rec["graph_replay"] = True
                        if hasattr(fn, "entry"):
                            rec["entry"] = fn.entry
                        put(rec)
                        if b.cuda:
                            torch.cuda.empty_cache()
            if dead:
                put(_skipped("attention", f"{fam} {shape['label']}", dead))
        except Exception as e:
            put(_skipped("attention", f"{fam} {shape['label']}", f"unit failed: {e!r}"))
    return recs


# ------------------------------------------------------------------------------------------------ batched GEMM (BMM)
def _bmm_fn(b, shape: dict, m: int, fmt: str):
    """Batched GEMM: [B, M, K] @ [B, K, N] (e.g. MLA absorbed W_UK / W_UV), weights rotated over >= 384 MiB (cold MALL)."""
    torch = b.torch
    bsz, n, k = int(shape["b"]), int(shape["n"]), int(shape["k"])
    es = 2 if fmt == "bf16" else 1
    w_bytes = max(1, bsz * k * n * es)
    max_nb = max(1, min(256, int(0.15 * _free_bytes(b) // w_bytes)))
    nb = int(min(max_nb, max(1, math.ceil((384 << 20) / w_bytes)))) if b.cuda else 1
    dt = torch.bfloat16
    a = torch.randn(bsz, m, k, device=b.dev, dtype=dt)
    ws = [torch.randn(bsz, k, n, device=b.dev, dtype=dt) for _ in range(nb)]
    out = torch.empty(bsz, m, n, device=b.dev, dtype=dt)
    idx = [0]

    def fn():
        idx[0] = (idx[0] + 1) % nb
        return torch.bmm(a, ws[idx[0]], out=out)
    return fn, nb


def run_bmm(b, shapes: list[dict], m_list: list[int], cap_s: float, only: list[str] | None = None,
            emit=None, graph_replay: bool = False) -> list[dict]:
    """Time batched GEMMs ([B, M, K] @ [B, K, N]), optionally captured in a CUDA/HIP graph."""
    torch, recs = b.torch, []

    def put(r):
        recs.append(r)
        if emit:
            emit(r)
    if not shapes:
        put(_skipped("bmm", "all", "no bmm shape: give --model with bmm_ops or --bmm-shape B,N,K"))
        return recs
    units = [sh for sh in shapes if not only or any(o in f"bmm_{sh.get('fmt', 'bf16')}" for o in only)]
    budget = _Budget(cap_s, len(units))
    for shape in units:
        fmt = shape.get("fmt", "bf16")
        fam = f"bmm_{fmt}"
        tag = f"{fam} B={shape['b']} N={shape['n']} K={shape['k']}"
        deadline = budget.unit()
        dead, ok = None, 0
        try:
            for m in m_list:
                if (ok > 0 and time.perf_counter() > deadline) or budget.over():
                    put(_skipped("bmm", f"{tag} M>={m}", "time cap"))
                    break
                try:
                    fn, nb = _bmm_fn(b, shape, m, fmt)
                    fn()
                    b.sync()
                    sec = _time_fn(b, fn, graph_replay=graph_replay, chain=max(8, nb))
                except Exception as e:
                    dead = f"{'probe' if not ok else 'point'} failed at M={m}: {e!r}"
                    if ok:
                        put(_skipped("bmm", f"{tag} M={m}", dead))
                        dead = None
                        continue
                    break
                ok += 1
                us = sec * 1e6
                rec = {"type": "bmm", "family": fam, "b": int(shape["b"]), "m": int(m),
                       "n": int(shape["n"]), "k": int(shape["k"]), "us": round(us, 2), "nbuf": nb,
                       "tflops": round(2.0 * shape["b"] * m * shape["n"] * shape["k"] / (us * 1e-6) / 1e12, 2),
                       "label": shape.get("label"),
                       "what": f"{fam}: batched GEMM [{shape['b']}, {m}, {shape['k']}] @ [{shape['b']}, {shape['k']}, {shape['n']}]"
                               f"{', graph replay' if (graph_replay and b.cuda) else ''}"}
                if graph_replay and b.cuda:
                    rec["graph_replay"] = True
                put(rec)
                if b.cuda:
                    torch.cuda.empty_cache()
            if dead:
                put(_skipped("bmm", tag, dead))
        except Exception as e:
            put(_skipped("bmm", tag, f"unit failed: {e!r}"))
    return recs
