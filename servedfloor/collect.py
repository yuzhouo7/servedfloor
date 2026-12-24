"""servedfloor-collect: measure a GPU node and write a servedfloor device profile (ROCm first, CUDA works too).

Needs PyTorch built for the GPU (ROCm or CUDA); AMD AITER kernel families are measured when `aiter` is importable, and
the engine's own all-reduce when vLLM is importable and `--vllm-ar` is given.  Nothing is sent anywhere.

    servedfloor-collect --out mi300x-node1 --name mi300x                       # generic shapes, all GPUs
    servedfloor-collect --out run --name mynode --model ergo --tp 8             # plus the GEMM shapes Ergo serves at TP8
    servedfloor-collect --out smoke --name cpu --device cpu --quick            # CPU smoke test of the code paths
    servedfloor-collect --out run --name mynode --model glm53 --tp 8 --moe --attention   # + grouped-MoE / decode-attention layers
                                                    # (and causal prefill attention for GQA groups)

Writes into --out: records.jsonl (info, hbm, gemm), rccl.jsonl (eager torch.distributed all-reduce per group size),
extra.jsonl (minimum kernel duration and the preferred measured all-reduce per call), collectives-all.jsonl
(every collective measurement, including unsupported ones), and <name>.json, the device profile built from them.

Method (same as the bundled MI308X profile):
- stream read: max of sum and amax over 1/4/16 GiB; write: fill_.
- GEMM: per family and (M, N, K), weights rotated across buffers totalling >= 1 GiB so each call reads cold weights;
  CUDA/HIP-event timed, median of 3 repetitions of n calls (n sized to ~30 ms).
- minimum kernel duration: 256 one-element in-place adds captured in one graph, replay time / 256.
- collectives: one process per GPU; groups of TP consecutive ranks; per message size, eager (RCCL / NCCL) and graph
  replay of 32 chained calls; per-sample maximum over the group's ranks, median of the samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import statistics
import sys
import time
from pathlib import Path

DEFAULT_M = [1, 2, 4, 6, 8, 12, 16, 18, 24, 30, 32, 36, 42, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
QUICK_M = [1, 8, 64, 512, 4096]
DEFAULT_NK = [(4096, 4096), (8192, 8192), (2048, 8192), (8192, 2048), (6144, 6144), (1536, 4096)]
PEAK_SHAPE = (8192, 8192)
DECODE_ROWS = [1, 6, 24, 48, 96]
POW2_SIZES = [1 << p for p in range(12, 28)]  # 4 KiB .. 128 MiB (an 8,192-token prefill chunk at hidden 5,120 is 80 MiB)
GENERIC = ("bf16", "fp8_pertensor_hipblaslt")
AITER = ("fp8_pertensor_aiter", "blockscale_ck", "blockscale_bpreshuffle")
# vLLM's own ROCm BF16 dispatcher (wvSplitK / LLMM1 skinny kernels for small M, else hipBLASLt). Opt-in: imports vLLM.
VLLM = ("wvsplitk_bf16",)
SKINNY_M = [1, 2, 3, 4]


# ------------------------------------------------------------------------------------------------ pure planning
def m_grid(quick: bool, extra: list[int] | None = None) -> list[int]:
    return sorted(set((QUICK_M if quick else DEFAULT_M) + list(extra or [])))


def model_shapes(model: str, tp: int) -> list[dict]:
    """Per-rank (family, N, K) of every GEMM a model spec launches at this TP (target and draft sections)."""
    from . import core
    core._need_positive(tp=tp)
    m = core.Model(model)
    out = {}
    for sec in ("target", "draft"):
        for op in core._gemm_ops(m, sec, tp):
            for fam in core._regime_families(op["family"], f"gemm.{op['role']}"):
                out[(fam, op["n"], op["k"])] = {"family": fam, "n": op["n"], "k": op["k"],
                                                "label": f"{m.spec['name']}:{op['name']}"}
        e = m.spec.get("gemm", {}).get("expert")
        if e and m.expert_cfg(sec):  # one expert projection, unsharded (EP) — the grouped GEMM's per-expert shape
            for efam in core._regime_families(e, "gemm.expert"):
                for g in m.groups:
                    if g["role"] == "expert" and g["sec"] == sec and len(g["shape"]) >= 2 and not g["is_scale"]:
                        n, k = g["shape"][-2], g["shape"][-1] * g["factor"]
                        out[(efam, n, k)] = {"family": efam, "n": n, "k": k, "label": f"{m.spec['name']}:expert"}
    return sorted(out.values(), key=lambda x: (x["family"], x["n"], x["k"]))


def _is_wvsplitk_fallback(kernels) -> bool | None:
    """Whether a `wvsplitk_bf16` call fell back from skinny kernels (`wvSplitK` / `LLMM1`) to hipBLASLt/GEMM."""
    if not isinstance(kernels, list) or not kernels:
        return None
    low = [str(k).lower() for k in kernels]
    if any("wvsplitk" in k or "llmm1" in k or "llgemm1" in k for k in low):
        return False
    if any(tok in k for k in low for tok in ("cijk_", "rocblas", "hipblas", "cutlass", "nvjet", "gemm")):
        return True
    return None


def plan(families: list[str], quick: bool, models: list[tuple[str, int]], extra_m: list[int] | None = None,
         extra_nk: list[tuple[int, int]] | None = None) -> list[dict]:
    """Every (family, m, n, k) to time, deduplicated."""
    ms = m_grid(quick, extra_m)
    vllm_ms = sorted(set(SKINNY_M) | set(extra_m or []))
    shapes = {(f, n, k): "generic" for f in families for n, k in (DEFAULT_NK[:2] if quick else DEFAULT_NK)}
    for n, k in extra_nk or []:
        for f in families:
            shapes[(f, n, k)] = "extra"
    for name, tp in models:
        for s in model_shapes(name, tp):
            if s["family"] in families:
                shapes[(s["family"], s["n"], s["k"])] = s["label"]
            if s["family"] == "bf16" and "wvsplitk_bf16" in families:  # the BF16 GEMMs vLLM's skinny path would take
                shapes[("wvsplitk_bf16", s["n"], s["k"])] = s["label"]
    jobs = []
    for (f, n, k), label in sorted(shapes.items()):
        for m in (vllm_ms if f in VLLM else ms):
            jobs.append({"family": f, "m": m, "n": n, "k": k, "label": label})
    for f in families:  # large-M point for the family's peak
        if f in VLLM:
            continue
        jobs.append({"family": f, "m": 16384, "n": PEAK_SHAPE[0], "k": PEAK_SHAPE[1], "label": "peak"})
    seen, uniq = set(), []
    for j in jobs:
        key = (j["family"], j["m"], j["n"], j["k"])
        if key not in seen:
            seen.add(key)
            uniq.append(j)
    return uniq

MOE_TOKENS = [1, 6, 12, 18, 24, 30, 36, 42, 48, 96, 192]
BMM_M = [1, 2, 6, 12, 18, 24, 30, 36, 42, 48, 96]
ATTN_BATCH = [1, 4, 8, 16]
ATTN_CTX = [1024, 8192, 32768, 131072]
ATTN_ROWS = [1, 6]
ATTN_PREFILL_TOKENS = [512, 2048, 8192, 16384]
ATTN_PREFILL_CACHED = [0, 8192]


def moe_shapes(model: str, tp: int, ep: int = 1) -> list[dict]:
    """Routed-expert layers of a model spec: local experts per rank, top_k, per-expert intermediate width n and hidden k.

    When ep > 1 (expert parallelism), each rank holds E // ep whole experts (width n). When ep == 1, emits whole
    experts (n) and, when tp > 1, the TP-sharded layer (n // tp). When `[kernels].moe_includes` contains `"shared"`,
    adds the fused shared expert count (`E + n_shared`, `top_k + n_shared`) so benchmarks match the fused MoE dispatch.
    """
    from . import core
    core._need_positive(tp=tp, ep=ep)
    m = core.Model(model)
    out = {}
    for sec in ("target", "draft"):
        e, dims = m.expert_cfg(sec), m.expert_dims(sec)
        if not (e and dims):
            continue
        fmt = m.spec.get("compute_format", {}).get("expert", "bf16")
        n_shared = m.fused_shared_count(sec)
        if ep > 1:
            local_e = max(1, int(e["num_experts"]) // ep) + n_shared
            widths = [dims[0]]
        else:
            local_e = int(e["num_experts"]) + n_shared
            widths = sorted({dims[0], dims[0] // tp} if tp > 1 else {dims[0]})
        top_k = int(e["top_k"]) + n_shared
        for n in widths:
            entry = {
                "experts": local_e, "top_k": top_k, "n": n, "k": dims[1], "fmt": fmt,
                "label": f"{m.spec['name']}:{sec}-experts",
            }
            if ep > 1:
                entry["ep"] = ep
                entry["global_experts"] = int(e["num_experts"]) + n_shared
            if n_shared:
                entry["shared_fused"] = n_shared
            out.setdefault((local_e, top_k, n, dims[1]), entry)
    return sorted(out.values(), key=lambda x: (x["experts"], x["n"], x["k"]))


def bmm_shapes(model: str, tp: int) -> list[dict]:
    """Per-rank batched-GEMM shapes declared in `[[bmm_ops]]` of a model spec (e.g. MLA W_UK / W_UV)."""
    from . import core
    core._need_positive(tp=tp)
    m = core.Model(model)
    out = {}
    for sec in ("target", "draft"):
        for op in core._bmm_ops(m, sec, tp):
            key = (op["b"], op["n"], op["k"], op["dtype"])
            out.setdefault(key, {"b": op["b"], "n": op["n"], "k": op["k"], "fmt": op["dtype"],
                                 "label": f"{m.spec['name']}:{op['name']}"})
    return sorted(out.values(), key=lambda x: (x["b"], x["n"], x["k"]))


def attn_shapes(model: str, tp: int) -> list[dict]:
    """Per-rank decode-attention shapes of a model spec's kv groups (q_heads, kv_heads, head_dim, kind).  A group is
    measured when it has q_heads and either kv_heads + head_dim (GQA) or `attn_head_dim` (latent / indexer; `attn_kind`
    mla or indexer, `attn_v_dim` the value width of MLA)."""
    from . import core
    core._need_positive(tp=tp)
    m = core.Model(model)
    out, seen = [], set()
    for g in m.spec.get("kv_groups", []):
        if "q_heads" not in g:
            continue
        qh = int(g["q_heads"])
        qh = max(1, math.ceil(qh / tp)) if g.get("q_heads_split", True) else qh
        if "kv_heads" in g and "head_dim" in g:
            kind, kvh, hd = "gqa", max(1, math.ceil(int(g["kv_heads"]) / tp)), int(g["head_dim"])
            kvb = 4.0 * kvh * hd  # the benchmark runs a BF16 cache
        elif "attn_head_dim" in g:
            kind, kvh, hd = g.get("attn_kind", "mla"), 1, int(g["attn_head_dim"])
            kvb = 2.0 * hd  # BF16 latent / key row (one head shared by K and V)
        else:
            continue
        key = (kind, qh, kvh, hd)
        if key in seen:
            continue
        seen.add(key)
        out.append({"kind": kind, "q_heads": qh, "kv_heads": kvh, "head_dim": hd, "v_dim": int(g.get("attn_v_dim", hd)),
                    "kv_bytes": kvb, "flops_per_head_token": float(g.get("flops_per_head_token", 4 * hd)),
                    "label": f"{m.spec['name']}:{g.get('name', kind)}"}
                   | ({"span": int(g["span"])} if "span" in g else {}))
    return out


def parse_moe_shape(text: str) -> dict:
    """`E,top_k,N,K[,fmt[,shared_fused[,ep]]]`: E local experts, top_k, per-expert intermediate width N, hidden size K."""
    p = text.split(",")
    if len(p) not in (4, 5, 6, 7):
        raise SystemExit(f"--moe-shape {text!r}: expected E,top_k,N,K[,fp8|bf16[,shared_fused[,ep]]]")
    e, t, n, k = (int(v) for v in p[:4])
    d = {"experts": e, "top_k": t, "n": n, "k": k, "fmt": p[4] if len(p) >= 5 else "bf16", "label": "--moe-shape"}
    if len(p) >= 6 and int(p[5]) > 0:
        d["shared_fused"] = int(p[5])
    if len(p) == 7 and int(p[6]) > 1:
        ep = int(p[6])
        d["ep"] = ep
        d["global_experts"] = e * ep
    return d


def parse_bmm_shape(text: str) -> dict:
    """`B,N,K[,bf16|fp8]`: batched GEMM [B, M, K] @ [B, K, N]."""
    p = text.split(",")
    if len(p) not in (3, 4):
        raise SystemExit(f"--bmm-shape {text!r}: expected B,N,K[,bf16|fp8]")
    bsz, n, k = (int(v) for v in p[:3])
    return {"b": bsz, "n": n, "k": k, "fmt": p[3] if len(p) == 4 else "bf16", "label": "--bmm-shape"}


def config_provenance(fmoe_config: Path | None = None, gemm_config: Path | None = None,
                      fmoe_swiglu_config: Path | None = None) -> dict:
    """Record SHA-256 and basename of explicit or env-set AITER tuning CSVs (never absolute paths)."""
    out = {}
    pairs = (
        ("fmoe", fmoe_config, "AITER_CONFIG_FMOE"),
        ("fmoe_swiglu_limit", fmoe_swiglu_config, "AITER_CONFIG_FMOE_SWIGLU_LIMIT"),
        ("gemm", gemm_config, "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE"),
    )
    for key, explicit, env_var in pairs:
        raw = str(explicit) if explicit is not None else os.environ.get(env_var, "").strip()
        if not raw:
            continue
        p = Path(raw)
        rec: dict = {"file": p.name, "env": env_var}
        if p.is_file():
            rec["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            rec["missing"] = True
        out[key] = rec
    return out


def parse_attn_shape(text: str) -> dict:
    """`QH,KVH,D[,kind[,V]]`: per-rank q heads, kv heads, head dim; kind gqa (default) / mla / indexer; V = MLA value width."""
    p = text.split(",")
    if not 3 <= len(p) <= 5:
        raise SystemExit(f"--attn-shape {text!r}: expected QH,KVH,D[,gqa|mla|indexer[,V]]")
    qh, kvh, hd = (int(v) for v in p[:3])
    kind = p[3] if len(p) > 3 else "gqa"
    v = int(p[4]) if len(p) > 4 else (512 if kind == "mla" and hd == 576 else hd)
    kvb = float(hd * 2) if kind in ("mla", "indexer") else 4.0 * kvh * hd
    return {"kind": kind, "q_heads": qh, "kv_heads": kvh, "head_dim": hd, "v_dim": v, "kv_bytes": kvb,
            "flops_per_head_token": float(2 * (hd + v) if kind == "mla" else 2 * hd if kind == "indexer" else 4 * hd),
            "label": "--attn-shape"}


def collective_sizes(hiddens: list[int], quick: bool, prefill_tokens: list[int] = ()) -> list[int]:
    """Powers of two, decode messages (rows x hidden x 2 B) and, per --ar-prefill-tokens, prefill-chunk messages: an
    engine may switch all-reduce paths between sizes (AITER's custom all-reduce stops at its size limit, then RCCL), so
    a chunk's exact message is worth a point of its own."""
    dec = {r * h * 2 for r in DECODE_ROWS for h in hiddens}
    pre = {t * h * 2 for t in prefill_tokens for h in hiddens}
    pw = POW2_SIZES[::3] if quick else POW2_SIZES
    return sorted(dec | pre | set(pw))


def stats(xs: list[float]) -> dict:
    s = sorted(xs)
    pick = lambda q: s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]  # noqa: E731
    return {"us": round(statistics.median(s), 3), "p10": round(pick(0.1), 3), "p90": round(pick(0.9), 3), "n": len(s)}


def preferred_collectives(records: list[dict]) -> list[dict]:
    """Per (ranks, bytes): the engine's graph all-reduce if measured, else RCCL in a graph, else eager RCCL."""
    order = {"rccl-graph": 1, "nccl-graph": 1, "rccl": 2, "nccl": 2, "gloo": 3}
    best = {}
    for r in records:
        if r.get("type") != "collective" or r.get("op") != "allreduce":
            continue
        if r["impl"].startswith("vllm") and r.get("backend") in (None, "pynccl"):
            continue  # vLLM fell back to its NCCL/RCCL path: the torch.distributed numbers already cover it
        impl = r["impl"]
        if impl.startswith("vllm"):  # the engine's all-reduce: in a graph beats everything, eager ranks last
            rank = 0 if impl.endswith("-graph") else 9
        else:
            rank = next((v for k, v in order.items() if impl.startswith(k)), 9)
        key = (r["ranks"], r["bytes"])
        if key not in best or rank < best[key][0]:
            best[key] = (rank, r)
    return [best[k][1] for k in sorted(best)]


# ------------------------------------------------------------------------------------------------ torch side
class Bench:
    def __init__(self, device: str):
        import torch
        self.torch = torch
        self.cuda = device != "cpu"
        self.dev = "cuda" if self.cuda else "cpu"

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()

    def time(self, fn, target_s=0.03, reps=3) -> tuple[float, int]:
        """Seconds per call: median of `reps` runs of n calls, n sized to about target_s."""
        torch = self.torch
        fn()
        fn()
        self.sync()
        if self.cuda:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

            def run(n):
                s.record()
                for _ in range(n):
                    fn()
                e.record()
                e.synchronize()
                return s.elapsed_time(e) / 1e3
        else:
            def run(n):
                t0 = time.perf_counter()
                for _ in range(n):
                    fn()
                return time.perf_counter() - t0
        one = max(run(1), 1e-6)
        n = int(min(500, max(3, target_s / one)))
        res = sorted(run(n) / n for _ in range(reps))
        return res[len(res) // 2], n

    def info(self) -> dict:
        torch = self.torch
        d = {"type": "info", "torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
             "cuda": torch.version.cuda, "host_gpus": torch.cuda.device_count() if self.cuda else 0}
        if self.cuda:
            p = torch.cuda.get_device_properties(0)
            d.update(device=torch.cuda.get_device_name(0), cu=p.multi_processor_count,
                     arch=getattr(p, "gcnArchName", None), vram_gib=round(p.total_memory / 2**30, 1))
        else:
            d.update(device="CPU (smoke test, not a GPU measurement)", cu=os.cpu_count())
        for mod, dist in (("aiter", "amd-aiter"), ("vllm", "vllm")):
            try:
                import importlib.metadata as md
                d[mod] = md.version(dist)
            except Exception:
                d[mod] = None
        return d

    def _reduce_read(self, gib: float, n: int) -> list[dict]:
        """Read and write bandwidth of one n-byte buffer through reductions and fill_ (own scope: buffers freed)."""
        torch = self.torch
        x = torch.ones(n // 4, dtype=torch.float32, device=self.dev)
        y = torch.empty_like(x)
        t1, it = self.time(x.sum, 0.2)
        t2, _ = self.time(lambda: torch.amax(x), 0.2)
        read = {"type": "hbm", "op": "read", "gib": gib, "gbps": round(n / min(t1, t2) / 1e9, 1),
                "via": "min(sum,amax)", "iters": it}
        t, it = self.time(lambda: y.fill_(3.0), 0.2)
        return [read, {"type": "hbm", "op": "write", "gib": gib, "gbps": round(n / t / 1e9, 1), "iters": it}]

    def _gemv_read(self, gib: float, n: int) -> dict:
        """Weight streaming as decode does it: a skinny BF16 GEMM (M=8) over one large weight matrix.

        Reduction kernels (sum/amax) under-read HBM on some GPUs (MI308X: 3.1 vs ~4.9 TB/s seen in MoE expert reads).
        """
        torch = self.torch
        k = 8192
        rows = max(1, n // (2 * k))
        w = torch.empty(rows, k, dtype=torch.bfloat16, device=self.dev).normal_()
        a = torch.randn(8, k, dtype=torch.bfloat16, device=self.dev)
        wt = w.t()
        t, it = self.time(lambda: torch.matmul(a, wt), 0.2)
        return {"type": "hbm", "op": "read", "gib": gib, "gbps": round(rows * k * 2 / t / 1e9, 1),
                "via": "gemv_m8_bf16", "iters": it}

    def hbm(self, gibs: list[float]) -> list[dict]:
        out = []
        for gib in gibs:
            n = int(gib * (1 << 30))
            out += self._reduce_read(gib, n)
            if self.cuda:
                self.torch.cuda.empty_cache()
            out.append(self._gemv_read(gib, n))
            if self.cuda:
                self.torch.cuda.empty_cache()
        return out

    def fp8(self):
        torch = self.torch
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") if self.cuda else ""
        return torch.float8_e4m3fnuz if arch.startswith("gfx94") else torch.float8_e4m3fn

    def families(self, wanted: list[str] | None) -> tuple[list[str], dict]:
        avail, why = [], {}
        cand = list(GENERIC) + list(AITER)
        for f in wanted or cand:
            if f not in cand + list(VLLM):
                why[f] = "unknown family"
            elif not self.cuda and f != "bf16":
                why[f] = "needs a GPU"
            elif f in VLLM:
                try:
                    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl  # noqa: F401
                    avail.append(f)
                except Exception as e:
                    why[f] = f"vLLM ROCm GEMM dispatcher not importable: {e!r}"[:160]
            elif f in AITER:
                try:
                    import aiter  # noqa: F401
                    avail.append(f)
                except Exception as e:
                    why[f] = f"aiter not importable: {e!r}"[:160]
            else:
                avail.append(f)
        ok = []
        for f in avail:  # probe once with a small shape; a family the GPU cannot run is skipped, not retried per point
            try:
                fn, _ = self.gemm_fn(f, 16, 256, 256)
                fn()
                self.sync()
                ok.append(f)
            except Exception as e:
                why[f] = f"probe failed: {e!r}"[:200]
        return ok, why

    def gemm_fn(self, fam: str, m: int, n: int, k: int):
        torch, dev = self.torch, self.dev
        es = 2 if fam in ("bf16", "wvsplitk_bf16") else 1
        nb = int(min(16, max(1, math.ceil((1 << 30) / max(1, n * k * es))))) if self.cuda else 1
        i = [0]
        if fam == "bf16":
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            ws = [torch.randn(n, k, device=dev, dtype=torch.bfloat16) for _ in range(nb)]

            def fn():
                i[0] = (i[0] + 1) % nb
                return torch.matmul(x, ws[i[0]].t())
            return fn, nb
        if fam == "wvsplitk_bf16":
            from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            ws = [torch.randn(n, k, device=dev, dtype=torch.bfloat16) for _ in range(nb)]

            def fn():
                i[0] = (i[0] + 1) % nb
                return rocm_unquantized_gemm_impl(x, ws[i[0]], None)
            return fn, nb
        f8 = self.fp8()
        if fam == "fp8_pertensor_hipblaslt":
            x = torch.randn(m, k, device=dev).to(f8)
            ws = [torch.randn(n, k, device=dev).to(f8) for _ in range(nb)]
            one = torch.tensor(1.0, device=dev)

            def fn():
                i[0] = (i[0] + 1) % nb
                return torch._scaled_mm(x, ws[i[0]].t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
            return fn, nb
        import aiter
        if fam == "fp8_pertensor_aiter":
            x = torch.randn(m, k, device=dev).to(f8)
            ws = [torch.randn(n, k, device=dev).to(f8) for _ in range(nb)]
            xs = torch.ones(m, 1, device=dev, dtype=torch.float32)
            wsc = torch.ones(1, n, device=dev, dtype=torch.float32)

            def fn():
                i[0] = (i[0] + 1) % nb
                return aiter.gemm_a8w8(x, ws[i[0]], xs, wsc, None, torch.bfloat16)
            return fn, nb
        g = 128
        if k % g:
            raise ValueError(f"block-scale GEMM needs K divisible by {g}")
        xq = torch.randn(m, k, device=dev).to(f8)
        xsc = torch.ones(m, k // g, device=dev, dtype=torch.float32)
        wsc = torch.ones(math.ceil(n / g), k // g, device=dev, dtype=torch.float32)
        ws = [torch.randn(n, k, device=dev).to(f8) for _ in range(nb)]
        if fam == "blockscale_ck":
            def fn():
                i[0] = (i[0] + 1) % nb
                return aiter.gemm_a8w8_blockscale(xq, ws[i[0]], xsc, wsc, torch.bfloat16)
            return fn, nb
        from aiter.ops.shuffle import shuffle_weight
        wq = [shuffle_weight(w, layout=(16, 16)) for w in ws]
        xs_col = xsc.t().contiguous().view(*xsc.shape)  # transposed scale layout, as vLLM passes it

        def fn():
            i[0] = (i[0] + 1) % nb
            return aiter.gemm_a8w8_blockscale_bpreshuffle(xq, wq[i[0]], xs_col, wsc, dtype=torch.bfloat16)
        return fn, nb

    def gemm(self, job: dict, *, repeats: int = 1) -> dict:
        f, m, n, k = job["family"], job["m"], job["n"], job["k"]
        rec = {"type": "gemm", "family": f, "label": job.get("label"), "m": m, "n": n, "k": k}
        try:
            fn, nb = self.gemm_fn(f, m, n, k)
            t, it = self.time(fn)
            if f in VLLM:
                # graph replay as vLLM decodes, one call per weight buffer so each replay reads >= 1 GiB cold;
                # the kernels that ran are recorded, since the dispatcher falls back to hipBLASLt where wvSplitK can't run
                from .kernelbench import _time_fn
                rec["eager_us"] = round(t * 1e6, 2)
                rec["kernels"] = self.kernel_names(fn)
                fb = _is_wvsplitk_fallback(rec["kernels"])
                if fb is not None:
                    rec["fallback"] = fb
                trials = [_time_fn(self, fn, graph_replay=True, chain=nb) * 1e6 for _ in range(max(1, repeats))]
                us = statistics.median(trials)
                it = None
                rec["timing"] = "graph_replay"
                if len(trials) > 1:
                    rec["us_repeats"] = [round(x, 2) for x in trials]
                    rec["us_spread_pct"] = round(100.0 * (max(trials) - min(trials)) / us, 2) if us > 0 else 0.0
            else:
                trials = [t * 1e6] + [self.time(fn)[0] * 1e6 for _ in range(max(1, repeats) - 1)]
                us = statistics.median(trials)
                if len(trials) > 1:
                    rec["us_repeats"] = [round(x, 2) for x in trials]
                    rec["us_spread_pct"] = round(100.0 * (max(trials) - min(trials)) / us, 2) if us > 0 else 0.0
            return rec | {"us": round(us, 2),
                          "tflops": round(2.0 * m * n * k / (us * 1e-6) / 1e12, 2) if us > 0 else 0.0,
                          "nbuf": nb, "iters": it}
        except Exception as e:  # recorded, never fatal
            return rec | {"type": "gemm_error", "error": repr(e)[:300]}
        finally:
            if self.cuda:
                self.torch.cuda.empty_cache()

    def kernel_names(self, fn) -> list[str] | str:
        """Names of the GPU kernels one call of `fn` launches (profiler), or the error as a string."""
        torch = self.torch
        try:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                fn()
                self.sync()
            names = {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
            return sorted(n[:120] for n in names)
        except Exception as e:
            return f"profiler failed: {e!r}"[:200]

    def kernel_min(self, kernels: int = 256) -> dict:
        torch = self.torch
        x = torch.zeros(1, device=self.dev)
        if not self.cuda:
            t, _ = self.time(lambda: x.add_(1.0))
            return {"type": "kernel_min", "us": round(t * 1e6, 3), "what": "one-element add, eager on CPU (smoke)"}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                x.add_(1.0)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(kernels):
                x.add_(1.0)
        t, _ = self.time(g.replay, 0.05)
        eager, _ = self.time(lambda: x.add_(1.0))
        return {"type": "kernel_min", "us": round(t * 1e6 / kernels, 3),
                "what": f"{kernels} one-element adds in one graph, replay time per kernel; eager launch "
                        f"{eager * 1e6:.2f} us"}


def _gather(dist, torch, samples: list[float], n: int, err: str | None, world: int, group) -> list[list[float] | None]:
    """All ranks' sample lists over a CPU group without pickling (None for a rank that failed or has none)."""
    t = torch.full((n + 1,), float("nan"), dtype=torch.float64)
    if err is None and len(samples) == n:
        t[0] = 0.0
        t[1:] = torch.tensor(samples, dtype=torch.float64)
    else:
        t[0] = 1.0
        if err:
            print(f"rank {dist.get_rank()}: {err}", file=sys.stderr, flush=True)
    out = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(out, t, group=group)
    return [None if o[0].item() != 0.0 else o[1:].tolist() for o in out]


def _exit_now():
    """Leave a collective worker without process-group teardown; everything was already written and flushed."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _coll_worker(rank: int, world: int, port: int, tps: list[int], sizes: list[int], device: str, out: str,
                 samples: int, chain: int):
    import torch
    import torch.distributed as dist
    cuda = device != "cpu"
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if cuda else "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=world)
    cpu_pg = dist.new_group(backend="gloo")
    lib = ("rccl" if getattr(torch.version, "hip", None) else "nccl") if cuda else "gloo"
    groups = {}
    for tp in tps:  # every rank must create every group, in the same order
        groups[tp] = [dist.new_group(list(range(s, s + tp))) for s in range(0, world - world % tp, tp)]

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def timer():
        if cuda:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            return (lambda: s.record()), (lambda: (e.record(), e.synchronize(), s.elapsed_time(e) * 1e3)[2])
        box = [0.0]
        return (lambda: box.__setitem__(0, time.perf_counter())), (lambda: (time.perf_counter() - box[0]) * 1e6)

    def emit(r):
        with open(out, "a", encoding="utf-8") as f:  # one line per record as soon as it exists: a later crash keeps earlier results
            f.write(json.dumps(r) + "\n")

    # every eager measurement (all group sizes, all message sizes) before any graph capture, which is the risky part
    for impl, tp, nbytes in [(i, t, n) for i in (lib, f"{lib}-graph") for t in tps for n in sizes]:
        mine = rank // tp
        pg = groups[tp][mine] if mine < len(groups[tp]) else None
        samp, err = [], None
        if pg is not None:
            try:
                x = torch.ones(max(1, nbytes // 2), dtype=torch.bfloat16, device="cuda" if cuda else "cpu")
                if impl == lib:
                    k = 8

                    def enqueue():
                        for _ in range(k):
                            dist.all_reduce(x, group=pg)
                else:
                    if not cuda:
                        raise RuntimeError("graph capture needs a GPU")
                    k = chain
                    for _ in range(3):
                        dist.all_reduce(x, group=pg)
                    sync()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for _ in range(k):
                            dist.all_reduce(x, group=pg)
                    enqueue = g.replay
                for _ in range(5):
                    enqueue()
                sync()
                start, stop = timer()
                for _ in range(samples):
                    x.fill_(1.0)
                    sync()
                    dist.barrier(group=pg)  # align the group's ranks before each sample
                    sync()
                    start()
                    enqueue()
                    samp.append(stop() / k)
                sync()
                got, want = float(x[0].item()), float(tp) ** k  # sum of ones, k chained: tp**k (exact)
                if got != want:
                    samp, err = [], f"wrong result after {k} chained all-reduces: {got} != {want}"
            except Exception as e:
                err = repr(e)[:240]
        if pg is None:
            err = "not in a group"
        allv = _gather(dist, torch, samp, samples, err, world, cpu_pg)
        if rank == 0:
            for gi, _ in enumerate(groups[tp]):
                rs = [allv[r] for r in range(gi * tp, gi * tp + tp)]
                errs = ([err] if err and gi == 0 else []) + (["failed on another rank (see its stderr)"]
                                                               if any(v is None for v in rs) else [])
                base = {"op": "allreduce", "ranks": tp, "bytes": nbytes, "impl": impl, "group": gi,
                        "what": f"torch.distributed all_reduce, TP{tp} group {gi} of {len(groups[tp])} "
                                f"active together, {f'graph replay of {chain} chained calls' if impl.endswith('graph') else 'eager'}"}
                if errs:
                    emit(base | {"type": "unsupported", "error": errs[0]})
                    continue
                per = [max(col) for col in zip(*rs)]
                emit(base | {"type": "collective"} | stats(per))
        dist.barrier(group=cpu_pg)
    dist.barrier(group=cpu_pg)
    _exit_now()  # NCCL teardown after graph-captured collectives can hang (MI308X, 2026-12-03): skip it


def _vllm_worker(rank: int, world: int, port: int, sizes: list[int], out: str, samples: int, chain: int):
    """Experimental: the all-reduce of vLLM's own TP group (custom / AITER AR), eager and in a graph."""
    import torch
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                      LOCAL_RANK=str(rank))
    torch.cuda.set_device(rank)
    try:
        from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
        from vllm.distributed.parallel_state import (
            ensure_model_parallel_initialized,
            get_tp_group,
            graph_capture,
            init_distributed_environment,
        )
        from vllm.platforms import current_platform
        backend = str(current_platform.dist_backend)
        # vLLM's communicators read the current config when they are created and when they run, so it has to stay
        # current for this worker's whole life; the process ends when the worker returns, hence no matching __exit__.
        ctx = set_current_vllm_config(VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=world)))
        ctx.__enter__()
        init_distributed_environment(world_size=world, rank=rank, distributed_init_method="env://", local_rank=rank,
                                     backend=backend)
        ensure_model_parallel_initialized(world, 1, backend=backend)
        tp = get_tp_group()
    except Exception as e:
        if rank == 0:
            Path(out).write_text(json.dumps({"type": "unsupported", "impl": "vllm", "op": "allreduce", "ranks": world,
                                             "bytes": 0, "error": f"vLLM init: {e!r}"[:300]}) + "\n", encoding="utf-8")
        return
    cpu_pg = dist.new_group(backend="gloo")
    dc = tp.device_communicator

    def backend_for(x):
        """Which custom path vLLM's all_reduce would take for this tensor (recorded with every measurement)."""
        for attr, test, name in (("qr_comm", "should_quick_allreduce", "quick_reduce"),
                                 ("aiter_ar_comm", "should_custom_ar", "aiter_custom"),
                                 ("ca_comm", "should_custom_ar", "custom")):
            c = getattr(dc, attr, None)
            if attr == "aiter_ar_comm" and not getattr(dc, "use_aiter_allreduce", False):
                continue
            try:
                if c is not None and not getattr(c, "disabled", False) and getattr(c, test)(x):
                    return name
            except Exception:
                continue
        return "pynccl"

    def emit(r):
        if rank == 0:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")

    for mode, nbytes in [(m, n) for m in ("vllm-eager", "vllm-graph") for n in sizes]:
        samp, err, backend = [], None, None
        try:
            x = torch.ones(max(1, nbytes // 2), dtype=torch.bfloat16, device="cuda")
            backend = backend_for(x)
            box = [x]
            if mode == "vllm-eager":
                k = 8

                def enqueue():
                    y = x
                    for _ in range(k):
                        y = tp.all_reduce(y)
                    box[0] = y
            else:
                k = chain
                with graph_capture(torch.device("cuda", rank)) as gctx:
                    y = x
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=gctx.stream):
                        for _ in range(k):
                            y = tp.all_reduce(y)
                box[0] = y
                enqueue = g.replay
            for _ in range(5):
                enqueue()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(samples):
                x.fill_(1.0)
                torch.cuda.synchronize()
                dist.barrier(group=cpu_pg)
                s.record()
                enqueue()
                e.record()
                e.synchronize()
                samp.append(s.elapsed_time(e) * 1e3 / k)
            torch.cuda.synchronize()
            got, want = float(box[0].reshape(-1)[0].item()), float(world) ** k
            if got != want:
                samp, err = [], f"wrong result after {k} chained all-reduces: {got} != {want}"
        except Exception as ex:
            err = repr(ex)[:240]
        allv = _gather(dist, torch, samp, samples, err, world, cpu_pg)
        if rank == 0:
            kind = "graph" if mode.endswith("graph") else "eager"
            impl = f"vllm-{backend.replace('_', '-')}-{kind}" if backend else mode  # e.g. vllm-aiter-custom-graph
            base = {"op": "allreduce", "ranks": world, "bytes": nbytes, "impl": impl, "backend": backend,
                    "what": f"vLLM TP group all_reduce ({type(dc).__name__}, path {backend}), "
                            f"{f'graph replay of {chain} chained calls' if mode.endswith('graph') else 'eager'}"}
            if any(v is None for v in allv):
                emit(base | {"type": "unsupported", "error": err or "failed on another rank (see its stderr)"})
            else:
                emit(base | {"type": "collective"} | stats([max(c) for c in zip(*allv)]))
    dist.barrier(group=cpu_pg)
    _exit_now()


# ------------------------------------------------------------------------------------------------ driver


def _write(path: Path, rows: list[dict]):
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(argv: list[str] | None = None) -> int:
    from .core import ServedfloorError
    try:
        return _main(argv)
    except ServedfloorError as e:
        raise SystemExit(f"servedfloor-collect: {e}") from None


def _main(argv: list[str] | None) -> int:
    ap = argparse.ArgumentParser(prog="servedfloor-collect", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="output directory (created; existing files are replaced)")
    ap.add_argument("--name", required=True, help="device profile name")
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu", help="cpu = smoke test of the code paths only")
    ap.add_argument("--quick", action="store_true", help="fewer M points, shapes, sizes and samples")
    ap.add_argument("--families", nargs="*", help=f"GEMM families (default: all available of {GENERIC + AITER}; "
                    f"{VLLM[0]} times vLLM's ROCm BF16 dispatcher, default M 1-4 plus --m, and must be named)")
    ap.add_argument("--model", action="append", default=[], help="also time the GEMM shapes this model spec serves")
    ap.add_argument("--tp", type=int, default=8, help="TP size for --model shapes")
    ap.add_argument("--ep", type=int, default=1,
                    help="EP size for --model MoE shapes (1 = whole + TP-sharded; >1 = E // ep whole experts per rank)")
    ap.add_argument("--m", type=int, nargs="*", default=[], help="extra M values")
    ap.add_argument("--gemm-repeats", type=int, default=1, help="repeat each GEMM point N times and record median/spread")
    ap.add_argument("--shape", action="append", default=[], help="extra N,K shape")
    ap.add_argument("--hbm-gib", type=float, nargs="*", default=[1, 4, 16])
    ap.add_argument("--tp-sizes", type=int, nargs="*", default=[2, 4, 8])
    ap.add_argument("--hidden", type=int, nargs="*", default=[5120, 6144, 8192], help="hidden sizes for decode messages")
    ap.add_argument("--ar-prefill-tokens", type=int, nargs="*", default=[], metavar="T",
                    help="also time the all-reduce of a T-token prefill chunk (T x hidden x 2 B) for each --hidden")
    ap.add_argument("--gpus", type=int, help="GPUs used for collectives (default: all)")
    ap.add_argument("--vllm-ar", action="store_true", help="experimental: also time vLLM's own TP all-reduce")
    ap.add_argument("--board-hbm-gbps", type=float, help="nominal board bandwidth stored for --board comparisons")
    ap.add_argument("--moe", action="store_true", help="time grouped-MoE layers (on by default with --model; needs "
                    "--model with experts or --moe-shape)")
    ap.add_argument("--attention", action="store_true", help="time decode attention / indexer layers (on by default with "
                    "--model; needs --model with kv groups or --attn-shape)")
    ap.add_argument("--bmm", action="store_true", help="time batched-GEMM layers (on by default with --model when "
                    "bmm_ops exist, or with --bmm-shape)")
    ap.add_argument("--moe-shape", action="append", default=[], metavar="E,TOPK,N,K[,fp8|bf16[,SHARED]]",
                    help="extra routed-expert layer: experts, top_k, per-expert intermediate width, hidden size")
    ap.add_argument("--attn-shape", action="append", default=[], metavar="QH,KVH,D[,gqa|mla|indexer[,V]]",
                    help="extra per-rank decode-attention shape: q heads, kv heads, head dim")
    ap.add_argument("--bmm-shape", action="append", default=[], metavar="B,N,K[,bf16|fp8]",
                    help="extra batched-GEMM shape: batch heads B, output width N, inner K")
    ap.add_argument("--moe-tokens", type=int, nargs="*", default=MOE_TOKENS, help="tokens per MoE layer call")
    ap.add_argument("--moe-routing", choices=("uniform", "powerlaw", "zipf"), default="uniform",
                    help="expert routing distribution for MoE micro-benchmarks (default: uniform)")
    ap.add_argument("--moe-zipf-alpha", type=float, default=1.1,
                    help="Zipf/power-law exponent for --moe-routing powerlaw|zipf (default: 1.1)")
    ap.add_argument("--moe-cold-mall-mib", type=float, default=384.0,
                    help="minimum rotated MoE weight footprint in MiB on GPU to flush >256 MiB MALL/L2 (default: 384; 0 disables)")
    ap.add_argument("--moe-ep-mask", action=argparse.BooleanOptionalAction, default=True,
                    help="for EP > 1 shapes, route over global experts and pass local expert_mask/expert_map (default: on)")
    ap.add_argument("--moe-quant-type", choices=("per_1x128", "per_128x128", "per_token"), default="per_1x128",
                    help="AITER fused_moe QuantType for FP8 MoE benchmarks (default: per_1x128)")
    ap.add_argument("--moe-swiglu-limit", type=float, metavar="X",
                    help="clamp the SwiGLU inputs at X in AITER fused_moe (DeepSeek-V4: 10); AITER then reads its tuned "
                         "configs from AITER_CONFIG_FMOE_SWIGLU_LIMIT, not AITER_CONFIG_FMOE")
    ap.add_argument("--bmm-m", type=int, nargs="*", default=BMM_M, help="M token counts for BMM benchmarks")
    ap.add_argument("--attn-batch", type=int, nargs="*", default=ATTN_BATCH)
    ap.add_argument("--attn-ctx", type=int, nargs="*", default=ATTN_CTX)
    ap.add_argument("--attn-rows", type=int, nargs="*", default=ATTN_ROWS, help="query rows per request")
    ap.add_argument("--attn-prefill-tokens", type=int, nargs="*", default=ATTN_PREFILL_TOKENS,
                    help="new tokens of one request for causal prefill attention (GQA shapes, with the attention section)")
    ap.add_argument("--attn-prefill-cached", type=int, nargs="*", default=ATTN_PREFILL_CACHED,
                    help="cached tokens before them")
    ap.add_argument("--graph-replay", action="store_true",
                    help="capture MoE, attention and BMM kernels in CUDA/HIP graphs and time graph replay")
    ap.add_argument("--fmoe-config", type=Path,
                    help="explicit AITER_CONFIG_FMOE CSV path (exported before aiter import; SHA-256 recorded in device JSON)")
    ap.add_argument("--fmoe-swiglu-config", type=Path,
                    help="explicit AITER_CONFIG_FMOE_SWIGLU_LIMIT CSV path (used with --moe-swiglu-limit; SHA-256 recorded)")
    ap.add_argument("--gemm-config", type=Path,
                    help="explicit AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE CSV path (exported; SHA-256 recorded)")
    ap.add_argument("--bench-impl", nargs="*", help="only MoE / attention / BMM implementations whose name contains one of these")
    ap.add_argument("--bench-time-cap", type=float, default=900.0, metavar="S",
                    help="ceiling in seconds for each of the MoE, attention and BMM sections, shared fairly between their (shape, "
                    "implementation) units; what does not fit is recorded as skipped")
    ap.add_argument("--skip", nargs="*", default=[], choices=("hbm", "gemm", "kernel-min", "collectives", "moe", "attention",
                                                         "attn-prefill", "bmm"))
    a = ap.parse_args(argv)
    from . import core
    core._need_positive(tp=a.tp, ep=a.ep, gemm_repeats=a.gemm_repeats)
    if any(t < 1 for t in a.ar_prefill_tokens + a.hidden):
        raise SystemExit("--ar-prefill-tokens and --hidden must be positive")
    if a.fmoe_config is not None:
        core._need_file(a.fmoe_config, "fmoe config")
        os.environ["AITER_CONFIG_FMOE"] = str(a.fmoe_config.resolve())
    if a.moe_swiglu_limit is not None and not (math.isfinite(a.moe_swiglu_limit) and a.moe_swiglu_limit > 0):
        raise SystemExit("--moe-swiglu-limit must be a positive finite number")
    if a.fmoe_swiglu_config is not None:
        if a.moe_swiglu_limit is None:
            raise SystemExit("--fmoe-swiglu-config needs --moe-swiglu-limit: AITER reads that table only for clamped calls, "
                             "and timing unclamped calls with it recorded would describe another kernel")
        core._need_file(a.fmoe_swiglu_config, "fmoe swiglu-limit config")
        os.environ["AITER_CONFIG_FMOE_SWIGLU_LIMIT"] = str(a.fmoe_swiglu_config.resolve())
    elif a.moe_swiglu_limit is not None and not os.environ.get("AITER_CONFIG_FMOE_SWIGLU_LIMIT", "").strip():
        print("warning: --moe-swiglu-limit without --fmoe-swiglu-config or AITER_CONFIG_FMOE_SWIGLU_LIMIT: AITER's "
              "default configs will be timed, which can be several times slower than a serving engine's tuned table",
              file=sys.stderr, flush=True)
    if a.gemm_config is not None:
        core._need_file(a.gemm_config, "gemm config")
        os.environ["AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE"] = str(a.gemm_config.resolve())
    try:
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit("servedfloor-collect needs PyTorch built for your GPU (ROCm or CUDA)") from None
    b = Bench(a.device)
    if a.device == "gpu" and not b.torch.cuda.is_available():
        raise SystemExit("no GPU visible to PyTorch (use --device cpu for a smoke test)")
    a.out.mkdir(parents=True, exist_ok=True)
    rec_p, rccl_p, extra_p, all_p = (a.out / n for n in ("records.jsonl", "rccl.jsonl", "extra.jsonl",
                                                            "collectives-all.jsonl"))
    for p in (rec_p, rccl_p, extra_p, all_p):
        p.write_text("", encoding="utf-8")
    info = b.info()
    fams, why = b.families(a.families)
    info["families"] = fams
    info["families_skipped"] = why
    cfgs = config_provenance(a.fmoe_config, a.gemm_config, a.fmoe_swiglu_config)
    if cfgs:
        info["configs"] = cfgs
    if a.graph_replay:
        info["graph_replay"] = True
    info["note"] = (f"{info.get('device')}: measured by servedfloor-collect {('(quick) ' if a.quick else '')}on "
                    f"{time.strftime('%Y-%m-%d')}. Stream read/write; GEMM times per family and shape with weights "
                    f"rotated over >= 1 GiB; graph-replayed minimum kernel time; all-reduce per call. Not datasheet "
                    f"peaks.")
    _write(rec_p, [info])
    print(f"device {info.get('device')}  families {fams}  skipped {why}", flush=True)

    if "hbm" not in a.skip:
        gibs = [g for g in a.hbm_gib if a.device == "gpu" or g <= 1] or [0.25]
        _write(rec_p, b.hbm(gibs if not a.quick else gibs[:2]))
        print("hbm done", flush=True)
    if "gemm" not in a.skip:
        shapes = [tuple(int(v) for v in s.split(",")) for s in a.shape]
        jobs = plan(fams, a.quick, [(m, a.tp) for m in a.model], a.m, shapes)
        if a.device == "cpu":
            jobs = [j for j in jobs if j["m"] * j["n"] * j["k"] <= 1 << 31]
        for i, j in enumerate(jobs):
            _write(rec_p, [b.gemm(j, repeats=a.gemm_repeats)])
            if i % 25 == 0:
                print(f"gemm {i + 1}/{len(jobs)}", flush=True)
    from . import kernelbench
    want_moe = ("moe" not in a.skip) and (a.moe or bool(a.model) or bool(a.moe_shape))
    want_attn = ("attention" not in a.skip) and (a.attention or bool(a.model) or bool(a.attn_shape))
    model_bmms = [s for m in a.model for s in bmm_shapes(m, a.tp)]
    want_bmm = ("bmm" not in a.skip) and (a.bmm or bool(model_bmms) or bool(a.bmm_shape))
    if want_moe:
        shapes = [s for m in a.model for s in moe_shapes(m, a.tp, a.ep)] + [parse_moe_shape(t) for t in a.moe_shape]
        try:
            recs = kernelbench.run_moe(b, shapes, a.moe_tokens, a.bench_time_cap, a.bench_impl,
                                       emit=lambda r: _write(rec_p, [r]),
                                       graph_replay=a.graph_replay, quant_type=a.moe_quant_type,
                                       swiglu_limit=a.moe_swiglu_limit,
                                       routing_dist=a.moe_routing, zipf_alpha=a.moe_zipf_alpha,
                                       cold_mall_mib=a.moe_cold_mall_mib, ep_mask=a.moe_ep_mask)
        except Exception as e:  # a section's failure must not cost the sections after it
            recs = [kernelbench._skipped("moe", "section", f"{e!r}")]
            _write(rec_p, recs)
        print(f"moe: {sum(r['type'] == 'moe' for r in recs)} points, {sum(r['type'] == 'bench_skipped' for r in recs)} skipped",
              flush=True)
    if want_attn:
        shapes = [s for m in a.model for s in attn_shapes(m, a.tp)] + [parse_attn_shape(t) for t in a.attn_shape]
        try:
            recs = kernelbench.run_attn(b, shapes, a.attn_batch, a.attn_ctx, a.attn_rows, a.bench_time_cap, a.bench_impl,
                                        emit=lambda r: _write(rec_p, [r]), graph_replay=a.graph_replay)
        except Exception as e:
            recs = [kernelbench._skipped("attention", "section", f"{e!r}")]
            _write(rec_p, recs)
        print(f"attention: {sum(r['type'] == 'attn' for r in recs)} points, "
              f"{sum(r['type'] == 'bench_skipped' for r in recs)} skipped", flush=True)
        gqa = [s for s in shapes if s["kind"] == "gqa"]
        if gqa and "attn-prefill" not in a.skip:
            try:
                recs = kernelbench.run_attn_prefill(b, gqa, a.attn_prefill_tokens, a.attn_prefill_cached,
                                                    a.bench_time_cap, a.bench_impl, emit=lambda r: _write(rec_p, [r]))
            except Exception as e:
                recs = [kernelbench._skipped("attn_prefill", "section", f"{e!r}")]
                _write(rec_p, recs)
            print(f"prefill attention: {sum(r['type'] == 'attn_prefill' for r in recs)} points, "
                  f"{sum(r['type'] == 'bench_skipped' for r in recs)} skipped", flush=True)
        sparse = [s for s in shapes if s["kind"] == "mla" and s.get("span")]
        if sparse and "attn-prefill" not in a.skip:
            try:
                recs = kernelbench.run_attn_prefill_sparse(b, sparse, a.attn_prefill_tokens, a.attn_prefill_cached,
                                                           a.bench_time_cap, a.bench_impl, emit=lambda r: _write(rec_p, [r]))
            except Exception as e:
                recs = [kernelbench._skipped("attn_prefill_sparse", "section", f"{e!r}")]
                _write(rec_p, recs)
            print(f"sparse prefill attention: {sum(r['type'] == 'attn_prefill_sparse' for r in recs)} points, "
                  f"{sum(r['type'] == 'bench_skipped' for r in recs)} skipped", flush=True)
    if want_bmm:
        shapes = model_bmms + [parse_bmm_shape(t) for t in a.bmm_shape]
        try:
            recs = kernelbench.run_bmm(b, shapes, a.bmm_m, a.bench_time_cap, a.bench_impl,
                                       emit=lambda r: _write(rec_p, [r]), graph_replay=a.graph_replay)
        except Exception as e:
            recs = [kernelbench._skipped("bmm", "section", f"{e!r}")]
            _write(rec_p, recs)
        print(f"bmm: {sum(r['type'] == 'bmm' for r in recs)} points, "
              f"{sum(r['type'] == 'bench_skipped' for r in recs)} skipped", flush=True)
    floors = []
    if "kernel-min" not in a.skip:
        try:
            floors.append(b.kernel_min())
        except Exception as e:
            print(f"minimum kernel duration failed: {e!r}", flush=True)
        _write(extra_p, floors)  # written now: a later collective crash keeps it
    if "collectives" not in a.skip:
        import torch.multiprocessing as mp
        world = a.gpus or (b.torch.cuda.device_count() if a.device == "gpu" else 2)
        tps = [t for t in a.tp_sizes if 2 <= t <= world]
        sizes = collective_sizes(a.hidden, a.quick, a.ar_prefill_tokens)
        samples = 30 if a.quick else 200
        if tps:
            out = a.out / "coll.part.jsonl"
            out.write_text("", encoding="utf-8")
            try:
                mp.spawn(_coll_worker, args=(world, _free_port(), tps, sizes, a.device, str(out), samples, 32),
                         nprocs=world, join=True)
            except Exception as e:  # keep whatever was written before the failure
                print(f"collective workers failed: {e!r}", flush=True)
                _write(all_p, [{"type": "unsupported", "impl": "torch.distributed", "op": "allreduce", "ranks": 0,
                                "bytes": 0, "error": f"worker processes failed: {e!r}"[:300]}])
            coll = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
            out.unlink()
            if a.vllm_ar and a.device == "gpu":
                for tp in tps:
                    vout = a.out / f"vllm-tp{tp}.part.jsonl"
                    vout.write_text("", encoding="utf-8")
                    try:
                        mp.spawn(_vllm_worker, args=(tp, _free_port(), sizes, str(vout), samples, 32), nprocs=tp,
                                 join=True)
                    except Exception as e:
                        coll.append({"type": "unsupported", "impl": "vllm", "op": "allreduce", "ranks": tp,
                                     "bytes": 0, "error": repr(e)[:300]})
                    if vout.exists():
                        coll += [json.loads(x) for x in vout.read_text(encoding="utf-8").splitlines() if x.strip()]
                        vout.unlink()
            _write(all_p, coll)
            _write(rccl_p, [{"type": "rccl", "cfg": f"tp{r['ranks']}", "op": "allreduce", "ranks": r["ranks"],
                             "bytes": r["bytes"], "us": r["us"],
                             "busbw_gbps": round(2 * (r["ranks"] - 1) / r["ranks"] * r["bytes"] / (r["us"] * 1e3), 3)}
                            for r in coll if r["type"] == "collective" and r["impl"] in ("rccl", "nccl", "gloo")
                            and r.get("group") == 0])
            first_group = [r for r in coll if r.get("group", 0) == 0]
            for r in preferred_collectives(first_group):
                floors.append({"type": "collective", "impl": r["impl"], "op": "allreduce", "ranks": r["ranks"],
                               "bytes": r["bytes"], "us": r["us"], "what": r["what"]}
                              | ({"backend": r["backend"]} if r.get("backend") else {}))
        print("collectives done", flush=True)
    _write(extra_p, floors[1:] if floors and floors[0].get("type") == "kernel_min" else floors)

    from . import core
    if "gemm" in a.skip or "hbm" in a.skip:
        print(f"measurement records in {a.out}; no device profile built (a profile needs hbm and gemm records)")
        return 0
    extra = [extra_p] if floors else []
    rccl = rccl_p if rccl_p.read_text(encoding="utf-8").strip() else None
    prof = core.build_device(rec_p, rccl, a.board_hbm_gbps, a.name, base=a.out, extra=extra)
    dev_p = a.out / f"{a.name}.json"
    dev_p.write_text(json.dumps(prof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {dev_p}: read {prof['hbm_read_gbps']} GB/s, peaks "
          + ", ".join(f"{k} {v['tflops']} TF" for k, v in prof["gemm_peak_tflops"].items())
          + f", minimum kernel duration {prof.get('kernel_min_us')} us, {len(prof['collectives'])} collective points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
