"""Closed-loop output tok/s at the hardware's limits, beside a measured rate (`servedfloor ceiling`, docs/throughput.md).

One group of C requests, each prefilling `new` tokens and decoding `output` tokens in (output - 1) / yield verify steps:

    serial  = C * sum over chunks of max(bytes / read, FLOPs / peak) + steps * max(bytes / read, FLOPs / peak)
    bound   = max(C * prefill FLOP time + steps * decode FLOP time, steps * decode read time)

`serial` runs every prefill chunk alone and then decodes the full batch: the reference to quote for an engine that does
not mix the two. A step that mixes them reads the weights once and overlaps compute-bound prefill with memory-bound
decode, so it can beat `serial`; `bound` counts only work no schedule avoids (the FLOPs add up, and a mixed step reads
at least what the decode step reads). It bounds schedules, not implementations: the work is the spec's, in the chosen
scenario and options, so an engine that does less of it (prefill replay, index queries split across ranks) has a higher
bound. Neither includes collectives, host time or activation traffic.
"""
from __future__ import annotations

import json

from .core import (
    Model,
    ServedfloorError,
    _board_reference,
    _check_yield,
    _need_pos_finite,
    _need_positive,
    _scenario_tag,
    _write_text,
    decode_step,
    load_device,
    prefill_run,
)
from .throughput import Workload


def tier_devices(device: dict) -> tuple[list[tuple[str, dict]], list[str]]:
    """The profile at each set of limits, hardest first: the board's peaks, the profile's own rates, the stream
    micro-benchmark where it differs. Second value: where the board's compute peaks come from, or why its tier is missing."""
    def at(gbps: float, peaks: dict | None = None) -> dict:
        d = {k: v for k, v in device.items() if k not in ("hbm_read_mfma_gbps", "hbm_read_stream_gbps",
                                                          "hbm_read_microbench_gbps")}
        d["hbm_read_gbps"] = float(gbps)
        if peaks:
            d["gemm_peak_tflops"] = {fmt: {"tflops": rate} for fmt, rate in peaks.items()}
        return d

    tiers, notes = [], []
    peaks, source = _board_reference(device)
    short = [f for f in device["gemm_peak_tflops"] if f not in peaks]
    if device.get("board_hbm_gbps") and not short:
        tiers.append(("board", at(device["board_hbm_gbps"], peaks)))
        notes.append(f"board row: {device['board_hbm_gbps']:.0f} GB/s nominal; compute peaks from {source}: "
                     + ", ".join(f"{f} {r:.1f}" for f, r in sorted(peaks.items())) + " TFLOP/s")
    else:
        missing = [n for n, bad in (("board_hbm_gbps", not device.get("board_hbm_gbps")),
                                    (f"board_peak_tflops for {', '.join(short)}", short)) if bad]
        notes.append(f"device {device['name']} has no {' or '.join(missing)}: no board row, and measured rates are not limits")
    tiers.append(("profile", at(device["hbm_read_gbps"])))
    micro = device.get("hbm_read_microbench_gbps") or device.get("hbm_read_stream_gbps")
    if micro and abs(micro - device["hbm_read_gbps"]) > 1e-6 * device["hbm_read_gbps"]:
        tiers.append(("stream", at(micro)))
    return tiers, notes


def ceiling(model: Model, device: dict, *, tp: int, ep: int, concurrency: int, input_len: int, output: int,
            cached: int = 0, rows: int | float = 1, yield_: float | None = None, chunk: int = 8192,
            touch: float | None = None, replay: bool = False, indexer_tables: bool = False, q_split: bool | None = None,
            measured_tok_s: float | None = None) -> dict:
    _need_positive(tp=tp, ep=ep, concurrency=concurrency, input=input_len, output=output, chunk=chunk)
    if output < 2:
        raise ServedfloorError(f"--output must be >= 2 (got {output}): the first token comes from the prefill")
    if not 0 <= cached < input_len:
        raise ServedfloorError(f"--cached must be >= 0 and below --input (got {cached} of {input_len})")
    if yield_ is None and rows != 1:
        raise ServedfloorError("--yield is required with --rows > 1 (1 + accepted / drafts, from the engine's counters)")
    yld = 1.0 if yield_ is None else float(yield_)
    _check_yield(yld, rows)
    _need_pos_finite(measured_tok_s=measured_tok_s)
    steps = (output - 1) / yld
    out_tokens = concurrency * output
    tiers, notes = tier_devices(device)
    res = []
    for name, dev in tiers:
        pf = prefill_run(model, dev, tp=tp, ep=ep, new=input_len - cached, cached=cached, chunk=chunk, q_split=q_split,
                         replay=replay, indexer_tables=indexer_tables)
        pf_mem, pf_cmp = (sum(s[k] for s in pf["steps"]) for k in ("t_mem_ms", "t_compute_ms"))
        # The context is held at the prompt: decoding only lengthens it, so the bound stays a bound.
        d = decode_step(model, dev, tp=tp, ep=ep, batch=concurrency, ctx=input_len, rows=rows, yield_=yld, touch=touch)
        serial = concurrency * pf["roofline_ms"] + steps * d["roofline_ms"]
        bound = max(concurrency * pf_cmp + steps * d["t_compute_ms"], steps * d["t_mem_ms"])
        serial_ar = concurrency * pf["roofline_plus_comm_ms"] + steps * d["roofline_plus_comm_ms"]
        row = {"tier": name, "read_gbps": dev["hbm_read_gbps"],
               "peak_tflops": {f: v["tflops"] for f, v in dev["gemm_peak_tflops"].items()},
               "prefill_ms_per_request": pf["roofline_ms"], "prefill_mem_ms": pf_mem, "prefill_compute_ms": pf_cmp,
               "decode_ms_per_step": d["roofline_ms"], "decode_mem_ms": d["t_mem_ms"], "decode_compute_ms": d["t_compute_ms"],
               "decode_gb_per_rank": d["total_gb_per_rank"],
               "prefill_share": concurrency * pf["roofline_ms"] / serial,
               "serial_tok_s": out_tokens / serial * 1e3, "serial_plus_comm_tok_s": out_tokens / serial_ar * 1e3,
               "bound_tok_s": out_tokens / bound * 1e3}
        if measured_tok_s:
            row["measured_pct_of_serial"] = 100 * measured_tok_s / row["serial_tok_s"]
            row["measured_pct_of_bound"] = 100 * measured_tok_s / row["bound_tok_s"]
        res.append(row)
    est = None
    if float(rows).is_integer():
        w = Workload(model, device, tp=tp, ep=ep, rows=int(rows), input_len=input_len, cached=cached, output=output,
                     chunk=chunk, replay=replay, indexer_tables=indexer_tables, q_split=q_split)
        est = w.tok_s(concurrency, yld, 1.0, 1.0)
    else:
        notes.append("no kernel-estimate row: the tables want whole --rows")
    if model.expert_cfg("target") and touch is None:
        notes.append("experts read per step assume uniform routing; real routing repeats experts and reads fewer bytes, "
                     "so pass --expert-touch (measured) before calling a memory-bound row a limit")
    if model.spec.get("prefill_replay") and not replay:
        notes.append("this spec declares [prefill_replay]; without --replay the prefill work, and both rates, assume an "
                     "engine that does not trim")
    if tp > 1 and q_split is None and any(g.get("q_heads_split") is False and not g.get("prefill_q_split")
                                          for g in model.spec.get("kv_groups", [])):
        notes.append("the index queries are priced as repeated on every rank, as this scenario declares; an engine that splits "
                     "them (--prefill-q-split) does less work and has a higher bound")
    if measured_tok_s and res[0]["tier"] == "board" and measured_tok_s > res[0]["bound_tok_s"]:
        notes.append("measured is above the board bound: the yield, routing, layout or spec does not match this run")
    return {"concurrency": concurrency, "input": input_len, "cached": cached, "output": output, "rows": rows,
            "yield": yld, "verify_steps": steps, "chunk": chunk, "measured_tok_s": measured_tok_s,
            "tiers": res, "kernel_estimate_tok_s": est,
            "measured_pct_of_kernel_estimate": 100 * measured_tok_s / est if measured_tok_s and est else None,
            "notes": notes}


def print_ceiling(r: dict) -> None:
    m = r["measured_tok_s"]
    print(f"\nC{r['concurrency']}: {r['input']} in ({r['cached']} cached), {r['output']} out, "
          f"{r['verify_steps']:.1f} verify steps per request at yield {r['yield']:.4g}" + (f", measured {m:.1f} tok/s" if m else ""))
    print(f"  {'limits':<16} {'read GB/s':>9} | {'prefill ms/req':>14} {'bind':>7} | {'decode ms/step':>14} {'bind':>7} | "
          f"{'serial tok/s':>12} {'bound tok/s':>11}" + (f" | {'% serial':>8} {'% bound':>7}" if m else ""))
    for t in r["tiers"]:
        bind = ["compute" if t[f"{p}_compute_ms"] > t[f"{p}_mem_ms"] else "memory" for p in ("prefill", "decode")]
        print(f"  {t['tier']:<16} {t['read_gbps']:>9.0f} | {t['prefill_ms_per_request']:>14.2f} {bind[0]:>7} | "
              f"{t['decode_ms_per_step']:>14.2f} {bind[1]:>7} | {t['serial_tok_s']:>12.1f} {t['bound_tok_s']:>11.1f}"
              + (f" | {t['measured_pct_of_serial']:>7.1f}% {t['measured_pct_of_bound']:>6.1f}%" if m else ""))
    if r["kernel_estimate_tok_s"]:
        print(f"  {'kernel estimate':<16} {'':>9} | {'':>14} {'':>7} | {'':>14} {'':>7} | {r['kernel_estimate_tok_s']:>12.1f} {'':>11}"
              + (f" | {r['measured_pct_of_kernel_estimate']:>7.1f}%" if m else ""))


def run_cli(a) -> int:
    model, dev = Model(a.model, a.scenario), load_device(a.device)
    meas = a.measured_tok_s or [None] * len(a.concurrency)
    if len(meas) != len(a.concurrency):
        raise ServedfloorError(f"--measured-tok-s wants one value per --concurrency ({len(a.concurrency)}, got {len(meas)})")
    runs = [ceiling(model, dev, tp=a.tp, ep=a.ep, concurrency=c, input_len=a.input, cached=a.cached, output=a.output,
                    rows=a.rows, yield_=a.yield_, chunk=a.chunk, touch=a.expert_touch, replay=a.replay,
                    indexer_tables=a.indexer_tables, q_split=a.prefill_q_split, measured_tok_s=m)
            for c, m in zip(a.concurrency, meas)]
    print(f"{model.spec['name']}{_scenario_tag(model)} on {dev['name']} TP{a.tp}/EP{a.ep}, rows {a.rows:g}, chunk {a.chunk}")
    for r in runs:
        print_ceiling(r)
    print("\nserial = every prefill chunk alone, then full-batch decode; bound = work no schedule of this spec and "
          "these options avoids (mixed steps share reads and overlap the phases). Collectives, host time and activations are in neither.")
    for n in dict.fromkeys(n for r in runs for n in r["notes"]):
        print(f"note: {n}")
    if a.json:
        _write_text(a.json, json.dumps({"model": str(a.model), "scenario": model.scenario, "device": dev["name"],
                                        "tp": a.tp, "ep": a.ep, "results": runs}, indent=2) + "\n", "JSON output")
    return 0
