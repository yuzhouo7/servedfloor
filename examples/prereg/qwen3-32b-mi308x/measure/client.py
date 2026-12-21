#!/usr/bin/env python3
"""Stdlib client for the qwen3-32b-mi308x pre-registration (frozen with the protocol; derived from the client of
the first MI308X test, examples/prereg/qwen3-4b-mi308x/results/sfbench2.py).

decode  PLEN GEN WAVES B...    unprofiled step time from the engine's iteration counter; distinct prompts every request
prefill WAVES N...             cold distinct prompts, client time to first token
profile PLEN GEN B             start B distinct requests, start the torch profiler once all decode, stop after SF_PROFILE_S
profile-prefill N              one cold N-token prompt (1 output token) inside its own profiler window

Prompts are token ids from a generator seeded by the cell, wave and request, so no two requests share a prefix.
Every request checks its prompt and completion token counts in the usage block, and every decode wave and prompt
records the preemption counter before and after. A failed request, wave or prompt is printed as a row that fails
its gate, with the error; it is never dropped and never stops the cells after it."""
import http.client
import json
import os
import random
import re
import statistics
import sys
import threading
import time

HOST, PORT, MODEL, VOCAB = "127.0.0.1", int(os.environ.get("SF_PORT", "8100")), "q", 150000
PROFILE_S = float(os.environ.get("SF_PROFILE_S", "3"))
REQUEST_S = 1800  # one request's socket timeout
START_S = 900  # profile: longest wait for every request to be decoding


def metrics():
    c = http.client.HTTPConnection(HOST, PORT, timeout=10)
    try:
        c.request("GET", "/metrics")
        t = c.getresponse().read().decode()
    finally:
        c.close()

    def val(name):
        m = re.search(rf"^{name}\{{[^}}]*\}} ([0-9.e+]+)", t, re.M)
        return float(m.group(1)) if m else None
    return {"steps": val("vllm:iteration_tokens_total_count"), "preempt": val("vllm:num_preemptions_total"),
            "t": time.time()}


def post(path):
    c = http.client.HTTPConnection(HOST, PORT, timeout=600)
    try:
        c.request("POST", path, b"", {"Content-Type": "application/json"})
        r = c.getresponse()
        r.read()
        return r.status
    finally:
        c.close()


FIRST = {}  # idx -> time of the first streamed token, set while the request runs


def stream(ids, max_tokens, out, idx):
    t0 = time.time()
    first = last = usage = None
    try:
        body = json.dumps({"model": MODEL, "prompt": ids, "max_tokens": max_tokens, "temperature": 0,
                           "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}).encode()
        c = http.client.HTTPConnection(HOST, PORT, timeout=REQUEST_S)
        try:
            c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {r.read()[:200]!r}")
            for line in r:
                if not line.startswith(b"data: ") or b"[DONE]" in line:
                    continue
                d = json.loads(line[6:])
                if d.get("usage"):
                    usage = d["usage"]
                if d.get("choices") and d["choices"][0].get("text") is not None:
                    now = time.time()
                    if first is None:
                        first = now
                        FIRST[idx] = now
                    last = now
        finally:
            c.close()
        out[idx] = {"t0": t0, "first": first, "last": last, "usage": usage}
    except Exception as e:
        out[idx] = {"t0": t0, "first": first, "last": last, "usage": None, "error": f"{type(e).__name__}: {e}"[:300]}


def prompt(key: str, n: int) -> list[int]:
    r = random.Random(key)
    return [r.randrange(1000, VOCAB) for _ in range(n)]


def usage_ok(res, plen, gen):
    return all(x and x["usage"] and x["usage"]["prompt_tokens"] == plen and x["usage"]["completion_tokens"] == gen
               and x["first"] is not None for x in res)


def errors(res):
    return [x["error"] for x in res if x and x.get("error")]


def decode_wave(B, plen, gen, w):
    ps = [prompt(f"decode-{plen}-{B}-{w}-{i}", plen) for i in range(B)]
    res, samples, stop = [None] * B, [], threading.Event()

    def scrape():
        while not stop.is_set():
            try:
                samples.append(metrics())
            except Exception:
                pass  # a missed sample only thins the series; the gate checks that the window is covered
            time.sleep(0.2)
    sc = threading.Thread(target=scrape, daemon=True)
    sc.start()
    ths = [threading.Thread(target=stream, args=(ps[i], gen, res, i), daemon=True) for i in range(B)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    stop.set()
    sc.join()
    gate = {"usage": usage_ok(res, plen, gen)}
    if not gate["usage"]:
        return {"step_ms": None, "gate": gate | {"ok": False, "errors": errors(res)}}
    first_all, last_min = max(r["first"] for r in res), min(r["last"] for r in res)
    w0, w1 = first_all + 1.0, last_min - 1.0
    pre = [s["preempt"] for s in samples]
    gate |= {"window_s": round(w1 - w0, 2), "overlap_s": round(last_min - first_all, 2),
             "preempt_delta": pre[-1] - pre[0] if pre and None not in (pre[0], pre[-1]) else None}
    # each request's own first-to-last token interval: the scored step when the window is under 2 s only because the
    # steps were fast (protocol: a fast miss is scored as a miss)
    gate["per_request_step_ms"] = statistics.median((x["last"] - x["first"]) / (gen - 1) * 1000 for x in res)
    ok = gate["preempt_delta"] == 0
    if w1 - w0 < 2:
        # the B requests must have decoded together for most of their tokens, or this is not a batch-B step
        together = gate["overlap_s"] >= 0.5 * statistics.median(x["last"] - x["first"] for x in res)
        return {"step_ms": gate["per_request_step_ms"], "step_basis": "per-request first-to-last token (window < 2 s)",
                "ctx_mid": plen + gen // 2, "gate": gate | {"ok": ok and together, "short_window": True}}
    pts = [s for s in samples if w0 <= s["t"] <= w1 and s["steps"] is not None]
    before = [s["steps"] for s in samples if s["t"] <= first_all and s["steps"] is not None]
    mid = [s["steps"] for s in samples if s["t"] <= (w0 + w1) / 2 and s["steps"] is not None]
    # the series must cover the window: samples near both ends and no gap over 1 s
    covered = (len(pts) >= 2 and before and pts[0]["t"] - w0 <= 1 and w1 - pts[-1]["t"] <= 1
               and max(b["t"] - a["t"] for a, b in zip(pts, pts[1:])) <= 1 and pts[-1]["steps"] > pts[0]["steps"])
    if not covered:
        return {"step_ms": None, "gate": gate | {"ok": False, "why": "iteration counter does not cover the window"}}
    a, b = pts[0], pts[-1]
    return {"step_ms": (b["t"] - a["t"]) / (b["steps"] - a["steps"]) * 1000, "steps": b["steps"] - a["steps"],
            "ctx_mid": plen + (mid[-1] - before[-1]), "gate": gate | {"ok": ok}}


def prefill_one(n, w):
    r = [None]
    try:
        m0 = metrics()
    except Exception as e:
        return {"prompt_tokens": n, "wave": w, "ttft_ms": None, "ok": False, "error": f"metrics: {e}"[:300]}
    stream(prompt(f"prefill-{n}-{w}", n), 1, r, 0)
    try:
        m1 = metrics()
        d = None if None in (m0["preempt"], m1["preempt"]) else m1["preempt"] - m0["preempt"]
    except Exception:
        d = None
    good = usage_ok(r, n, 1)
    return {"prompt_tokens": n, "wave": w, "ttft_ms": (r[0]["first"] - r[0]["t0"]) * 1000 if good else None,
            "usage_ok": good, "preempt_delta": d, "ok": good and d == 0} | ({"errors": errors(r)} if errors(r) else {})


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    r = [None]
    if mode == "decode":
        plen, gen, waves = int(args[0]), int(args[1]), int(args[2])
        stream(prompt("warm-decode", 64), 4, r, 0)
        for B in map(int, args[3:]):
            for w in range(waves):
                head = {"B": B, "plen": plen, "wave": w}
                try:
                    row = head | decode_wave(B, plen, gen, w)
                except Exception as e:
                    row = head | {"step_ms": None, "gate": {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}}
                print(json.dumps(row), flush=True)
    elif mode == "prefill":
        waves = int(args[0])
        stream(prompt("warm-prefill", 512), 1, r, 0)
        for n in map(int, args[1:]):
            for w in range(waves):
                print(json.dumps(prefill_one(n, w)), flush=True)
    elif mode == "profile":
        plen, gen, B = int(args[0]), int(args[1]), int(args[2])
        ps = [prompt(f"profile-{plen}-{B}-{i}", plen) for i in range(B)]
        res = [None] * B
        FIRST.clear()
        ths = [threading.Thread(target=stream, args=(ps[i], gen, res, i), daemon=True) for i in range(B)]
        [t.start() for t in ths]
        t0 = time.time()
        while len(FIRST) < B and time.time() - t0 < START_S and not errors(res):  # every request decoding
            time.sleep(0.05)
        if len(FIRST) < B:
            print(json.dumps({"B": B, "plen": plen, "profiled": False, "decoding": len(FIRST), "errors": errors(res)}),
                  flush=True)
            return
        time.sleep(1.0)
        print("start_profile", post("/start_profile"), flush=True)
        time.sleep(PROFILE_S)
        print("stop_profile", post("/stop_profile"), flush=True)
        [t.join() for t in ths]
        print(json.dumps({"B": B, "plen": plen, "profiled": True, "usage_ok": usage_ok(res, plen, gen),
                          "profile_started_s_after_last_first_token": 1.0, "profile_s": PROFILE_S}), flush=True)
    elif mode == "profile-prefill":
        n = int(args[0])
        stream(prompt("warm-profile", 512), 1, r, 0)
        print("start_profile", post("/start_profile"), flush=True)
        time.sleep(0.5)
        stream(prompt(f"profile-prefill-{n}", n), 1, r, 0)
        time.sleep(0.5)
        print("stop_profile", post("/stop_profile"), flush=True)
        good = usage_ok(r, n, 1)
        print(json.dumps({"prompt_tokens": n, "ttft_ms": (r[0]["first"] - r[0]["t0"]) * 1000 if good else None,
                          "usage_ok": good}), flush=True)
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
