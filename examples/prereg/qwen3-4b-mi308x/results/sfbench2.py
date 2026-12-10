#!/usr/bin/env python3
"""Stdlib client for the servedfloor pre-registrations (qwen3-a30 as run; here for qwen3-4b-mi308x, whose protocol is
examples/prereg/qwen3-4b-mi308x/README.md). Only change from the A30 copy: the profiled window length is SF_PROFILE_S.

decode  PLEN GEN WAVES B... [--shared]   unprofiled step time from the engine iteration counter; distinct prompts unless --shared
prefill WAVES N...                         cold unique prompts, client time to first token
profile PLEN GEN B                         start B distinct requests, start the torch profiler once all decode, stop after 2 s

Every request checks prompt and completion token counts from the usage block; each decode wave records the
preemption counter before and after. The gate verdicts are printed per wave, never silently dropped."""
import http.client, json, random, re, statistics, sys, threading, time

HOST, PORT, MODEL, VOCAB = "127.0.0.1", 8100, "q", 150000
PROFILE_S = float(__import__("os").environ.get("SF_PROFILE_S", "2"))


def metrics():
    c = http.client.HTTPConnection(HOST, PORT, timeout=10)
    c.request("GET", "/metrics")
    t = c.getresponse().read().decode()
    c.close()
    def val(name):
        m = re.search(rf"^{name}\{{[^}}]*\}} ([0-9.e+]+)", t, re.M)
        return float(m.group(1)) if m else None
    return {"steps": val("vllm:iteration_tokens_total_count"), "preempt": val("vllm:num_preemptions_total"),
            "t": time.time()}


def post(path):
    c = http.client.HTTPConnection(HOST, PORT, timeout=600)
    c.request("POST", path, b"", {"Content-Type": "application/json"})
    r = c.getresponse(); r.read(); c.close()
    return r.status


FIRST = {}  # idx -> time of the first streamed token, set while the request runs


def stream(ids, max_tokens, out, idx):
    body = json.dumps({"model": MODEL, "prompt": ids, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True,
                       "stream": True, "stream_options": {"include_usage": True}}).encode()
    c = http.client.HTTPConnection(HOST, PORT, timeout=1200)
    t0 = time.time()
    c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    first = last = None
    usage = None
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
    c.close()
    out[idx] = {"t0": t0, "first": first, "last": last, "usage": usage}


def prompt(seed, n):
    r = random.Random(seed)
    return [r.randrange(1000, VOCAB) for _ in range(n)]


def usage_ok(res, plen, gen):
    return all(x["usage"] and x["usage"]["prompt_tokens"] == plen and x["usage"]["completion_tokens"] == gen for x in res)


def decode_wave(B, plen, gen, seed, shared):
    ps = [prompt(seed if shared else seed * 100 + i, plen) for i in range(B)]
    res, samples, stop = [None] * B, [], threading.Event()
    def scrape():
        while not stop.is_set():
            samples.append(metrics()); time.sleep(0.2)
    sc = threading.Thread(target=scrape); sc.start()
    ths = [threading.Thread(target=stream, args=(ps[i], gen, res, i)) for i in range(B)]
    [t.start() for t in ths]; [t.join() for t in ths]
    stop.set(); sc.join()
    w0, w1 = max(r["first"] for r in res) + 1.0, min(r["last"] for r in res) - 1.0
    gate = {"usage": usage_ok(res, plen, gen), "window_s": round(w1 - w0, 2),
            "preempt_delta": samples[-1]["preempt"] - samples[0]["preempt"] if samples[0]["preempt"] is not None else None}
    # step from each request's own first-to-last token interval: the scored step when the window is under 2 s only
    # because steps were fast (protocol: a fast miss is scored as a miss)
    per_req = statistics.median((x["last"] - x["first"]) / (x["usage"]["completion_tokens"] - 1) * 1000
                                for x in res if x["usage"])
    gate["per_request_step_ms"] = per_req
    if w1 - w0 < 2:
        ok = gate["usage"] and gate["preempt_delta"] == 0
        return {"step_ms": per_req, "step_basis": "per-request first-to-last token (window < 2 s)",
                "ctx_mid": plen + gen // 2, "gate": gate | {"ok": ok, "short_window": True}}
    pts = [s for s in samples if w0 <= s["t"] <= w1]
    a, b = pts[0], pts[-1]
    first_all = max(r["first"] for r in res)
    base = [s["steps"] for s in samples if s["t"] <= first_all][-1]
    mid = [s["steps"] for s in samples if s["t"] <= (w0 + w1) / 2][-1]
    ok = gate["usage"] and gate["preempt_delta"] == 0
    return {"step_ms": (b["t"] - a["t"]) / (b["steps"] - a["steps"]) * 1000, "steps": b["steps"] - a["steps"],
            "ctx_mid": plen + (mid - base), "gate": gate | {"ok": ok}}


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    shared = "--shared" in args
    args = [a for a in args if a != "--shared"]
    out = {}
    if mode == "decode":
        plen, gen, waves = int(args[0]), int(args[1]), int(args[2])
        r = [None]; stream(prompt(1, 64), 4, r, 0)  # warm
        for B in map(int, args[3:]):
            rows = []
            for w in range(waves):
                x = decode_wave(B, plen, gen, 1000 * B + 10 * w + plen, shared)
                rows.append(x)
                print(json.dumps({"B": B, "plen": plen, "wave": w} | x), flush=True)
            ok = [x for x in rows if x["gate"]["ok"]]
            out[f"B{B}-p{plen}"] = {"step_ms": [x["step_ms"] for x in ok], "ctx_mid": [x["ctx_mid"] for x in ok],
                                   "waves_failed_gate": len(rows) - len(ok)}
    elif mode == "prefill":
        waves = int(args[0])
        r = [None]; stream(prompt(1, 512), 1, r, 0)
        for n in map(int, args[1:]):
            ts, bad = [], 0
            for w in range(waves):
                stream(prompt(7_000_000 + 1000 * n + w, n), 1, r, 0)
                good = usage_ok(r, n, 1)
                bad += not good
                if good:
                    ts.append((r[0]["first"] - r[0]["t0"]) * 1000)
                print(json.dumps({"prompt_tokens": n, "wave": w, "ttft_ms": (r[0]["first"] - r[0]["t0"]) * 1000,
                                  "usage_ok": good}), flush=True)
            out[f"prefill-{n}"] = {"ttft_ms": ts, "waves_failed_gate": bad}
    elif mode == "profile":
        plen, gen, B = int(args[0]), int(args[1]), int(args[2])
        ps = [prompt(9_000_000 + 100 * plen + i, plen) for i in range(B)]
        res = [None] * B
        FIRST.clear()
        ths = [threading.Thread(target=stream, args=(ps[i], gen, res, i)) for i in range(B)]
        [t.start() for t in ths]
        while len(FIRST) < B:  # every request decoding
            time.sleep(0.05)
        time.sleep(1.0)
        print("start_profile", post("/start_profile"), flush=True)
        time.sleep(PROFILE_S)
        print("stop_profile", post("/stop_profile"), flush=True)
        [t.join() for t in ths]
        print(json.dumps({"B": B, "plen": plen, "usage_ok": usage_ok(res, plen, gen),
                          "profile_started_s_after_last_first_token": 1.0, "profile_s": PROFILE_S}), flush=True)
        return
    summ = {k: (v | {"median": statistics.median(v.get("step_ms") or v.get("ttft_ms")) if (v.get("step_ms") or v.get("ttft_ms")) else None})
            for k, v in out.items()}
    print("SUMMARY", json.dumps(summ))



main()
