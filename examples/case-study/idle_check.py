"""Do the profiler's in-graph pauses slow the kernels in a case-study trace slice?

For each target-graph replay on each rank, find kernels that start more than 1 ms after the previous kernel ended
(a pause) and compare them, and the next few kernels, with the median of the same kernel when it starts back to
back (< 20 us). Prints the share of launches that follow a pause, the slowdown by position after a pause, and the
extra time this adds as a share of each class. Collectives are skipped: they absorb cross-rank waiting.

    python3 examples/case-study/idle_check.py case-study-traces/glm53-mi308x-stock-b1 [more slice folders]
"""

import collections
import gzip
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run from a clone without installing
from servedfloor.diagnose import classify_kernel  # noqa: E402

PAUSE_US, BACK_TO_BACK_US, AFTER, TARGET_MIN_KERNELS = 1000.0, 20.0, 4, 500
CLASSES = ("moe", "gemm", "attention", "other")


def graph_replays(path):
    """Kernel lists of one rank's target-graph replays (kernels grouped by the launch's correlation id)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    events = data["traceEvents"] if isinstance(data, dict) else data
    by_launch = collections.defaultdict(list)
    for e in events:
        if e.get("cat") == "kernel":
            by_launch[e["args"]["correlation"]].append(e)
    for kernels in by_launch.values():
        if len(kernels) >= TARGET_MIN_KERNELS:  # draft graphs are much smaller
            yield sorted(kernels, key=lambda e: e["ts"])


def check(folder):
    back_to_back = collections.defaultdict(list)
    after_pause = []  # (name, class, duration, position after the pause)
    class_us = collections.Counter()
    launches = pauses = 0
    for rank_file in sorted(Path(folder).glob("rank*.pt.trace.json.gz")):
        for kernels in graph_replays(rank_file):
            since = AFTER
            for prev, k in zip(kernels, kernels[1:]):
                gap = k["ts"] - (prev["ts"] + prev["dur"])
                cls = classify_kernel(k["name"])
                launches += 1
                if gap > PAUSE_US:
                    pauses += 1
                    since = 0
                if cls == "comm":
                    since += 1
                    continue
                class_us[cls] += k["dur"]
                if since < AFTER:
                    after_pause.append((k["name"], cls, k["dur"], since))
                elif gap < BACK_TO_BACK_US:
                    back_to_back[k["name"]].append(k["dur"])
                since += 1
    median = {n: statistics.median(v) for n, v in back_to_back.items() if len(v) >= 5}
    ratios, extra = collections.defaultdict(list), collections.Counter()
    for name, cls, dur, pos in after_pause:
        if name in median:
            ratios[pos].append(dur / median[name])
            extra[cls] += dur - median[name]
    print(f"{Path(folder).name}: {pauses / launches:.1%} of {launches} graph kernels start after a pause > 1 ms")
    print("  kernel after a pause / same kernel back to back (median), by position: "
          + "  ".join(f"#{p} {statistics.median(v):.2f}" for p, v in sorted(ratios.items())))
    print("  extra time from those kernels, share of class: "
          + "  ".join(f"{c} {extra[c] / class_us[c]:+.1%}" for c in CLASSES if class_us[c]))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        check(arg)
