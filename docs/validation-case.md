# Validation cases and kernel records

## Validation case (`servedfloor check`)

A validation case is one JSON file describing one measured decode step. [`examples/check/ergo-illustrative.json`](../examples/check/ergo-illustrative.json) shows the format with made-up numbers.

| Key | Meaning |
|---|---|
| `model` | Bundled model name or path to a model TOML. |
| `scenario` | Optional scenario of that model (served formats, GEMM families, and for a model whose measured path differs, kernel folding and the target all-reduce count: see [model-spec.md](model-spec.md#tables)). Pick the scenario that matches the engine path the measurement came from. |
| `device` | Optional device profile (bundled name or path) for `servedfloor validate`; a case without it uses the command's `--device` (default `mi308x`). `check` always uses its own `--device`. |
| `label` | Free text printed with the result. |
| `stack` | Optional `engine`, `version` and free-text `build` the measurement ran on, e.g. `{"engine": "vLLM", "version": "0.34", "build": "pre-release"}`. `check` and `validate` print a note when the engine, version or device differs from the model's `[calibrated_on]` ([model-spec.md](model-spec.md)). |
| `measured_basis` | Optional short text naming how the measurement was taken (for example `engine steps/s, unprofiled`); `servedfloor validate` prints it. |
| `layout` | `tp`, `ep`, `batch`, `rows` (token rows verified per request in the target pass, 1 + drafts), `ctx`; optional `yield` (output tokens per request per step) and `kv_per` (`row` / `request`). |
| `session` | Optional session identifier used by `servedfloor validate --loso` to hold out paired arms (and any prefill calibration case taken from that session) together. |
| `routing` | Optional measured routing: `touch` (distinct experts per layer), `touch_pairs` (distinct expert-layer pairs over the target pass), `rank_touch` (busiest rank's distinct experts per layer), and matching draft-section keys `draft_touch`, `draft_touch_pairs`, `draft_rank_touch`. Without it routing is uniform, which overstates expert bytes for real, concentrated routing; when target routing is supplied without draft routing on a model with draft MoE, `check` warns that draft MoE remains uniform. |
| `measured_step_ms` | The measured step (or verify-round) time to compare totals with. Prefer an unprofiled device or client time. |
| `class_map` | Your profiler's class name → servedfloor class (`gemm`, `moe`, `attention`, `comm`, `other`, `draft`). Unmapped names are used as given. |
| `measured_classes` | List of parts (e.g. target graph, outside graphs, draft graphs), each with `ms` and optional `calls` per class for one step. Parts are summed. |

Output per class: model calls, measured calls, estimated ms, measured ms, measured-to-model ratio, and flags (space-separated; the output explains each one it uses):

- `BELOW_ESTIMATE`: measured below 90% of the kernel-level estimate. The byte count, the routing or the ceiling is overstated for that class; do not rely on the estimate for it until resolved.
- `NOT_MODELLED`: measured time in a class the model has no kernels for (for example small kernels when the spec has no `[kernels]` counts).
- `COUNT_DRIFT`: measured calls per step differ from the model's by more than 10%. The declared kernel structure (fusions, kernels per layer, or which class a kernel is counted in) does not match the measurement, so the class's estimate prices a different set of kernels. Typical causes: another engine version or build, a batch size that changes the kernel choice, a kernel the census books in another class. Not raised when the measurement has no call counts.

Matching call counts check the model's kernel structure (fusions, kernels per tensor, per-layer counts) independently of timing. Classes whose counts or per-call times were calibrated from the same measurement are not independent evidence.

Kernel durations from a profiled window are fine for per-class time; the profiled window's wall or step time is not (profilers can slow a graph-mode engine by an order of magnitude). `servedfloor export case` writes a case of this form from a rocprofv3 kernel trace and the unprofiled windows around it ([diagnose.md](diagnose.md#6-rocprofv3-kernel-traces-rocprof-and-export)).

## Prefill cases

`"kind": "prefill"` with `layout` = `tp`, `ep`, `new`, `cached`, `chunk` and `measured_ttft_s`. The output has the per-class kernel-level estimate summed over chunks and the measured-to-model ratio for the total; per-class prefill measurements are not compared yet.

## Throughput cases

`"kind": "throughput"`: one closed-loop client benchmark, scored by `servedfloor validate` ([throughput.md](throughput.md)).

| Key | Meaning |
|---|---|
| `model`, `scenario`, `device`, `label`, `measured_basis`, `measured_note` | As above. |
| `layout` | `tp`, `ep`, `rows`, `chunk` (max-num-batched-tokens). |
| `calibrate_from` | Names (file stems, in the same directory) of the decode and prefill cases that give the ratios. A case may not name itself. |
| `calibrate_cells` | Optional labels of this case's own cells used as benchmark calibration (they fit the prefill ratio, or one ratio, and are not scored). |
| `cells` | One per measured cell: `label`, `concurrency`, `input`, `cached`, `output`, `yield` (1 + accepted / drafts over the same window), `output_tok_s` (total output tokens ÷ wall time); optional `tpot_ms_p50`, `ttft_s_p50`, `e2e_s_p50`, `requests`, `wall_s`, `engine_steps`, `drafts`, `known_outlier` (text). |

## Kernel records (`servedfloor kernel`)

JSON lines, one per kernel: `kernel` (name; not `name`), `us` (duration), `bytes` (bytes moved, e.g. from hardware counters), `flops`, and `dtype` (`bf16`, `fp8`, `a16w4`, `a8w4` or a peak family of the device; not `format`). `servedfloor kernel --help` prints the exact JSONL schema, and common mistyped keys (`name` instead of `kernel`, `format` instead of `dtype`) fail fast with a clear error. See [`examples/kernels.jsonl`](../examples/kernels.jsonl).

A record the device cannot tag (for example `fp8` on a device without an FP8 peak) prints a line with `kernel` and `error`, and the remaining records are still tagged.

Output: achieved GB/s and TFLOP/s, their share of the device's measured read bandwidth and GEMM peak, the kernel's own roofline time (max of bytes ÷ read and FLOPs ÷ peak), the roofline gap (duration ÷ that time), and a tag:

- `memory` / `compute`: the larger share, when the kernel is big enough to load the machine.
- `latency`: neither share reaches 10%, or the kernel's own roofline time is below twice the device's minimum kernel duration. Bandwidth or FLOP work will not move such a kernel; fewer launches, fusion or occupancy will.

Use `servedfloor kernel --device mi308x --in examples/kernels.jsonl` to compare individual kernels with [the same two references as diagnose](diagnose.md#useful-tflops-per-rank). For positive FLOPs, `useful_tflops` is the supplied work divided by time. With explicit `dtype`, `measured_peak_tflops` and `pct_of_measured_peak` use the matching GEMM measurement, and `board_peak_tflops`, `pct_of_board_peak` and `board_peak_source` describe the optional dense theoretical reference. A rate above the measurement sets `above_measured_reference` and can exceed 100% of that reference. A rate above the theoretical limit is withheld with `above_theoretical_peak`: `useful_tflops`, `compute_pct` and the roofline fields are null, the tag is `unknown`, and `tflops` still gives the raw FLOPs ÷ time.

A record with no FLOPs keeps `compute_pct` 0, its bandwidth and latency tests, and its memory or latency tag. Without `dtype`, a positive FLOP count still gives a rate, but the precision-specific comparisons and the compute-dependent roofline are null and the tag is `unknown`. Invalid durations or negative work produce a per-line error.

## Many cases at once (`servedfloor validate`)

`servedfloor validate [--cases DIR] [--device D] [--json PATH]` runs every `*.json` validation case in a directory (default: [`examples/validation/`](../examples/validation/) of a clone) and prints one row per case (device, roofline, kernel est, measured, measured-to-model ratio, roofline gap) plus a per-class table for decode cases with `measured_classes`. Other JSON in the directory (a saved result list, a receipt) is skipped and named at the end; a file that is not valid JSON is an error. See [validation.md](validation.md).
