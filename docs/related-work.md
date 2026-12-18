# Related work

- [NVIDIA AISim](https://github.com/ai-dynamo/aisim), the successor to [AIConfigurator](https://github.com/ai-dynamo/aiconfigurator): interpolates per-operator times from a versioned database measured on NVIDIA GPUs (A100 to GB300), to predict serving and search configurations; the closest prior art. Its database covers DeepSeek-V4.1-Flash and GLM-5.3, the two models validated here, on NVIDIA hardware only.
- [InferaSim](https://github.com/AMD-AGI/Infera), part of AMD's Infera: an analytical projector and a discrete-event simulator for serving on ROCm, calibrated by anchors, each one measured serving run per regime (engine, data type, kernel backend, graph mode) on your own ROCm host. Anchors calibrate latency; memory stays analytical. Validated on MI355X.
- [TraceLens](https://github.com/AMD-AGI/TraceLens): analyses PyTorch, JAX and rocprofv3 traces: time by operator category and shape, compute- or memory-bound per op, comparison with a roofline or Origami projection, trace diffs and op replay.
- [Alibaba InferSim](https://github.com/alibaba/InferSim): pure-Python simulator that multiplies FLOPs by measured kernel MFU.
- [GenZ](https://github.com/astra-sim/GenZ-LLM-Analyzer): per-operator roofline with efficiency factors, including MoE, speculative decoding and chunked prefill.
- [LIMINAL](https://arxiv.org/abs/2507.14397): analytic decode limits that include synchronisation cost.
- [Vidur](https://github.com/microsoft/vidur): inference-system simulator driven by profiled operator times, for scheduling and configuration studies.
- [LLM-Viewer](https://github.com/hahnyuan/LLM-Viewer) and [llm-analysis](https://github.com/cli99/llm-analysis): datasheet roofline calculators.
- [Proofline](https://github.com/kongtou20070406/proofline): roofline and scheduling lower bounds with Z3 / Lean 4 certificates; its stage-fused bound has the same shape as the kernel-level estimate here. servedfloor was started after reading it; no code is shared.

What servedfloor adds: exact checkpoint bytes from the safetensors headers re-priced in the formats the engine serves, a class-by-class `check` and trace `diagnose` against a real serving trace, and measured AMD Instinct data: one bundled MI308X profile of per-kernel tables and a collector that runs on ROCm (and CUDA). InferaSim also calibrates on AMD hardware, but from a whole serving run per regime; a per-kernel profile gives a bound and an estimate before any serving run, and lets a miss be traced to a kernel class. TraceLens reads the same traces as `diagnose`; `diagnose` compares them, class by class, with this tool's estimate for the checkpoint as served. servedfloor does no scheduling or configuration search.

## Side-by-side overview

*Note: this table compares scope and measurement inputs as described in each project's public documentation (linked above). A head-to-head accuracy benchmark on shared workloads and GPUs has **not** been run yet and remains open work.*

| Tool | Hardware focus | Model / byte source | Calibration inputs needed | Queueing / scheduling |
|---|---|---|---|---|
| **servedfloor** | ROCm (MI308X bundled) + CUDA (A30 bundled) | Safetensors headers, served-format re-pricing | Per-kernel micro-benchmarks + 1–4 serving steps (`k_dec`, `k_pf`) for throughput | No (single step & closed-loop fixed shape) |
| **NVIDIA AISim** (AIConfigurator) | NVIDIA (A100–GB300) | Model configs | Versioned per-operator DB (pre-collected) | Config search / serving projection |
| **InferaSim** (AMD-AGI) | AMD ROCm (e.g. MI355X) | Model configs | Whole serving run ("anchor") per regime | Yes (discrete-event simulator) |
| **GenZ** | Vendor-neutral (analytical) | Model configs | Per-op efficiency factors | No (step / prefill roofline + decode) |
| **Vidur** | NVIDIA (profiled) | Model configs | Profiled operator & scheduling traces | Yes (open-loop arrivals, queueing, chunking) |

servedfloor's own public accuracy evidence: 15 public pre-reg step cells (median 14.6%, max 35.1%); 20 private-reg node-transfer cells (median +5.2%, max +17.4%) ([validation](validation.md)). It also diagnoses a trace against its own estimate class by class (`check`, `diagnose`, `diff`).

For serving-level throughput under open-loop arrivals, queueing and variable lengths use a simulator such as Vidur; servedfloor prices one step and, calibrated, a closed-loop fixed-shape workload ([throughput.md](throughput.md)).
