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

For serving-level throughput under open-loop arrivals, queueing and variable lengths use a simulator such as Vidur; servedfloor prices one step and, calibrated, a closed-loop fixed-shape workload ([throughput.md](throughput.md)).
