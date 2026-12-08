# Related work

- [NVIDIA AIConfigurator](https://github.com/ai-dynamo/aiconfigurator): interpolates per-operator times measured on supported NVIDIA GPUs, for configuration search; the closest prior art.
- [Alibaba InferSim](https://github.com/alibaba/InferSim): pure-Python simulator that multiplies FLOPs by measured kernel MFU.
- [GenZ](https://github.com/astra-sim/GenZ-LLM-Analyzer): per-operator roofline with efficiency factors, including MoE, speculative decoding and chunked prefill.
- [LIMINAL](https://arxiv.org/abs/2507.14397): analytic decode limits that include synchronisation cost.
- [Vidur](https://github.com/microsoft/vidur): inference-system simulator driven by profiled operator times, for scheduling and configuration studies.
- [LLM-Viewer](https://github.com/hahnyuan/LLM-Viewer) and [llm-analysis](https://github.com/cli99/llm-analysis): datasheet roofline calculators.
- [Proofline](https://github.com/kongtou20070406/proofline): roofline and scheduling lower bounds with Z3 / Lean 4 certificates; its stage-fused bound has the same shape as the kernel-level estimate here. servedfloor was started after reading it; no code is shared.

What servedfloor adds: exact checkpoint bytes from the safetensors headers re-priced in the formats the engine serves, a class-by-class `check` and trace `diagnose` against a real serving trace, and measured AMD Instinct data: one bundled MI308X profile and a collector that runs on ROCm (and CUDA). Most of the tools above take any hardware's parameters, but none ships measured AMD Instinct ceilings. It does no scheduling or configuration search.

For serving-level throughput under open-loop arrivals, queueing and variable lengths use a simulator such as Vidur; servedfloor prices one step and, calibrated, a closed-loop fixed-shape workload ([throughput.md](throughput.md)).
