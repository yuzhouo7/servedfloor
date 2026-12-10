# Pre-registered predictions

Every other bundled case was measured first and compared afterwards. A directory here is the other way round: the predictions, the pass lines and the measurement protocol are committed and pushed to GitHub before the measurement is taken, so the push time on GitHub shows they came first. The measured cases are added later in a separate commit, and the result is published whatever it is: misses stay, and no band changes after the push.

| Directory | What is new for servedfloor | Status |
|---|---|---|
| [`qwen3-a30/`](qwen3-a30/) | a model it has not seen (Qwen3-1.7B, counts carried over from Qwen3-4B); Qwen3-4B at 8K and 15K context | [measured](qwen3-a30/results/): 21 of 22 claim cells pass, 1 misses |
| [`qwen3-4b-mi308x/`](qwen3-4b-mi308x/) | a model spec written for an A30 on an MI308X; counts from vLLM 0.16 CUDA on a vLLM 0.34 ROCm build; no GEMM table at its shapes | [measured](qwen3-4b-mi308x/results/): 16 of 19 claim cells pass by the registered scorer (two B1 passes are scorer artefacts), 3 miss |
