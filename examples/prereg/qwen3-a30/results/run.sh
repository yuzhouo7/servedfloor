#!/usr/bin/env bash
# servedfloor qwen3-a30 pre-registration: measurement script as run. Run ONLY after the predictions are on GitHub.
# Usage on the VM: bash run.sh OUTDIR
set -euo pipefail
OUT=${1:?outdir}; mkdir -p "$OUT"
IMG=${IMG:?a vLLM 0.16.0 image whose entrypoint is the OpenAI api_server}
BASE=~/servedfloor-test
state() {
  { date -u +%FT%TZ; nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
    for c in ${CORESIDENT:?names of the co-resident containers}; do
      docker inspect -f '{{.Name}} {{.State.Status}} {{.State.StartedAt}} restarts={{.RestartCount}}' "$c"; done; } > "$OUT/state-$1.txt"
}
serve() {  # name model [profile]
  local name=$1 model=$2 prof=${3:-}
  local extra=() mounts=(-v "$BASE/models/$model:/models/$model:ro" -v "$BASE/sc:/sc:ro")
  if [ -n "$prof" ]; then mkdir -p "$OUT/prof-$name"; mounts+=(-v "$OUT/prof-$name:/prof")
    extra=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/prof","torch_profiler_use_gzip":true}'); fi
  docker run -d --rm --name "$name" --gpus device=0 --ipc=host -p 127.0.0.1:8100:8000 -e PYTHONPATH=/sc "${mounts[@]}" \
    "$IMG" --model "/models/$model" --host 0.0.0.0 --port 8000 --dtype bfloat16 --served-model-name q \
    --gpu-memory-utilization 0.5 --max-model-len 16384 --max-num-batched-tokens 8192 \
    --enable-prefix-caching --disable-cascade-attn "${extra[@]}" >/dev/null
  for _ in $(seq 1 180); do curl -sf 127.0.0.1:8100/health >/dev/null && break; sleep 2; done
  curl -sf 127.0.0.1:8100/health >/dev/null || { docker logs "$name" > "$OUT/$name.log" 2>&1; docker stop "$name"; exit 1; }
}
stop() { docker logs "$1" > "$OUT/$1.log" 2>&1; docker stop "$1" >/dev/null; }
B=$BASE/sfbench2.py
state before
# set A: Qwen3-1.7B, unprofiled
serve sf-prereg-q17 Qwen3-1.7B
python3 $B decode 2000 900 5 1 4 8 16 | tee "$OUT/A-decode.log"
python3 $B prefill 7 2048 8192        | tee "$OUT/A-prefill.log"
stop sf-prereg-q17
# set B: Qwen3-4B long context, unprofiled
serve sf-prereg-q4 Qwen3-4B
python3 $B decode 8000 900 5 1 2      | tee "$OUT/B-decode-8000.log"
python3 $B decode 15000 900 5 1       | tee "$OUT/B-decode-15000.log"
stop sf-prereg-q4
# profiled windows (separate runs; durations and counts only)
serve sf-prereg-q17-prof Qwen3-1.7B prof
python3 $B profile 2000 900 1  | tee "$OUT/A-prof-b1.log"; sleep 5
python3 $B profile 2000 900 16 | tee "$OUT/A-prof-b16.log"; sleep 5
stop sf-prereg-q17-prof
serve sf-prereg-q4-prof Qwen3-4B prof
python3 $B profile 15000 900 1 | tee "$OUT/B-prof-b1-15000.log"; sleep 5
stop sf-prereg-q4-prof
state after
echo DONE
