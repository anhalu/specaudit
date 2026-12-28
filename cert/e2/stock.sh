#!/bin/bash
# Stand-in for the launcher of the sealed set: the same way of calling (BLIND_GROUP, BLIND_LABELS, BLIND_CMD, HC_FLAGS), but always the release of the image as it is. Every label is the stock server. For the smoke only.
export OPENBLAS_NUM_THREADS=1; R=MODELS; U=http://127.0.0.1:8000; g=$BLIND_GROUP; bad=0; i=0; of=$(wc -w <<< "$BLIND_LABELS")
SERVED='{"temperature":0.9,"top_p":0.85,"top_k":40,"min_p":0.04,"presence_penalty":0.6,"frequency_penalty":0.4,"repetition_penalty":1.15}'
if [ $g = drafter ]; then M=$R/Qwen3-1.7B; X=(--speculative-config "{\"method\":\"draft_model\",\"model\":\"$R/Qwen3-0.6B\",\"num_speculative_tokens\":3,\"draft_sample_method\":\"probabilistic\"}" --compilation-config '{"cudagraph_mode":"PIECEWISE"}'); else M=$R/Qwen3-0.6B; X=(); fi
mkdir -p /tmp/build; [ -e /tmp/build/vllm ] || cp -r "$(cd / && python3 -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')" /tmp/build/vllm
for l in $BLIND_LABELS; do o=$OUT/$g/$l; mkdir -p "$o"; echo '::progress:: {"phase":"server","step":0,"of":1,"unit":"parts"}'
  PYTHONPATH=/tmp/build VLLM_USE_RUST_FRONTEND=0 setsid vllm serve $M --port 8000 --gpu-memory-utilization .8 --max-model-len 8192 --override-generation-config "$SERVED" "${X[@]}" ${HC_FLAGS:-} > "$OUT/server-$g.log" 2>&1 & P=$!; t=$SECONDS; up=1
  until curl -sf $U/health > /dev/null; do kill -0 $P 2>/dev/null && [ $((SECONDS - t)) -lt 900 ] || { up=0; break; }; sleep 1; done; echo "server $g for $l: up=$up after $((SECONDS - t)) s, flags: ${HC_FLAGS:-none}"; t=$SECONDS
  if [ $up = 1 ]; then PYTHONPATH=/tmp/build timeout ${BLIND_LIMIT:-900} $BLIND_CMD $U $l "$o" > "$o/log.txt" 2>&1; rc=$?; kill -0 $P 2>/dev/null || rc=98; else rc=98; tail -c 1500 "$OUT/server-$g.log"; fi
  [ $rc -ge 2 ] && bad=2; i=$((i + 1)); echo "LABEL $l group=$g exit=$rc seconds=$((SECONDS - t))" | tee -a "$OUT/labels.txt"; echo "::progress:: {\"phase\":\"check\",\"step\":$i,\"of\":$of,\"unit\":\"labels\"}"
  kill -TERM -- -$P 2>/dev/null; for _ in $(seq 60); do kill -0 -- -$P 2>/dev/null || break; sleep 1; done; kill -9 -- -$P 2>/dev/null; wait $P 2>/dev/null; sleep 4; done; exit $bad
