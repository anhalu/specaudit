#!/bin/bash
# cert/unsent.py against two starts of one server; the rows of the first are judged while the second starts
. cert/build.sh
M=${HC_MODEL:-MODELS/Qwen3-0.6B}; export OPENBLAS_NUM_THREADS=4; N='{"API defaults (T 1, no filter)": [1.0, 1.0, 0, 0.0], "generation_config of the model (T 0.6, top_p 0.95, top_k 20)": [0.6, 0.95, 20, 0.0]}'; J=()
part() { vllm serve $M --port 8000 --gpu-memory-utilization .5 $2 > "$OUT/server-$1.log" 2>&1 & P=$!
  until curl -sf http://127.0.0.1:8000/health > /dev/null; do kill -0 $P 2>/dev/null || { tail -c 1500 "$OUT/server-$1.log"; exit 2; }; sleep 1; done
  python3 cert/unsent.py $1 || exit 2; kill $P; wait $P; grep -iE 'default.*sampling|generation.config' "$OUT/server-$1.log" | cut -c1-300 | tail -3
  for f in "$OUT"/*-$1.json; do python3 cert/joint.py vllm "$f" "$N" > "$f.txt" 2>&1 & J+=($!); done; }
echo '::progress:: {"phase":"server","step":0,"of":2,"unit":"parts"}'; part default ""; echo '::progress:: {"phase":"check","step":1,"of":2,"unit":"parts"}'; part plain "--generation-config vllm"
S=0; for j in "${J[@]}"; do wait $j || S=2; done; cat "$OUT"/*.txt; echo '::progress:: {"phase":"check","step":2,"of":2,"unit":"parts"}'; exit $S
