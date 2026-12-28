#!/bin/bash
# cert/doors.py against one stock server; each endpoint is judged by cert/joint.py, which is told nothing
. cert/build.sh
M=${HC_MODEL:-MODELS/Qwen3-0.6B}; export OPENBLAS_NUM_THREADS=8; N='{"generation_config of the model (T 0.6, top_p 0.95, top_k 20)": [0.6, 0.95, 20, 0.0]}'; J=()
echo '::progress:: {"phase":"server","step":0,"of":2,"unit":"parts"}'; vllm serve $M --port 8000 --gpu-memory-utilization .5 > "$OUT/server.log" 2>&1 & P=$!
until curl -sf http://127.0.0.1:8000/health > /dev/null; do kill -0 $P 2>/dev/null || { tail -c 1500 "$OUT/server.log"; exit 2; }; sleep 1; done
echo '::progress:: {"phase":"check","step":1,"of":2,"unit":"parts"}'; python3 cert/doors.py || exit 2; kill $P
for f in "$OUT"/doors-*.json; do python3 cert/joint.py vllm "$f" "$N" > "$f.txt" 2>&1 & J+=($!); done; S=0; for j in "${J[@]}"; do wait $j || S=2; done; cat "$OUT"/*.txt; echo '::progress:: {"phase":"check","step":2,"of":2,"unit":"parts"}'; exit $S
