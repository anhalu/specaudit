#!/bin/bash
# 12 hidden settings: rows from one server, then cert/joint.py reads them, told nothing. The truth is printed last.
. cert/build.sh
M=${HC_MODEL:-MODELS/Qwen3-0.6B}; export OPENBLAS_NUM_THREADS=1; J=()
echo '::progress:: {"phase":"server","step":0,"of":1,"unit":"parts"}'; vllm serve $M --port 8000 --gpu-memory-utilization ${HC_MEM:-.5} ${HC_FLAGS:-} > "$OUT/server.log" 2>&1 & P=$!
until curl -sf http://127.0.0.1:8000/health > /dev/null; do kill -0 $P 2>/dev/null || { tail -c 1500 "$OUT/server.log"; exit 2; }; sleep 1; done
echo '::progress:: {"phase":"check","step":0,"of":2,"unit":"parts"}'; python3 cert/unsent.py hidden || exit 2; kill $P
echo '::progress:: {"phase":"check","step":1,"of":2,"unit":"parts"}'; for f in "$OUT"/*-hidden.json; do JOBS=1 python3 cert/joint.py vllm "$f" '{}' > "$f.txt" 2>&1 & J+=($!); done
S=0; for j in "${J[@]}"; do wait $j || S=2; done; cat "$OUT"/*.txt; echo "THE HIDDEN SETTINGS (T, top_p, top_k, min_p):"; cat "$OUT/hidden.json"; echo
python3 cert/hidden_score.py "$OUT"; echo '::progress:: {"phase":"check","step":2,"of":2,"unit":"parts"}'; exit $S
