#!/bin/bash
# starts one stock vLLM server and runs cert/around.py against it
M=${HC_MODEL:-MODELS/Qwen3-0.6B}
vllm serve $M --port 8000 --gpu-memory-utilization ${HC_MEM:-.5} ${HC_FLAGS:-} > "$OUT/server.log" 2>&1 & P=$!
until curl -sf http://127.0.0.1:8000/health > /dev/null; do kill -0 $P 2>/dev/null || { tail -c 1500 "$OUT/server.log"; exit 2; }; sleep 1; done
python3 cert/around.py; S=$?; kill $P; exit $S
