#!/bin/bash
# ten sealed samplers in one server; cert/sealed.py sends six kinds of clients to each and judges the rows. The key is not here
. cert/build.sh
M=${HC_MODEL:-MODELS/Qwen3-0.6B}; export OPENBLAS_NUM_THREADS=1; rm -f /tmp/fault_label; python3 "${SEALED_FILE:-cert/faults10.py}" /tmp/build/vllm > "$OUT/patch.log" 2>&1 || { echo "the patch did not apply"; exit 2; }
echo '::progress:: {"phase":"server","step":0,"of":1,"unit":"parts"}'; vllm serve $M --port 8000 --gpu-memory-utilization ${HC_MEM:-.5} ${HC_FLAGS:-} > "$OUT/server.log" 2>&1 & P=$!
until curl -sf http://127.0.0.1:8000/health > /dev/null; do kill -0 $P 2>/dev/null || { tail -c 1500 "$OUT/server.log"; exit 2; }; sleep 1; done
python3 cert/sealed.py ask || { tail -c 1500 "$OUT/server.log"; exit 2; }; kill $P; [ -n "${SEALED_ASK:-}" ] || python3 cert/sealed.py judge      # SEALED_ASK: judged later without a GPU (cert/curve.py)
