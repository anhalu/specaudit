#!/bin/bash
# starts one stock server and runs cert/mixed.py against it. vLLM gets 8 front-end processes: with one, turning 20 log-probabilities a token into text limits the server to about 4,500 tokens a second, and the batch never stays above 64 rows
. cert/build.sh
M=${HC_MODEL:-MODELS/Qwen3-0.6B}
if [ "$CERT_ENGINE" = sglang ]; then python3 -m sglang.launch_server --model-path $M --port 8000 --mem-fraction-static ${HC_MEM:-.5} ${HC_FLAGS:-} > "$OUT/server.log" 2>&1 & h=health_generate; else vllm serve $M --port 8000 --gpu-memory-utilization ${HC_MEM:-.5} ${HC_FLAGS:---api-server-count 8} > "$OUT/server.log" 2>&1 & h=health; fi; P=$!
echo '::progress:: {"phase":"server","step":0,"of":2,"unit":"parts"}'
until curl -sf http://127.0.0.1:8000/$h > /dev/null; do kill -0 $P 2>/dev/null || { tail -c 1500 "$OUT/server.log"; exit 2; }; sleep 1; done
# MX_SHARES="0.1:600000 0.01:2000000:b": one stream for each entry: share of requests that ask for log-probabilities, tokens, name of the arrivals
if [ -n "${MX_SHARES:-}" ]; then S=0; for x in $MX_SHARES; do IFS=: read -r a b c <<< "$x"; mkdir -p "$OUT/share-$a$c"; echo "##### share $a, arrivals ${c:-first}"; MX_LOG="$OUT/server.log" OUT="$OUT/share-$a$c" MX_SEED="$c" MX_SHARE=$a MX_TOKENS=$b python3 cert/mixed.py || S=$?; done
else python3 cert/mixed.py; S=$?; fi; kill $P; exit $S
