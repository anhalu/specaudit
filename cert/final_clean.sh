#!/bin/bash
# How often does the final program accuse a right server, and how long does it take? One server of an untouched build, FINAL_RUNS runs (20) of cert/final_check.py with the seeds FINAL_FIRST (1), ... : each has other prompts, another order and another plan.
# FINAL_SHA: the commit (empty: the release of the image). FINAL_MODEL: folder of the model. The server gets the default values of path group 1, so that there are defaults to leave out. Answers stay in $OUT/seed-<n>/.
U=http://127.0.0.1:8000; N=${FINAL_RUNS:-20}; A=${FINAL_FIRST:-1}; M=${FINAL_MODEL:?}; P=; B=; T0=$SECONDS; export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
stop() { [ -n "$P" ] || return 0; kill -TERM -- -$P 2>/dev/null; for _ in $(seq 60); do kill -0 -- -$P 2>/dev/null || break; sleep 1; done; kill -9 -- -$P 2>/dev/null; wait $P 2>/dev/null; P=; }
trap stop EXIT; tick() { echo "::progress:: {\"phase\":\"$1\",\"step\":$2,\"of\":$N,\"unit\":\"runs\"}"; }; tick server 0
if [ -n "$FINAL_SHA" ]; then rm -rf /tmp/build; ( HC_SHA=$FINAL_SHA; . cert/build.sh ) || exit 2; B=/tmp/build; [ -f $B/vllm/vllm-rs ] && chmod +x $B/vllm/vllm-rs; fi
D=$(python3 -c 'import json; f = json.load(open("cert/path_groups.json"))["1"]["flags"]; print(f[f.index("--override-generation-config") + 1])')
env ${B:+PYTHONPATH="$B"} VLLM_USE_RUST_FRONTEND=${FINAL_RUST:-0} setsid ${FINAL_SERVE:-vllm serve} "$M" --port 8000 --gpu-memory-utilization 0.8 --max-model-len 8192 --override-generation-config "$D" > "$OUT/server.log" 2>&1 & P=$!
t=$SECONDS; until curl -sf $U/health > /dev/null; do kill -0 $P 2>/dev/null && [ $((SECONDS - t)) -lt 900 ] || { echo "the server did not start"; tail -c 2000 "$OUT/server.log"; exit 2; }; sleep 1; done
echo "vLLM $(curl -sf $U/version), $M, up after $((SECONDS - t)) s"; S=0
for i in $(seq $A $((A + N - 1))); do FINAL_ARGS="--seed $i $FINAL_ARGS_MORE" python3 cert/final_check.py $U seed-$i "$OUT"; [ $? -ge 2 ] && S=2; tick runs $((i - A + 1)); done
python3 - "$OUT" <<'P'
import glob, json, sys
X = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/seed-*/check.json"))]; n = len(X); mid = lambda v: sorted(v)[len(v) // 2] if v else 0; show = lambda v: f"{mid(v):.0f} ({min(v, default=0):.0f} to {max(v, default=0):.0f})"
for k in ("text", "rows", "draws"): print(f"TOTAL {k}: accused {sum(x['evidence'][k] == 'wrong' for x in X)}, not judged {sum(x['evidence'][k] == 'not judged' for x in X)}, of {n} runs")
print(f"TOTAL all: accused {sum(x['wrong'] for x in X)} of {n} runs; seconds {show([x['seconds'] for x in X])}, text alone {show([(x['text'] or {}).get('seconds', 0) for x in X])}, asking for rows {show([x['asked'] for x in X])}; seconds in which the server answered nothing {show([x['silent'] for x in X])}; highest evidence of the draws 10^{max((x['draws']['evidence'] for x in X), default=0)}; smallest p of the text {min((z['p'] for x in X for z in (x['text'] or {}).get('tests', [])), default=1):.2g}")
P
echo "in all $((SECONDS - T0)) s"; exit $S
