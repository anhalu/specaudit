#!/bin/bash
# The one-file check as an outside engineer runs it: a stock server is already up, only its address is given. KIT_OLD: result.json of an earlier run (as in production); the report then also lists what only one of the two shows. KIT_AFTER: instead of a path, the tag of the earlier run (its newest result is taken). KIT_TIMES=n: the check runs n times against the same server, into kit1 ... kitn; only the first line and the seconds of each are printed. HC_MEM: share of the memory for the server; HC_FLAGS: more flags for vLLM. KIT_SAVED=1 also compares the rule with cert/httpcheck.py on the saved rows of the fourteenth smoke.
if [ -n "${KIT_AFTER:-}" ]; then KIT_OLD=$(ls "$OUT"/../*-"$KIT_AFTER"/kit*/result.json 2>/dev/null | tail -1); [ -n "$KIT_OLD" ] || { echo "no earlier result of $KIT_AFTER"; exit 2; }; echo "compared with $KIT_OLD"; fi
. cert/build.sh
M=${HC_MODEL:-MODELS/Qwen3-0.6B}; cp -r kit /tmp/kit; S=0; T=()
[ "${KIT_SAVED:-}" = 1 ] && for t in a b c d; do e=vllm; [ $t = c ] && e=sglang; for f in $(ls $OUT/../*-sa-hr$t/*.ordinary.gz); do python3 kit/test_answercheck.py $e $f > /tmp/t_$(echo $f | md5sum | cut -c1-6) 2>&1 & T+=($!); done; done
if [ "$CERT_ENGINE" = sglang ]; then python3 -m sglang.launch_server --model-path $M --port 8000 --mem-fraction-static ${HC_MEM:-.5} > "$OUT/server.log" 2>&1 & h=health_generate; else vllm serve $M --port 8000 --gpu-memory-utilization ${HC_MEM:-.5} ${HC_FLAGS:-} > "$OUT/server.log" 2>&1 & h=health; fi; P=$!
echo '::progress:: {"phase":"server","step":0,"of":2,"unit":"parts"}'
until curl -sf http://127.0.0.1:8000/$h > /dev/null; do kill -0 $P 2>/dev/null || { tail -c 1500 "$OUT/server.log"; exit 2; }; sleep 1; done
echo '::progress:: {"phase":"check","step":1,"of":2,"unit":"parts"}'
check() { (cd /tmp && env -i PATH=$PATH HOME=/tmp python3 /tmp/kit/answercheck.py --url http://127.0.0.1:8000 --out "$1" ${KIT_OLD:+--old "$KIT_OLD"}); }
if [ "${KIT_TIMES:-1}" -gt 1 ]; then
  for i in $(seq "$KIT_TIMES"); do t=$SECONDS; check "$OUT/kit$i" > "$OUT/kit$i.log" 2>&1; s=$?; echo "kit$i exit code $s, $((SECONDS - t)) s: $(head -1 "$OUT/kit$i/report.md" 2>/dev/null || tail -1 "$OUT/kit$i.log")"; [ $s = 2 ] && S=2; done
else
  check "$OUT/kit"; S=$?; echo "ANSWERCHECK exit code $S"; cat "$OUT/kit/report.md"; sed -n '/^```bash/,/^```/p' "$OUT/kit/report.md" | grep -v '^```' > /tmp/repeat.sh; [ -s /tmp/repeat.sh ] && { echo "REPEAT the commands of the report"; bash /tmp/repeat.sh; }
fi; [ "${COST:-}" = 1 ] && { python3 cert/cost.py || S=2; }; kill $P
for t in "${T[@]}"; do wait $t || S=2; done; cat /tmp/t_* 2>/dev/null; echo '::progress:: {"phase":"check","step":2,"of":2,"unit":"parts"}'; [ $S -ne 2 ]
