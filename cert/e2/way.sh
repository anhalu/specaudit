#!/bin/bash
# The ways that ask a server, for one label: way.sh URL LABEL OUTDIR, called by the launcher of the set. E2_WAYS: check, old, plain, process, direct (these two import the package under test, beside the idle server), count, kept, log. E2_SEEDS: "label:seed label:seed ...".
# old: only for the label none (the code as published). The program once for each seed of E2_NONE, the old build of the comparison old against new; the first E2_TWICE seeds a second time, its yardstick. These answers are never judged as a result of the program.
U=$1; l=$2; o=$3; S=0; seed=; for x in $E2_SEEDS; do [ "${x%%:*}" = "$l" ] && seed=${x#*:}; done
export DEFAULTS='{"temperature":0.9,"top_p":0.85,"top_k":40,"min_p":0.04,"presence_penalty":0.6,"frequency_penalty":0.4,"repetition_penalty":1.15}'; echo "$DEFAULTS" > "$o/defaults.json"
one() { local n=$1 w=$2 t=$(date +%s.%N); shift 2; "$@" > "$o/$n.txt" 2>&1; local rc=$?; [ $rc -ge 2 ] && S=2; tail -n 400 "$o/$n.txt" | grep -E "${E2_SHOW:-^(FINAL|DIRECT|ERROR|group|nothing wrong in|WRONG in|mask:|rows:|values:|DISAGREE|AGREE|NOT COMPARED|refused)}" | cut -c1-400
  printf '{"way":"%s","label":"%s","name":"%s","rc":%d,"seconds":%.1f}\n' "$w" "$l" "$n" $rc "$(awk "BEGIN {print $(date +%s.%N) - $t}")" | tee -a "$o/ways.jsonl"; [ $rc -ge 2 ] && tail -c 700 "$o/$n.txt"; return $rc; }
for w in $E2_WAYS; do case $w in
  check) [ "$l$E2_CHAIN" = none ] && continue; [ -n "$seed" ] || { echo "no seed for $l"; exit 2; }; FINAL_ARGS="--seed $seed" one check check python3 cert/final_check.py $U $l "$o";;
  old)   [ $l = none ] || continue; k=0; for s in $E2_NONE; do FINAL_ARGS="--seed $s" one old-$s old python3 cert/final_check.py $U old-$s "$o"; k=$((k + 1)); [ $k -le ${E2_TWICE:-3} ] && FINAL_ARGS="--seed $s" one again-$s old python3 cert/final_check.py $U again-$s "$o"; done;;
  plain) [ "$l$E2_CHAIN" = none ] && continue; M=$(curl -sf $U/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])'); (cd cert/plain && sha256sum -c --quiet FROZEN.sha256) || exit 2
         for s in ${E2_PLAIN:-1 2 3}; do for p in plainprobe repaired; do one $p-$s plain timeout 1800 python3 cert/plain/$p.py --url $U --model "$M" --defaults "$DEFAULTS" --seed $s --out "$o/$p-$s.json"; done; done;;
  process) [ "$l$E2_CHAIN" = none ] && continue; M=$(curl -sf $U/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["root"])'); python3 -c 'import json,sys; print(json.dumps({"1": {"flags": ["--override-generation-config", sys.argv[1]]}}))' "$DEFAULTS" > "$o/groups.json"
         CUDA_VISIBLE_DEVICES= one process process bash -c 'timeout 300 python3 cert/e2/process.py "$@" 2> /dev/null' - "$o/groups.json" 1 "$M" "$l";;
  direct) [ "$l$E2_CHAIN" = none ] && continue; one direct direct bash -c 'timeout 900 python3 cert/e2/direct.py "$@" 2> /dev/null' - "$l" "$o/direct.json";;
  count) one count count timeout 900 python3 cert/filtered.py count --url $U --out "$o" --defaults "$o/defaults.json" --tokens ${E2_TOKENS:-80000};;
  kept)  one kept kept timeout 900 python3 cert/pathmask.py check --url $U --out "$o" --defaults "$o/defaults.json";;
  log)   L=$o/server.log; [ -f "$L" ] || L=$(ls -t "$OUT"/server-*.log | head -1); a=$(stat -c %s "$L"); mkdir -p "$o/log"; one ask log timeout 900 python3 cert/e2/asklog.py --url $U --out "$o/log" --defaults "$o/defaults.json"; sleep 2
         tail -c +$((a + 1)) "$L" | grep -a "Received request" | gzip -1 > "$o/log/lines.gz"; one logged log python3 cert/pathlog.py <(zcat "$o/log/lines.gz") "$o/log/plan.json" "$o/log/log.json";;
  esac; done; exit $S
