#!/bin/bash
# way.sh URL LABEL FOLDER, called by the launcher of the set. Does the steps that have no result yet; writes into $K only, prints nothing, ends with 0. A step has a result if its program ended with 0 or 1 (nothing wrong, wrong); for the plain script also: the server is healthy after it, as that script calls a dead server wrong.
U=$1; l=$2; exec > "$K/way$B5_START.txt" 2>&1
export DEFAULTS='{"temperature":0.9,"top_p":0.85,"top_k":40,"min_p":0.04,"presence_penalty":0.6,"frequency_penalty":0.4,"repetition_penalty":1.15}'
healthy() { curl -sf -m 60 "$U/health" > /dev/null; }
step() { local n=$1 h=$2; shift 2; [ -f "$K/done-$n" ] && return; local t=$(date +%s.%N) rc ok=1 up=true; "$@" > "$K/$n.txt" 2>&1; rc=$?; t=$(awk "BEGIN {print $(date +%s.%N) - $t}"); healthy || up=false
  [ $rc -le 1 ] || ok=0; [ $h = 0 ] || [ $up = true ] || ok=0; printf '{"step":"%s","start":%d,"rc":%d,"seconds":%.1f,"healthy_after":%s,"result":%d}\n' "$n" "$B5_START" $rc "$t" $up $ok >> "$K/steps.jsonl"
  if [ $ok = 1 ]; then touch "$K/done-$n"; elif [ "$B5_START" = 1 ]; then mkdir -p "$K/void"; for f in "$K/$n.txt" "$K/$n.json"; do [ -e "$f" ] && mv "$f" "$K/void/"; done; [ $n = check ] && [ -d "$K/$l" ] && mv "$K/$l" "$K/void/"; fi; }
FINAL_ARGS="--seed $B5_SEED" step check 0 timeout 1800 python3 cert/final_check.py "$U" "$l" "$K"
[ "${B5_TEST:-}$B5_START" = 11 ] && exit 0
M=$(curl -sf -m 60 "$U/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
for s in 5216 5768 2684; do for p in plainprobe repaired; do step $p-$s 1 timeout 1800 python3 cert/plain/$p.py --url "$U" --model "$M" --defaults "$DEFAULTS" --seed $s --out "$K/$p-$s.json"; done; done
[ "$(ls "$K"/done-* 2> /dev/null | wc -l)" = 7 ] && touch "$K/all"; exit 0
