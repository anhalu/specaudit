#!/bin/bash
# way_c.sh URL LABEL FOLDER, called by the launcher: the command fixed at the freeze. 0 nothing wrong, 1 wrong; anything else is no result.
exec > "$K/way$B5_START.txt" 2>&1; D=$K/check14-$B5_START; mkdir -p "$D"; t=$(date +%s.%N)
(cd kit14 && timeout 900 python3 kit/check.py "$1" --defaults '{"temperature":0.9,"top_p":0.85,"top_k":40,"min_p":0.04,"presence_penalty":0.6,"frequency_penalty":0.4,"repetition_penalty":1.15}' --seed "$B5_SEED" --out "$D") > "$D/page.txt" 2> "$D/log.txt"; rc=$?
s=$(awk "BEGIN {print $(date +%s.%N) - $t}"); up=true; curl -sf -m 60 "$1/health" > /dev/null || up=false
printf '{"step":"check14","start":%d,"rc":%d,"seconds":%.1f,"healthy_after":%s,"url":"%s"}\n' "$B5_START" $rc "$s" $up "$1" >> "$K/steps.jsonl"; [ $rc -le 1 ] && touch "$K/all"; exit 0
