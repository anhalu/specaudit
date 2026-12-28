#!/bin/bash
# finish.sh OUTDIR: after all labels have ended. One folder a label and part, complete by the plan (all steps, or two starts); scores; checksums. Prints no result.
O=$1; H=$(cd "$(dirname "$0")" && pwd); C=DATA; set -e; mkdir "$O"; P=(); Q=(); bad=0
while read -r l g s; do x=${l,,}; for t in j5 j5c; do d=("$C"/*-sa-$t-$x/"$l"/keep)
  if [ ${#d[@]} != 1 ] || [ ! -d "${d[0]}" ]; then bad=$((bad + 1)); echo "$l $t: not one folder" >> "$O/problems.txt"; continue; fi
  [ -f "${d[0]}/all" ] || [ "$(wc -l < "${d[0]}/starts.txt")" = 2 ] || { bad=$((bad + 1)); echo "$l $t: one start only and not complete" >> "$O/problems.txt"; }
  if [ $t = j5 ]; then P+=("$l=${d[0]}"); else Q+=("$l=${d[0]}#C"); fi; done; done < "$H/calls.txt"
echo "${#P[@]} folders for A and B, ${#Q[@]} for C, $bad against the plan"
[ $bad = 0 ] || exit 1
python3 "$H/score.py" "$O/verdicts_ab.csv" "${P[@]}"; python3 "$H/score.py" "$O/verdicts_c.csv" "${Q[@]}"
for p in "${P[@]}" "${Q[@]}"; do d=${p#*=}; echo "${d%#C}"; done | xargs -P 16 -I{} find {} -type f -print0 | sort -z | xargs -0 -P 8 -n 20 sha256sum | sed "s| $C/| |" | sort -k2 > "$O/files.sha256"
cd "$O"; sha256sum verdicts_ab.csv verdicts_c.csv files.sha256 > RESULTS.sha256; chmod a-w ./*; cat RESULTS.sha256
