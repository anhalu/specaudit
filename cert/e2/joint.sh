#!/bin/bash
# After all runs, no GPU: joint.sh RESULT "RUNFOLDER ..." "LABEL:SEED ..." "SEEDS TWICE PLAIN" "SEEDS TWICE DRAFTER". Prints progress only; every verdict goes into files of RESULT.
set -u; R=$1; export OPENBLAS_NUM_THREADS=1 E2_PLAIN="5216 5768 2684" E2_POOL=8; [ -e "$R" ] && { echo "$R exists"; exit 2; }; mkdir -p "$R"; T=$R/all; P=()
python3 cert/e2/collect.py "$R" $2 || exit 2
for g in plain drafter; do n=$T/old-$g/$g/none; Y=; J=; [ $g = plain ] && tw=$4 || tw=$5; for s in $tw; do Y="$Y $n/old-$s:$n/again-$s"; done
  for x in $3; do l=${x%%:*}; s=${x#*:}; [ -d "$T/main-$g/$g/$l" ] && J="$J $l=$n/old-$s:$T/main-$g/$g/$l/$l"; done; python3 cert/e2/oldnew.py "$T/oldnew-$g.json" "$Y" "$J" > "$R/oldnew-$g.txt" 2>&1 & P+=($!); done
mkdir -p "$R/blocks"; ls -d "$T"/main-*/*/*/ | xargs -P 12 -I{} bash -c 'd={}; l=$(basename "$d"); python3 cert/e2/blocks.py "$d$l" > "'"$R"'/blocks/$l.txt" 2> /dev/null || echo "BLOCKS $l | NOT RUN" >> "'"$R"'/blocks/$l.txt"'
S=0; for p in "${P[@]}"; do wait $p || S=2; done; [ $S = 0 ] || { echo "old against new failed"; exit 2; }
cat "$R"/blocks/*.txt > "$R/blocks.txt"; echo "blocks: $(ls "$R/blocks" | wc -l) labels, not run: $(grep -c 'NOT RUN' "$R/blocks.txt")"
python3 cert/e2/score.py "$T" > "$R/score.txt" 2>&1 || { echo "score failed"; exit 2; }; python3 cert/e2/table.py "$R" "$3" || exit 2
(cd "$R" && sha256sum verdicts.csv blocks.txt starts.json score.txt oldnew-*.txt all/verdicts.csv all/oldnew-*.json && find -L all -type f \( -name check.json -o -name report.md -o -name 'plainprobe-*.json' -o -name 'repaired-*.json' -o -name count.json -o -name mask.json -o -name log.json -o -name process.txt -o -name direct.json -o -name ways.jsonl \) -print0 | sort -z | xargs -0 sha256sum) > "$R/SHA256SUMS"
echo "files with a checksum: $(wc -l < "$R/SHA256SUMS")"; sha256sum "$R/verdicts.csv" "$R/SHA256SUMS"
