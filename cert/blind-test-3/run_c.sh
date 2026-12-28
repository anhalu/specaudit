#!/bin/bash
# Part C: one sealed label in one fresh container, one check with version 1.4. Quiet as run.sh: ends with 0 for every result, 3 = our own setup failed. No result (exit 2, time limit, no server): one more start.
O=$OUT/$B5_LABEL; K=$O/keep; mkdir -p "$K"; export K OPENBLAS_NUM_THREADS=1 BLIND_GROUP=$B5_GROUP BLIND_LABELS=$B5_LABEL BLIND_LIMIT=1500 BLIND_CMD="bash cert/b5/way_c.sh"
g=$(cd kit14/kit && cat check.py more.py pathself.py pathself2.py prompts.txt | sha256sum | cut -d' ' -f1); [ "$g" = 8b3703428fb9e9bbdc73bd80381c5bd5e939449cba37d4d1ff24a55726fdf7b7 ] || { echo "SETUP: version 1.4 is other files"; exit 3; }
python3 -c 'import numpy' 2> /dev/null || { echo "SETUP: no numpy"; exit 3; }
echo "label $B5_LABEL, group $B5_GROUP: begins"; echo '::progress:: {"phase":"wait","step":0,"of":120,"unit":"times 30 seconds"}'; (i=0; while sleep 30; do i=$((i + 1)); echo "still at work"; echo "::progress:: {\"phase\":\"wait\",\"step\":$i,\"of\":120,\"unit\":\"times 30 seconds\"}"; done) & H=$!; trap 'kill $H 2> /dev/null' EXIT
for n in 1 2; do export B5_START=$n; mkdir -p "$O/start$n"; OUT=$O/start$n bash cert/blind5.sh > "$O/start$n/launch.txt" 2>&1; echo "$n $?" >> "$K/starts.txt"
  [ -f "$K/all" ] && break; done
grep -qa "^LABEL " "$O"/start*/launch.txt || { echo "SETUP: the launcher started nothing"; exit 3; }
echo '::progress:: {"phase":"wait","step":120,"of":120,"unit":"times 30 seconds"}'; echo "label $B5_LABEL: ended"; exit 0
