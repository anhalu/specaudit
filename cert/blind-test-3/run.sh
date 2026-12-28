#!/bin/bash
# One sealed label in one fresh container: the check once, then three runs of the plain script, on the same server. B5_LABEL, B5_GROUP, B5_SEED; B5_TEST=1 only in the smoke (stock): the first start is stopped after the check, so that the second start is tried.
# Prints nothing about a result, and ends with 0 for every result. 3 = our own setup failed and no server was asked. A step without a result gets one more start, here in the same container; starts and reasons go into files only.
O=$OUT/$B5_LABEL; K=$O/keep; mkdir -p "$K"; export K OPENBLAS_NUM_THREADS=1 BLIND_GROUP=$B5_GROUP BLIND_LABELS=$B5_LABEL BLIND_LIMIT=7200 BLIND_CMD="bash cert/b5/way.sh"
sha() { [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ] || { echo "SETUP: $1 is another file"; exit 3; }; }
sha kit/check.py 62ec268a176d29cb9934f296c556012acf7864f47b0c39cde511aac3cc4ea222; sha cert/plain/plainprobe.py ccfc0ba80581c0fad4be94b1d8510bdd996e6e7861640fbd40a8c707412f5906; sha cert/plain/repaired.py dfd4506caccb6e3f9f11fbe2b4e1541f05070ecea7145b9a97cbfc1da5fd2455
echo "label $B5_LABEL, group $B5_GROUP: begins"; echo '::progress:: {"phase":"wait","step":0,"of":120,"unit":"times 30 seconds"}'; (i=0; while sleep 30; do i=$((i + 1)); echo "still at work"; echo "::progress:: {\"phase\":\"wait\",\"step\":$i,\"of\":120,\"unit\":\"times 30 seconds\"}"; done) & H=$!; trap 'kill $H 2> /dev/null' EXIT
for n in 1 2; do export B5_START=$n; mkdir -p "$O/start$n"; OUT=$O/start$n bash cert/blind5.sh > "$O/start$n/launch.txt" 2>&1; echo "$n $?" >> "$K/starts.txt"
  [ -f "$K/all" ] && break; done
grep -qa "^LABEL " "$O"/start*/launch.txt || { echo "SETUP: the launcher started nothing"; exit 3; }
echo '::progress:: {"phase":"wait","step":120,"of":120,"unit":"times 30 seconds"}'; echo "label $B5_LABEL: ended"; exit 0
