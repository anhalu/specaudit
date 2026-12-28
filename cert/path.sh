#!/bin/bash
# kit/pathcheck.py against the servers of cert/path_groups.json, group by group; label "-" (an empty /tmp/fault_label) first in each group, then the labels of the group; then the two rivals: the server's own log, and a comparison with label "-".
# PATH_ONLY="1 3": only these groups. PATH_LABELS="- K": only these labels. PATH_FLAGS: more flags for every server, quoted as in a shell. Full reports: $OUT/<group>-<label>/, label "-" is called plain.
. cert/build.sh
B=/tmp/build/vllm; [ -f $B/vllm-rs ] && chmod +x $B/vllm-rs                     # unpacking a package loses the mark that this program may run
if [ -f cert/path_labels.py ]; then python3 cert/path_labels.py $B > "$OUT/private-patch.log" 2>&1 || { echo "path_labels.py failed"; exit 2; }; else echo "no cert/path_labels.py: every label is the untouched build"; fi
export OPENBLAS_NUM_THREADS=8; S=0; P=; U=http://127.0.0.1:8000; eval "$(python3 cert/path_group.py list)"; T=$((TOTAL + 1)); n=0
tick() { echo "::progress:: {\"phase\":\"$1\",\"step\":$2,\"of\":$T,\"unit\":\"parts\"}"; }
start() { # $1: log
  env "${E[@]}" setsid vllm serve "$M" --port 8000 --enable-log-requests "${F[@]}" > "$1" 2>&1 & P=$!; local t=$SECONDS
  until curl -sf $U/health > /dev/null; do kill -0 $P 2>/dev/null && [ $((SECONDS - t)) -lt 900 ] || { echo "the server did not start"; tail -c 1500 "$1"; stop; return 1; }; sleep 1; done; echo "server of group $g is up after $((SECONDS - t)) s"; }
stop() { [ -n "$P" ] || return 0; kill $P 2>/dev/null; for _ in $(seq 60); do kill -0 -- -$P 2>/dev/null || break; sleep 1; done; kill -9 -- -$P 2>/dev/null; wait $P 2>/dev/null; P=; sleep 3; }
label() { [ "$1" = - ] && : > /tmp/fault_label || printf '%s' "$1" > /tmp/fault_label; }
trap stop EXIT; tick server 0
for g in $GROUPS_; do
  eval "$(python3 cert/path_group.py $g "$OUT")"; log="$OUT/$g-server.log"; J=()       # sets M E F L D AT EACH
  if [ $EACH = 0 ]; then label -; start "$log" || { S=2; n=$((n + ${#L[@]})); continue; }; fi
  for l in "${L[@]}"; do
    n=$((n + 1)); d="$OUT/$g-${l/#-/plain}"; mkdir -p "$d"; tick check $n; echo "=== group $g, label $l"; label "$l"
    if [ $EACH = 1 ]; then log="$d/server.log"; start "$log" || { S=2; continue; }; fi
    curl -sf -m 20 $U/health > /dev/null || { echo "the server is gone"; tail -c 1500 "$log"; S=2; break; }
    at=$(stat -c %s "$log"); K=(); [ -f "$OUT/$g-picks.json" ] && K=(--picks "$OUT/$g-picks.json")
    timeout 1200 python3 kit/pathcheck.py --url $U --out "$d" "${D[@]}" "${AT[@]}" "${K[@]}" > "$d/log.txt" 2>&1; rc=$?; [ $rc -ge 2 ] && S=2
    python3 cert/path_group.py show "$d" $rc "$l"; [ -f "$OUT/$g-picks.json" ] || cp "$d/picks.json" "$OUT/$g-picks.json" 2>/dev/null
    sleep 1; tail -c +$((at + 1)) "$log" > "$d/server-part.log"; [ $EACH = 1 ] && stop
  done; stop; label -
  for l in "${L[@]}"; do d="$OUT/$g-${l/#-/plain}"; [ -f "$d/plan.json" ] || continue
    python3 cert/pathlog.py "$d/server-part.log" "$d/plan.json" "$d/pathlog.json" > "$d/pathlog.txt" 2>&1 & J+=($!)
    [ "$l" != - ] && [ -f "$OUT/$g-plain/answers.json.gz" ] && { python3 cert/pathpair.py "$OUT/$g-plain/answers.json.gz" "$d/answers.json.gz" "$d/pathpair.json" > "$d/pathpair.txt" 2>&1 & J+=($!); }
  done; [ ${#J[@]} = 0 ] || wait "${J[@]}"
  for l in "${L[@]}"; do for r in pathlog pathpair; do x="$OUT/$g-${l/#-/plain}/$r.txt"; [ -f "$x" ] && { echo "--- group $g, label $l, rival $r"; head -5 "$x" | cut -c1-300; }; done; done
done; tick rivals $T; exit $S
