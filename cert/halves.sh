#!/bin/bash
# The methods of METHODS (path, self, self2; default: all) on every label of a server (two-halves.md). HALVES_PART: inside, before or release. HALVES_LABELS="1C 1B": only these labels (the smoke). All answers stay in $OUT/<label>/.
S=0; P=; U=http://127.0.0.1:8000; T0=$SECONDS; n=0; SERVE=${HALVES_SERVE:-vllm serve}; export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
mapfile -t STARTS < <(python3 cert/halves.py starts); TOTAL=0; for s in "${STARTS[@]}"; do eval "$s"; TOTAL=$((TOTAL + ${#L[@]} * ${#W[@]})); done; [ $TOTAL = 0 ] && { echo "nothing to run"; exit 2; }
tick() { echo "::progress:: {\"phase\":\"$1\",\"step\":$n,\"of\":$TOTAL,\"unit\":\"checks\"}"; }
label() { if [ "$1" = - ]; then : > /tmp/fault_label.new; else printf '%s' "$1" > /tmp/fault_label.new; fi; mv /tmp/fault_label.new /tmp/fault_label; sleep .5; }
made() { sleep .5; curl -sf -m 20 $U/metrics | awk '/^vllm:generation_tokens_total/ {s += $NF; k = 1} END {if (k) printf "%.0f", s}'; }
stop() { [ -n "$P" ] || return 0; kill -TERM -- -$P 2>/dev/null; for _ in $(seq 60); do kill -0 -- -$P 2>/dev/null || break; sleep 1; done; kill -9 -- -$P 2>/dev/null; wait $P 2>/dev/null; P=; sleep 2; }
build() { # $1: commit, $2: program that patches it. The folder of the package is left in $B; the release of the image needs none
  B=; [ -n "$1" ] || return 0; B="/tmp/build-${1:0:10}-${2%.py}"; [ -d "$B" ] && return 0
  rm -rf /tmp/build; ( HC_SHA=$1; . cert/build.sh ) || return 1; mv /tmp/build "$B"; [ -f "$B/vllm/vllm-rs" ] && chmod +x "$B/vllm/vllm-rs"
  [ -z "$2" ] || python3 "cert/$2" "$B/vllm" > "$OUT/patch-${2%.py}.log" 2>&1 || { echo "$2 does not apply"; cat "$OUT/patch-${2%.py}.log"; return 1; }; }
trap stop EXIT; tick server
for s in "${STARTS[@]}"; do
  eval "$s"; rm -f /tmp/fault_label; build "$SHA" "$PATCH" || { S=2; n=$((n + ${#L[@]} * ${#W[@]})); rm -rf "$B"; continue; }
  label "${L[0]}"; log="$OUT/server-$N.log"; t=$SECONDS; up=1; echo "$D" > "$OUT/defaults-$N.json"
  env ${B:+PYTHONPATH="$B"} "${E[@]}" setsid $SERVE "$M" --port 8000 "${F[@]}" > "$log" 2>&1 & P=$!
  until curl -sf $U/health > /dev/null; do kill -0 $P 2>/dev/null && [ $((SECONDS - t)) -lt 600 ] || { up=0; break; }; sleep 1; done
  if [ $up = 0 ]; then echo "server $N did not start"; tail -c 1500 "$log"; stop; S=2; n=$((n + ${#L[@]} * ${#W[@]})); continue; fi
  echo "server $N: vLLM $(curl -sf $U/version) is up after $((SECONDS - t)) s"
  for i in "${!L[@]}"; do
    label "${L[$i]}"; d="$OUT/${LN[$i]}"; mkdir -p "$d"
    for w in "${W[@]}"; do
      a=$(made); t=$(date +%s.%N)
      if [ $w = path ]; then K=(); [ -f "$OUT/picks-$PICKS.json" ] && K=(--picks "$OUT/picks-$PICKS.json")
        timeout 1200 python3 kit/pathcheck.py --url $U --out "$d" --defaults "$OUT/defaults-$N.json" "${AT[@]}" "${K[@]}" > "$d/path.txt" 2>&1; rc=$?; [ -f "$OUT/picks-$PICKS.json" ] || cp "$d/picks.json" "$OUT/picks-$PICKS.json" 2>/dev/null
      elif [ $w = self2 ]; then timeout 600 python3 cert/halves.py self2 $U "$D" $TOKENS2 $ROOM "$d/self2" > "$d/self2.txt" 2>&1; rc=$?
      else timeout 600 python3 cert/halves.py self $U "$D" $TOKENS $ROOM "$d/self" > "$d/self.txt" 2>&1; rc=$?; fi
      e=$(awk "BEGIN {print $(date +%s.%N) - $t}"); [ $rc -ge 2 ] && { S=2; tail -c 600 "$d/$w.txt"; }; n=$((n + 1)); tick check
      python3 cert/halves.py line "$d" "${LN[$i]}" "${LT[$i]}" $w $rc $e "$a" "$(made)" $LOOSE
    done
    curl -sf -m 20 $U/health > /dev/null || { echo "the server is gone"; tail -c 1500 "$log"; S=2; break; }
  done; stop
done
: > /tmp/fault_label; python3 cert/halves.py sum "$OUT"; echo "in all $((SECONDS - T0)) s"; exit $S
