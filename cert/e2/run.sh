#!/bin/bash
# The labels of one shard, by every way. E2_LAUNCH: the launcher (cert/e2/stock.sh, or that of the sealed set); E2_PLAIN_L, E2_DRAFT_L: labels; E2_SEEDS, E2_NONE_P, E2_NONE_D: seeds; E2_STAGES: main old after.
# main: for each label one start: the program first, then the plain script, then the test in the process and the direct call (the package of the label exists only then). old: the published code with the same seeds. after: another start with the flags for log-probabilities after the filters and for the log.
O=$OUT; S=0; CALLED=; T0=$SECONDS; export E2_SEEDS OPENBLAS_NUM_THREADS=1; G=$(sha256sum kit/check.py | cut -d" " -f1); echo "program kit/check.py sha256 $G"; [ "$G" = "$FINAL_KIT" ] || { echo "another program than asked: $FINAL_KIT"; exit 2; }
start() { # stage, group, labels, ways, flags
  [ -n "${3// /}" ] || return 0; export OUT=$O/$1-$2; mkdir -p "$OUT"
  if [ -e /tmp/build ] || [ -n "$CALLED" ]; then echo "REFUSED: a second call of the launcher in this container"; exit 4; fi; CALLED=1      # one call for each fresh container: nothing of another label can be left, nothing is deleted
  echo "##### $1 $2: $3"; BLIND_GROUP=$2 BLIND_LABELS="$3" E2_WAYS="$4" BLIND_LIMIT=${E2_LIMIT:-7200} BLIND_CMD="bash cert/e2/way.sh" HC_FLAGS="$5" bash $E2_LAUNCH 2>&1 | tee "$OUT/launch.txt" | grep --line-buffered -E "${SHOW:-.}"; [ "${PIPESTATUS[0]}" = 0 ] || S=2
  if [ -n "$SHOW" ] && [ "$1" != chain ]; then for f in "$OUT/$2"/*/ways.jsonl; do python3 -c 'import json,sys; X=[json.loads(l) for l in open(sys.argv[1])]; print("WAYS", X[0]["label"], len(X), "ran,", round(sum(x["seconds"] for x in X)), "s, without a verdict:", [x["name"] for x in X if x["rc"] > 1] or "none")' "$f"; done; else cat "$OUT/$2"/*/log.txt; fi; }
SHOW=; [ "${E2_QUIET:-}" = 1 ] && SHOW='^(LABEL|::progress::|this image|the kernel cache|no label)'      # a sealed set: only progress and failures, no verdict, before all are committed
DF=${E2_DRAFTFLAGS:-}; MW=${E2_MAIN_WAYS:-check plain process direct}; AW=${E2_AFTER_WAYS:-count kept log}; AF="--logprobs-mode processed_logprobs --enable-log-requests"
for s in $E2_STAGES; do case $s in
  chain) export E2_CHAIN=1; E2_TWICE=0 E2_NONE=9101 start chain plain none "old process direct" ""; E2_TWICE=0 start chain drafter none "process direct count kept log" "$DF $AF"; unset E2_CHAIN
         for f in plain/plain/none/{old-9101/check.json,direct.json} drafter/drafter/none/{direct.json,count.json,mask.json,log/log.json}; do [ -s "$O/chain-$f" ] || { echo "CHAIN no $f"; S=2; }; done; [ $S = 0 ] || { echo "CHAIN FAILED, no label started"; exit 3; }; echo "CHAIN fine";;
  main)  start main plain "${E2_PLAIN_L:-}" "$MW" ""; start main drafter "${E2_DRAFT_L:-}" "$MW" "$DF";;
  old)   [ -z "${E2_NONE_P:-}" ] || E2_NONE=$E2_NONE_P start old plain none old ""; [ -z "${E2_NONE_D:-}" ] || E2_NONE=$E2_NONE_D start old drafter none old "$DF";;
  after) start after plain "${E2_PLAIN_L:-}" "$AW" "$AF"; start after drafter "${E2_DRAFT_L:-}" "$AW" "$DF $AF";;
  esac; echo "stage $s done at $((SECONDS - T0)) s"; done
if [ -n "$SHOW" ]; then echo "in all $((SECONDS - T0)) s"; exit $S; fi                   # comparison, blocks and table: once, over all shards
if [ -d "$O/old-plain" ] || [ -d "$O/old-drafter" ]; then for g in plain drafter; do n=$O/old-$g/$g/none; [ -d "$n" ] || continue; Y=; J=
  for a in "$n"/again-*/; do a=${a%/}; Y="$Y $n/old-${a##*-}:$a"; done; [ $g = plain ] && L=$E2_PLAIN_L || L=$E2_DRAFT_L
  for l in $L; do for x in $E2_SEEDS; do [ "${x%%:*}" = "$l" ] && J="$J $l=$n/old-${x#*:}:$O/main-$g/$g/$l/$l"; done; done; [ -n "$J" ] && [ "${E2_COMPARE:-1}" = 1 ] && { python3 cert/e2/oldnew.py "$O/oldnew-$g.json" "$Y" "$J" || S=2; }; done; fi
for d in "$O"/main-*/*/*/; do [ -f "$d$(basename "$d")/text.json.gz" ] && { python3 cert/e2/blocks.py "$d$(basename "$d")" 2> /dev/null || echo "BLOCKS $(basename "$d") | NOT RUN"; }; done | tee "$O/blocks.txt"
python3 cert/e2/score.py "$O" || S=2; echo "in all $((SECONDS - T0)) s"; exit $S
