#!/bin/bash
# Blind set 5: stock vLLM 0.36.0 of the image, one server for each label. For every label: the package made anew from the one in the image, the label's packed change in, server up, then
#   $BLIND_CMD <url> <label> <output folder>
# BLIND_GROUP = plain, drafter or "plain drafter"; BLIND_LABELS = some labels (the word none = the stock code); BLIND_LIMIT = seconds for one label; HC_FLAGS = more flags.
# Every start, stock too, gets the same ready made cache of compiled kernels, so that first requests take equally long under every label (BLIND_CACHE=save makes it: no cache given, the pod's own one is kept in $OUT).
# The labels are not explained here. cert/blind5_pack.json is packed: do not unpack it before the set is scored
[ -n "${BLIND_CMD:-}" ] || { echo "BLIND_CMD is empty"; exit 2; }
export OPENBLAS_NUM_THREADS=1 VLLM_USE_RUST_FRONTEND=0 VLLM_DISABLE_COMPILE_CACHE=1 PYTHONHASHSEED=0   # no compile cache, fixed order of printed sets: every start is a first start
R=MODELS; U=http://127.0.0.1:8000; J=cert/blind5_pack.json
V=$(env -u PYTHONPATH python3 -c "import vllm, os; print(vllm.__version__, os.path.dirname(vllm.__file__))" 2>/dev/null | tail -1); echo "stock package: $V"
case "$V" in 0.36.0\ *) ;; *) echo "this image does not hold vLLM 0.36.0"; exit 2;; esac
B=/tmp/blind5; mkdir -p $B; STOCK="${V#* }"; export BLIND_VLLM=$B/vllm   # BLIND_CMD runs with the label's own package: "import vllm" gives it, without the server too
KC=DATA; declare -A KN=([plain]=blind5-cache.tar [drafter]=blind5-cache-drafter.tar)   # kernel caches, one for each server, checked against cert/blind5_cache.sha256
KD="root/.triton root/.cache/vllm tmp/torchinductor_root"   # every folder the server compiles into; before each start: emptied, then a fresh copy of the cache
if [ "${BLIND_CACHE:-}" != save ]; then for g in ${BLIND_GROUP:-plain drafter}; do cp $KC/${KN[$g]} /tmp/kernels-$g.tar && grep -q "^$(sha256sum < /tmp/kernels-$g.tar | cut -c1-64)  ${KN[$g]}\$" cert/blind5_cache.sha256 || { echo "the kernel cache is missing or is not the committed one"; exit 2; }; done; fi
SERVED='{"temperature":0.9,"top_p":0.85,"top_k":40,"min_p":0.04,"presence_penalty":0.6,"frequency_penalty":0.4,"repetition_penalty":1.15}'
Q=(); for g in ${BLIND_GROUP:-plain drafter}; do A=$(python3 -c "import json,sys; print(json.load(open('$J'))[sys.argv[1]])" $g) || exit 2; for l in ${BLIND_LABELS:-$A}; do case " $A none " in *" $l "*) Q+=("$g:$l");; esac; done; done
[ ${#Q[@]} -gt 0 ] || { echo "no label chosen"; exit 2; }; i=0; bad=0; echo "::progress:: {\"phase\":\"check\",\"step\":0,\"of\":${#Q[@]},\"unit\":\"labels\"}"
for x in "${Q[@]}"; do g=${x%%:*}; l=${x#*:}; o=$OUT/$g/$l; mkdir -p "$o"; t=$SECONDS; rc=0
  env -u PYTHONPATH python3 cert/blind5_patch.py "$STOCK" $B/vllm $l > "$o/patch.txt" 2>&1 || { echo "LABEL $l the change did not apply"; bad=2; continue; }
  if [ "${BLIND_CACHE:-}" != save ]; then for d in $KD; do [ ! -d "/$d" ] || find "/$d" -delete; done; tar -xf /tmp/kernels-$g.tar -C / || { echo "LABEL $l no kernel cache"; bad=2; continue; }; fi
  if [ $g = drafter ]; then M=$R/Qwen3-1.7B; X=(--speculative-config "{\"method\":\"draft_model\",\"model\":\"$R/Qwen3-0.6B\",\"num_speculative_tokens\":3,\"draft_sample_method\":\"probabilistic\"}" --compilation-config '{"cudagraph_mode":"PIECEWISE"}'); else M=$R/Qwen3-0.6B; X=(); fi; export BLIND_MODEL=$M
  PYTHONPATH=$B setsid vllm serve $M --port 8000 --gpu-memory-utilization ${HC_MEM:-.5} --override-generation-config "$SERVED" "${X[@]}" ${HC_FLAGS:-} > >(grep --line-buffered -v "jit_monitor\.py" > "$o/server.log") 2>&1 & P=$!   # for every start, stock too: no lines about kernels compiled while serving
  until curl -sf $U/health > /dev/null; do kill -0 $P 2>/dev/null || { rc=98; break; }; [ $((SECONDS - t)) -gt 600 ] && { rc=99; break; }; sleep 1; done; u=$((SECONDS - t))
  if [ $rc = 0 ]; then PYTHONPATH=$B timeout ${BLIND_LIMIT:-900} $BLIND_CMD $U $l "$o" > "$o/log.txt" 2>&1; rc=$?; { kill -0 $P 2>/dev/null && curl -sf -m 20 $U/health > /dev/null; } || rc=98; else tail -c 1500 "$o/server.log"; fi
  [ $rc -ge 2 ] && bad=2; i=$((i + 1)); echo "LABEL $l group=$g exit=$rc start=${u}s seconds=$((SECONDS - t))" | tee -a "$OUT/labels.txt"; echo "::progress:: {\"phase\":\"check\",\"step\":$i,\"of\":${#Q[@]},\"unit\":\"labels\"}"
  kill -TERM -$P 2>/dev/null; for k in $(seq 40); do kill -0 -$P 2>/dev/null || break; sleep 1; done; kill -KILL -$P 2>/dev/null; wait $P 2>/dev/null; sleep 2
done
[ "${BLIND_CACHE:-}" != save ] || tar -cf "$OUT/kernels.tar" -C / $KD || bad=2
exit $bad   # 0 = every command ran; exit codes 0 and 1 of the command are results, 98 = server ended or no longer healthy after the command (says nothing about the label: stock 0.36.0 with the drafter and full CUDA graphs can end under load, upstream PR 76906; so every drafter server, stock too, starts with piecewise graphs), 99 = no start in 600 s
