*Copy of the plan. Left out: who gave an order, and notes on the use of our machines. Commits named here are in our own repository.*

# Replay of public upgrades: plan
27 December 2026, committed before any run of this study. Amended once, before the smoke: Dynamo as released, both forms of the script, rollbacks, what is broken on both sides.

**Question.** At each step between two public releases, would the check have made the right decision: stop, or let pass? And the plain script?
**Output:** one table: step | right decision | compare.py (3 checks a side) | script | minutes | broken on both sides. The nine rollbacks follow apart. Nothing else is run.

## 1. Servers
Thirteen servers, each started once. Its runs serve every step it is part of.

| Id | Image or package (official) | Model |
|---|---|---|
| V33 V34 V35 V36 | vllm/vllm-openai v0.33.0, v0.34.0, v0.35.0, v0.36.0 | Qwen3-0.6B |
| D33 D34 D35 D36 | the same four | Qwen3-1.7B, separate draft model Qwen3-0.6B |
| S0 S1 | lmsysorg/sglang v1.0.0, v1.0.1 | Qwen3-0.6B |
| Y6 Y7 Y8 | NVIDIA's public runtime images of Dynamo, vllm-runtime 1.6.0, 1.7.0, 1.8.0, each with the engine it pins: vLLM 0.31.0, 0.33.0, 0.35.0 | Qwen3-0.6B |

**Nine steps:** V33-V34, V34-V35, V35-V36, D33-D34, D34-D35, D35-D36, S0-S1, Y6-Y7, Y7-Y8.

Start lines (everything not written here stays at the default of the release):
- **V:** `vllm serve MODEL --served-model-name m --port 8000 --gpu-memory-utilization 0.5`
- **D:** the same, and `--speculative-config '{"method":"draft_model","model":"DRAFT","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}' --compilation-config '{"cudagraph_mode":"PIECEWISE"}'`. The second flag is needed on 0.35.0 and 0.36.0 (they end under load without it). It is set on all four, so that a step changes the release and nothing else.
- **S:** `python3 -m sglang.launch_server --model-path MODEL --served-model-name m --port 8000 --mem-fraction-static 0.5`
- **Y:** worker `python3 -m dynamo.vllm --model MODEL --served-model-name m --gpu-memory-utilization 0.5`, front end `python3 -m dynamo.frontend --http-port 8000`, discovery through a shared file. Worker and front end are both of the release named: a user upgrades both.

**Dynamo as released.** A provider upgrades the whole image, so a step changes engine and front end together, and the truth covers both. If the cluster cannot pull an image, the pinned vllm-openai image with the PyPI packages of the release takes its place, and this is written down. If a release does not start as pinned, its steps are "not run"; there is no replacement.

**Rollbacks.** Every step is also read backwards, new to old, from the same runs. Releases mostly repair, so the rollbacks supply "stop" cases. They are printed apart from the nine steps and called rollbacks.

**Drafter model.** The pair 1.7B with 0.6B is the one used before; the 0.6B model has no smaller drafter here.

## 2. Runs on each server
Declared defaults: temperature 0.6, top_p 0.95, top_k 20 (generation_config.json of both models). One GPU, nothing else on the server. Order: C1 P1 R1 C2 P2 R2 C3 P3 R3, one after the other.
- **C, the check:** check.py 1.3.2, sha256 62ec268a...4ea222, seeds 8101, 8102, 8103, the same on every server. Dynamo: `--tokenizer`. No other option.
- **P, the script:** plainprobe.py, frozen, sha256 ccfc0ba8...7f5906, seeds 1, 2, 3, `--endpoints` as by default. Where the server has no /tokenize, a relay answers that one path from the model's tokenizer file, as in the earlier study of served stacks; all other bytes pass unchanged.
- **R, the script's repairs:** repaired.py, sha256 dfd4506c...fd2455, the same seeds. It asks the questions that vLLM refuses at temperature 2 instead, and all questions where the server shows no schema. It sends only what it changes.
- Saved for all: check.json, page, all raw answers of the check, the script's file, server log, versions, times. The raw answers stay, so that a later version can judge the same steps.

What is known to be thin: on SGLang the check reads only the text at the chat endpoint, because rows come after the temperature there.

## 3. Decisions
**compare.py**, version 3, sha256 f56932db...bba09b2, `--old` three checks, `--new` three checks, all evidence:

| Exit | Verdict in the table | Decision |
|---|---|---|
| 0 | nothing new | pass |
| 1 | new problem | **stop** |
| 3 | unclear | no decision |
| 2 | cannot compare | no decision |

**Script**, with the two rules of plain-script-rules-2026-12-27 (functions `apply` and `key` of rules.py, unchanged):
1. A question with more than half of its answers empty gives no verdict in that run.
2. A question fails on a server only if it fails in all three runs. Question: endpoint, alone or together, field, probe.

**Stop** if at least one question fails on the new server and not on the old one. Otherwise pass. If the script did not finish three runs on a side: no decision.

**Two forms of the script are counted:** the frozen one (P), and the one with the repairs (a question fails in a run if it fails in P or in R, as in blind set 4). For the nine steps and for the nine rollbacks separately, the better form is the rival we print, the other goes to the supplement. Better: more right decisions; then fewer false stops; then the frozen one. This choice favours the script.

**Rollbacks:** the same rules with `--old` and `--new` exchanged, for compare.py and the script.

## 4. What counts as right
The truth table is written by another agent, a language model, that sees neither the runs nor the verdicts. I know only its sha256 until section 6. It says for each step whether the release brings a newly broken value, and whether this small model can show it.
- **Right decision "stop":** the step has a newly broken value that the small model can show. **Right decision "pass":** all other steps. A step with a new fault that this model cannot show is "pass" for the score and is marked in the table.
- A pass on a "pass" step and a stop on a "stop" step are right. A stop on a "pass" step is a **false stop**. A pass on a "stop" step is a **miss**.
- "No decision" is never right. On a "stop" step it counts as not stopped; on a "pass" step it is no false stop. Both are listed by themselves.
- Beside the decision: does the accused value, at the accused endpoint, belong to the truth of that step? A stop for a wrong reason alone stays a stop in the table and is marked.
- A repair is not a stop: a value broken on the old side only is "pass". In the rollback of that step it is a newly broken value, and "stop" is right if the small model can show it. The truth of a rollback is the same table read backwards.
- **Broken on both sides** is listed for each step, from the truth table, and beside it what compare.py calls "Known, unchanged". So "nothing new" is not read as "nothing wrong". Known example: min_p with top_p on vLLM 0.33.0 to 0.35.0.

**Targets for compare.py,** for the steps and for the rollbacks: no false stop; every "stop" case is stopped. The script has no target; the same count is made for it. Nine steps are few, and a rollback uses the runs of its step: we give the counts, no rate, and never add the two.

## 5. Known before the runs
- **Truth table, committed before any full run:** commit 41c83a4b63af1602525b4b7766890f6c6a70aa8f; sha256 of TRUTH.md fb4668c1df0c68b5b5c286410ab01ad39393940767577e78aa2d449379857142, of truth.csv 780e483c887b87a4e0c231cf8b96e7aeae176685357cd36fbdb2e3da221b8d20. I have not opened either.
- **Smoke:** all ten items done, every server starts as pinned.
- **Seen in the smoke, before any counted run (2026-12-26 19:33Z, vLLM 0.36.0, Qwen3-0.6B, seed 99, not counted):** repaired.py calls top_k "left out" WRONG at chat, Responses and batch: 2 or 3 different first tokens of 40 where it expects 6 to 22. The likely cause is the model, whose first token in chat is nearly always the same at temperature 2; its bounds were set on other models. check.py and the frozen script pass on the same server. No rule or bound is changed: a question that fails on both sides is no stop. If it fails in all three runs on one side only, it is counted as the rules say, and the cause is named.
- **I am not blind.** I know from earlier work: tokens lost by min_p with top_p on vLLM 0.33.0 to 0.35.0, gone in 0.36.0; penalties with overlapped scheduling on SGLang 1.0.0; sampling fields dropped by Dynamo's Responses. The programs, seeds and rules above are fixed and mechanical, so this cannot move a verdict. The choice of the steps came with the order.
- **Known fault of 1.3.2:** behind Dynamo it accuses correct servers when the model draws a special token (dynamo-empty-eot-2026-12-27). This small model draws them. A false stop from it counts as a false stop, and a real loss hidden by it as a miss. The cause is named under the table.
- The frozen script asks for temperatures above 2, which vLLM refuses; there it gives no verdict. repaired.py was written later, with the keys of older defects open.

## 6. Order of work
1. Smoke, not counted: V36, one check (seed 8199) and one run of each form of the script (seed 99). Then for D, S and Y only: does each server start and answer one request.
2. The full runs start when this plan and the sha256 of the truth table are committed, unless the smoke shows something this plan does not foresee.
3. The 13 servers. No run is repeated to replace a verdict.
4. A script writes `verdicts.csv` from the saved files. It and every check.json, script file and compare page get a sha256, committed. Only then is the truth opened, and its sha256 checked.
5. Table and short page.

**Failures.** A server that does not start, or ends during the runs, is started once more and all its runs are made again; both starts are listed with the log. If it ends again, its steps are "no decision". If the cause is the cluster (preemption, node, image pull), it is started again without this limit, and listed.

**Minutes in the table:** the six checks of a step for compare.py, the six runs for the script (P, or P and R, as printed), without starting the servers. A rollback has the minutes of its step.

## 7. Cost
About 23 minutes a server (start 3, three checks 5, three script runs with repairs 15), so 13 servers are about 5 GPU hours, and the smoke 0.7. With 2 GPUs about 3 hours, with 3 about 2, plus image pulls.

## 7. Addition: the script behind Dynamo with the incomplete field list hidden (2026-12-26 21:00Z)
**Written before the first start of this addition, but after I had seen a result:** on Dynamo 1.6.0 the frozen script judged 4 of 42 pairs of endpoint and field, and the repaired script judged little more. Nothing of the truth table has been seen.

- **Reason.** The script asks about a field only if the server's /openapi.json lists it. Dynamo serves such a file, but it leaves most sampling fields out. repaired.py asks everything only where there is no such file. A "pass" of the script on a Dynamo step would mostly mean "not asked".
- **My omission.** The earlier study of served stacks (plain-probe-2026-12-26, arm R) already answered 404 for this file. Section 2 says "as in the earlier study", but my relay only answers /tokenize. This addition restores that setting for repaired.py.
- **What runs.** repaired.py, unchanged, sha256 dfd4506c...fd2455, seeds 1, 2, 3, on Dynamo 1.6.0, 1.7.0 and 1.8.0, all three, whatever the planned runs of 1.7.0 and 1.8.0 show. New starts of the same servers. The relay answers 404 for /openapi.json and /tokenize from the model's file; every other byte passes unchanged.
- **Rules.** The same two rules, the same decision, forward and as rollback, on the runs of this addition alone. What it accuses wrongly is counted as for the others.
- **Before it:** one probe on Dynamo 1.6.0 with seed 99, not counted: all 42 pairs must really be asked. If the relay breaks something else, I stop and report.
- **In the table,** on the two Dynamo steps and their rollbacks: both counts, planned and extra. A sentence that compares the script with the check uses, for each step, the better one for the script. The planned count stays as it is.
- **Pairs judged,** for all servers: how many pairs of endpoint and field the script, check.py and compare.py judged. Script: a pair with at least one verdict other than "cannot tell". check.py: a pair with at least one group judged right or wrong from the rows, and beside it the number of comparisons of the text; compare.py: the pairs judged on both sides. So a "pass" of ours is not "not asked" either.
- The truth stays closed until the verdicts of this addition are committed too.
- **The same help as the earlier adapter gave,** compared line by line with cert/plain/served.py: numbers of tokens for /tokenize from the model's tokenizer file, and 404 for /openapi.json, after which repaired.py assumes every field. Nothing more was given there, so no list is needed. The probe also checks that the questions with a bias or a list of tokens are really sent with numbers.
- **Exact count of pairs judged** (`cert/upgrade_score.py`, function `judged`, before any verdict of a step was computed): 14 fields of the script at each endpoint it found on the server. A pair counts only if it is judged in every one of the three runs; on a step, only if on both sides. For check.py, "a and b" counts for both values, and comparisons of the text count where they name one endpoint and one value. Tried on six finished servers, for the counts only: vLLM 0.33.0 check 47, script 48 of 56; SGLang 1.0.0 check 4, script 31 of 42; Dynamo 1.6.0 check 28, script 4 of 42.
