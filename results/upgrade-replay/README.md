*Copy of the result page. Changed: the last section, where run numbers and folders of our cluster stood.*

# Replay of public upgrades: result

**Both targets are missed.** compare.py decides 7 of 9 upgrades rightly, with one false stop and one "unclear". It decides 7 of 9 rollbacks rightly, with no false stop, and stops 3 of the 5 that bring back a fault. The plain script, as planned, says "pass" 18 times out of 18: right on all 9 upgrades, and blind to all 5 bad rollbacks.

By the truth table, none of the nine upgrades breaks a value that counts. So on the upgrades a program that always says "pass" gets 9 of 9; only the rollbacks test whether a fault is found.

27 December 2026. 13 servers, 3 checks and 3 script runs each, all started once, none dropped. Verdicts were frozen (commit a08c0e73) before the truth was opened; its sha256 is the one recorded before the runs. Truth: read from public sources by a language-model agent, not measured.

## Upgrades: "pass" is right on all nine

| Step | compare.py | Script, planned | Script, extra | Pairs judged: compare / planned / extra | Minutes: compare / planned / extra |
|---|---|---|---|---|---|
| vLLM 0.33 to 0.34 | pass | pass | | 47 / 48 of 56 | 6.3 / 10.7 |
| vLLM 0.34 to 0.35 | pass | pass | | 47 / 48 of 56 | 5.9 / 10.6 |
| vLLM 0.35 to 0.36 | pass | pass | | 47 / 48 of 56 | 5.2 / 10.5 |
| with drafter, 0.33 to 0.34 | pass | pass | | 43 / 42 of 56 | 6.5 / 58.5 |
| with drafter, 0.34 to 0.35 | **false stop** (min_p, n) | pass | | 43 / 42 of 56 | 7.4 / 54.3 |
| with drafter, 0.35 to 0.36 | pass | pass | | 47 / 48 of 56 | 8.6 / 55.3 |
| SGLang 1.0.0 to 1.0.1 | pass, on 4 pairs only | pass | | 4 / 31 of 42 | 0.8 / 8.5 |
| Dynamo 1.6 to 1.7 | **unclear** | pass, on 4 pairs only | **false stop** | 28 / 4 / 39 of 42 | 6.4 / 3.9 / 9.2 |
| Dynamo 1.7 to 1.8 | pass | pass | **false stop** | 33 / 22 / 39 of 42 | 7.1 / 5.3 / 9.2 |
| **Right** | **7 of 9** | **9 of 9** | **0 of 2** | | |

## Rollbacks: the same runs, read backwards

| Step | Right | compare.py | Script, planned | Script, extra |
|---|---|---|---|---|
| vLLM 0.34 to 0.33 | pass | pass | pass | |
| vLLM 0.35 to 0.34 | pass | pass | pass | |
| vLLM 0.36 to 0.35 | **stop** | **stop** (min_p) | miss | |
| with drafter, 0.34 to 0.33 | pass | pass | pass | |
| with drafter, 0.35 to 0.34 | **stop** | miss | miss | |
| with drafter, 0.36 to 0.35 | **stop** | **stop** (min_p, n) | miss | |
| SGLang 1.0.1 to 1.0.0 | **stop** | miss, on 4 pairs only | miss | |
| Dynamo 1.7 to 1.6 | **stop** | **stop** (n) | miss | **stop** (logit_bias) |
| Dynamo 1.8 to 1.7 | pass | pass | pass | **false stop** |
| **Right** | 9 | **7 of 9** | **4 of 9** | **1 of 2** |

Taking the script's better form for each step, as fixed before the runs: 9 of 9 upgrades and 5 of 9 rollbacks (1 of the 5 stops). Minutes are those of the upgrades above: the runs are the same. They are the time of all runs on both servers, without starting them.

## Why compare.py was wrong, or did not decide
1. **False stop, drafter, 0.34 to 0.35.** 0.34.0 refuses min_p with a drafter (400). 0.35.0 accepts it and, together with top_p, answers wrongly. By the rule of the truth table, a refused value that is now answered wrongly was broken before, so this is no new fault. The finding itself is true, and the page does list "old side only: min_p: refused". The truth file named this case beforehand as one where a right tool may differ. It stays a false stop in the count.
2. **Miss, drafter, 0.35 to 0.34.** The reverse: values that worked are now refused. compare.py lists refusals under "Could not be judged on one side" and does not stop for them.
3. **Miss, SGLang 1.0.1 to 1.0.0.** The check judged 4 of 42 pairs, only defaults at chat. The faults are in the penalties, min_tokens and the seed, which it did not judge there. This "pass" means "not asked".
4. **Unclear, Dynamo 1.6 to 1.7.** 1.6.0 returns no log-probabilities at Responses, 1.7.0 does. The same faults there are seen well on one side and only in part on the other.
5. **Right stop, wrong name: Dynamo 1.7 to 1.6.** The lost value is logit_bias. compare.py calls "n": the request it judged also carried a bias, and check.py wrote "logit_bias was ignored" beside it. logit_bias itself stands under "Not called", because it is also broken at Responses on both sides.

## Why the script was wrong
- **Planned count:** it never stops. Its two rules silence single failures, and on Dynamo 1.6.0 it judged 4 of 42 pairs, because it believes the server's incomplete list of fields. The form with the repairs (supplement) gets 7 of 9 upgrades and 4 of 9 rollbacks. Both of its stops are false: "top_k left out", from a bound on the number of different first tokens that this small model does not reach.
- **Extra,** with the list hidden as in the earlier study: it finds the lost logit_bias of 1.6.0 with 8 clear questions. Its three false stops rest on 7 questions at Responses that fail in all three runs on one side only ([questions.csv](verdicts/questions.csv)). By the truth table, none of these values changed there between the releases.

## Broken on both sides
"Pass" does not mean "nothing wrong". From the truth table:
- **vLLM 0.33 to 0.35:** tokens lost by min_p with top_p; the same for a token list with top_p; min_tokens at Responses. compare.py lists min_p as "Known, unchanged" on both steps without a drafter; it does not show the other two.
- **All vLLM versions here:** token list, bad_words and n are ignored at Responses. Not tested by the check there.
- **With a drafter, 0.33 and 0.34:** min_p and logit_bias refused.
- **SGLang, both:** defaults ignored at completions, several values at Responses. Outside what the check judges.
- **Dynamo, all three:** at Responses only temperature and top_p arrive; min_p with top_p; bad_words refused. compare.py lists most of the Responses faults as known.

## What the known fault behind Dynamo did
Version 1.3.2 can accuse a right server behind Dynamo when a special token is drawn. It decided no step here: at chat and completions, every group called wrong without a bias names min_p, which is truly broken there. These servers all have true faults, so a false accusation beside them would not stand out. The raw answers are kept, so that 1.4 can judge the same steps.

## Side count: what if refusals also stopped?
**After the truth was opened, no result, not used in any count above.** compare.py is unchanged; computed from the saved checks (cert/upgrade_refused.py). It also stops if a pair that was judged on the old side in all three checks is refused on the new side in all three.

| Rule | Upgrades right | False stops | Rollbacks right | Bad rollbacks stopped | False stops |
|---|---|---|---|---|---|
| compare.py as it is | 7 of 9 | 1 | 7 of 9 | 3 of 5 | 0 |
| also stops for a refusal, word for word | 6 of 9 | 2 | 7 of 9 | 4 of 5 | 1 |
| only if the old side did not refuse it too | 7 of 9 | 1 | 8 of 9 | 4 of 5 | 0 |

- **Gained:** with a drafter, 0.35 back to 0.34 (min_p and logit_bias refused at all four endpoints).
- **Why the first wording adds false stops:** with a drafter, 0.33 and 0.34 both refuse min_p, but the default of min_p (nothing sent) was judged right, so the pair counts as judged. It stops the step and its rollback. I added the third row after seeing this.
- SGLang and Dynamo do not change.

## Limits
- "Judged" can rest on the default alone: with a drafter on 0.33 and 0.34, min_p counts as judged although sending it is refused.
- One small model a server (Qwen3-0.6B; with a drafter Qwen3-1.7B). Nine steps, and rollbacks reuse their runs: counts, no rates. The two tables must not be added.
- I knew several of these defects before. Programs, seeds and rules were fixed and mechanical.
- The extra was planned after I had seen the script's 4 of 42 on Dynamo 1.6.0. Leaving the list visible was my omission; the earlier study hid it.
- The count of judged pairs was written before any verdict, but after most runs.

## Files
[PLAN.md](PLAN.md), [TRUTH.md](TRUTH.md), [truth.csv](truth.csv), [table.csv](table.csv), [verdicts/](verdicts/) (verdicts.csv, questions.csv, judged.csv, screen.txt, 18 pages of compare.py, SHA256SUMS). Programs: `cert/upgrade.py`, `upgrade_score.py`, `upgrade_table.py`, `upgrade_refused.py`. Raw answers of the 13 servers and of the extra (`-hidden`): `raw/upgrade-replay/`. Logs of the servers are left out.

From the top folder of the package, without a server:

    python3 cert/upgrade_score.py raw/upgrade-replay NEW_FOLDER
    python3 cert/upgrade_table.py NEW_FOLDER results/upgrade-replay/truth.csv NEW_FOLDER/table.csv

`verdicts/SHA256SUMS` belongs to the original files. `data/` there is `raw/upgrade-replay/` here. All 126 result files named there are unchanged here. Made again, the pages `step-Y6-Y7.md` and `rollback-Y7-Y6.md` can have two lines in the other order, because `compare.py` does not fix it; their content is the same.
