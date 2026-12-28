*Copy. Commits and folders such as `cert/b5r/` are those of our own repository; the documents are in `results/blind-test-3/`. The set is called "set 5" in this file, and "third blind test" in the paper.*

# Blind set 5: the two rivals of set 4 on the same 36 labels. Plan, written before any label is started (27 December 2026)

**This is run after the key was opened**, on the lead's order: the project's plan had promised both rivals for this set, and they had run on set 4 only. The author of this plan has read the key and the results of the three programs on set 5. So these rows are not blind in the way the others are. What stands against a choice by the key: both programs are older than the set and byte for byte those of set 4 (`cert/b5r/files.sha256`; no file differs from the commit that sealed the scores of set 4), every pod compares the sums, and nobody chose or changed a rule, a limit, a number of requests or a label by the key.

## 1. What runs

| Rival | Program | Accused when (as in set 4) |
|---|---|---|
| Old build against new build | requests of `kit/check.py` 1.3.2 on the label and on stock vLLM 0.36.0, same seed; `cert/e2/oldnew.py` with the rule of `cert/path_compare.py` | p <= 0.0005 for sampled answers or p <= 0.0005 for repeating ones |
| Tokens kept by the filters | `cert/pathmask.py check` | one judged token on the wrong side, or one distance beyond the margin (readings "rows" or "values"); no verdict if the margin is above 1 or no row was judged |

- Served defaults told to both: those of the first plan of this set. Limits as in set 4: 7200 s for the launcher, 900 s for the kept tokens.
- One fresh pod a label, one GPU, **one server start for each rival**, never two programs at once. They cannot share a start: the kept tokens need the flags `--logprobs-mode processed_logprobs --enable-log-requests`, the comparison needs the normal start. It was the same in set 4.
- The published code: one server for each group, asked with the seed of every label of the group; the first three seeds of the group in `calls.txt` are asked a second time on the same server. These pairs are the yardstick of the group, three as in set 4.
- The answers of check 1.3.2 serve only the comparison. The check's own verdict on them is not read, not counted and not printed: its result on this set is the sealed one.

Differences from set 4, needed only to start here: the launcher is that of set 5 (each start begins with a package made anew; servers with a drafter have PIECEWISE graphs, as in set 4); the counts of tokens, which ran before the kept tokens on the same server in set 4, are not run; the comparison is called once for each label, so that one unreadable label stops no other. Its verdict for a label does not depend on the other labels.

## 2. Seeds, order, second start, no verdict

- `cert/b5r/calls.txt`: label, group, new seed, in the order of launching. Seeds and order come from the random source of the operating system; no seed of the first plan is used again. The kept tokens take no seed from outside, as in set 4.
- The rules of `B5_JUDGE_PLAN.md`, sections 2 to 4, hold. A step without a result (new side: no `check.json` with answers; kept tokens: no verdict by the rule above; server not started or ended before the result) gets one more start with the same seed; again none: **no verdict**, a column of its own; a defect counts as not found, a copy as not accused. A finished step is never repeated or dropped. A pod lost to the cluster is launched again and listed.
- The published code: a seed without answers gets one more start; if it fails again, its label has no verdict in the comparison.
- Pods print only begin, at work, end; exit code 0 for every outcome, 3 = our own setup failed.

## 3. Closing and scoring

After the last label a pod without a GPU writes `verdicts_rivals.csv` and the sums of all files and prints only how many labels were read. Both sums are committed before the verdicts are laid beside the key. After that commit nothing is re-run, re-scored or dropped.

## 4. What is printed, whatever comes out

For each rival: found before the sampler (8), inside it (8), with a drafter (8), all (24); harmless copies accused (12); no verdict; GPU seconds a label, for both groups (the comparison: its check on the label plus the check of the published code with that seed; seconds of the CPU beside it; starts apart); finds that rest on the sealed defect, by the standard of `RESULT.md`; finds without (15) and with (9) a relation to an earlier defect; second starts. It is known from set 4 that the comparison can accuse a correct build that draws its random numbers in another way; such copies count as accused.

Smoke first: label `none` in both groups, seed 9101, with a forced second start; not counted. After it only faults of the driver may be repaired. Code: `cert/b5r/`.

## 5. What the smoke showed, written before the first label

The reading of the kept tokens accuses the stock build in the smoke (group plain): one step of 151 in one group of 104 (reading "values", completions with a temperature and forbidden words). The rule is that of set 4 and stays as it is. So the reading can accuse a harmless copy by itself; such copies count as accused. No program was changed after the smoke.

## 6. Closed on 27 December 2026, before the verdicts were laid beside the key

All 36 labels and both servers of the published code ended. The verdict file, the list of sums of all files and the sums of the comparison are closed by `cert/b5/result/RIVALS.sha256`. Nobody has read a verdict. The list of file sums was written a second time: in the first, two file names were garbled, because several `find` wrote at once. The verdict file has the same sum before and after (`d587796d...`).
