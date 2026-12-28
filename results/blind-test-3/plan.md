*Copy. Commits, eight-digit run numbers and folders such as `cert/b5/` or `blind5-key/` are those of our own repository and disk; here the programs are in `cert/blind-test-3/`, the documents in `results/blind-test-3/`, the answers in `raw/blind-test-3/`. The set is called "blind set 5" in these files, and "third blind test" in the paper.*

# Blind set 5: judging 36 sealed labels. Plan, written before any label is started (27 December 2026)

The set: 24 defects picked by a program and 12 harmless copies, on vLLM 0.36.0, sealed in commit 4e24ddb0 (key `c9b8b44f...59b7c`, its README `8c314d6a...0f1d0`). 23 labels without a drafter, 13 with one. The author has read only the set's page, its rules and the checksums, and was told by the lead the served defaults and that no structured-output backend is set by a flag. Launcher, patch program and pack were taken over unread.

## 1. What is judged

| | Program | Per label |
|---|---|---|
| A | `kit/check.py` 1.3.2, sha256 `62ec268a...ea222` | one check |
| B | plain script `cert/plain/plainprobe.py` (`ccfc0ba8...f5906`) with its repairs `repaired.py` (`dfd4506c...d2455`) | three runs |
| C | `check.py` 1.4, only if the lead gives the sha256 of a frozen file by 3 January 2027 | one check, on a start of its own |

- **Found / accused.** A and C: the check says wrong. B, one run: any question fails in the first run (seed 5216). B, three runs: a question still accuses after the two rules of `rules.py` (`95454c73...eb0b6`, unchanged, rule "both"): mostly empty answers give no verdict, and the same question must fail in all three runs. In both, a question fails if the script or its repaired form says WRONG.
- **Targets, fixed before the seal:** at least 17 of 24 defects found and 0 of 12 harmless copies accused, by one check. B has no target; it stands beside A.
- **Defaults told to the programs**, the same for every label: temperature 0.9, top_p 0.85, top_k 40, min_p 0.04, presence 0.6, frequency 0.4, repetition 1.15. The structured-output backend: not stated.

## 2. Seeds and order

- `cert/b5/calls.txt`: label, group, seed of the check, in the order of launching. Seeds and order come from the random source of the operating system. The seeds were drawn as a list and given to the labels in the order of their names. C uses the same seeds and the same order.
- Plain script: 5216, 5768, 2684 for every label, as in set 4.
- One label in one fresh pod with one GPU. On one server start: the check first, then the three runs. Never two programs at once. Pods that wait for a GPU may start in another order.

## 3. A step without a result

- A step has no result if its program ends with another code than "nothing wrong" or "wrong" (the check: nothing could be judged), or passes its limit of 30 minutes, or the server does not start, or, for the plain script, if the server is no longer healthy after the run, as this script calls a dead server wrong.
- Such steps, and only they, get **one more start**, with the same seeds. If there is again no result, the label counts as **no verdict**: a defect as not found, a harmless copy as not accused. An outcome of the second start stands, also if the server ends again under the plain script. Every such case is listed with its reason.
- A finished step is never repeated or dropped. A verdict of the check stands also if the server ends afterwards.
- A pod that is lost to the cluster (node, storage, GPU, eviction, our own setup) is not a start of the label; it is launched again and listed.

## 4. Nobody sees an outcome before the opening

- Pods print that a label begins, is at work, has ended. They end with 0 for every outcome; 3 means that our own setup failed before any server was asked. Whether a second start was needed is written to files only.
- Scoring runs in a pod, writes files and prints only how many labels it read. The sha256 of the verdict file and of all result files are committed; the message to the lead gives no count and no remark.
- The key opens once, after A, B and, if it comes, C are committed.

## 5. Time

Limits: 600 s for a start (launcher), 30 min for a step, 2 h for all steps, 5 h for a pod. Reported: seconds of each program while it holds the GPU, and seconds of each start apart.

## 6. What the paper prints, whatever comes out

1. A table with the rows A, B one run, B three runs (and C) and the columns: found before the sampler (of 8), inside it (of 8), with a drafter (of 8), all (of 24), harmless copies accused (of 12), no verdict, GPU seconds a label. The targets stand beside A and C. A result below target is printed as well.
2. A table of the 24 defects by place: what it does, its size and measure from the key, found by which row.
3. Defects below what the check can see are listed. They stay in the 24. "Below" is taken from the size in the key and the check's stated limits, not from the outcome.
4. Every miss with its cause, found after the opening: not asked, too few tokens, dropped by a rule, outside the check's evidence, no verdict. Every accused harmless copy with what was accused.
5. Steps without a result and second starts.

Code: `cert/b5/`. The scorer was tried on the open files of set 4, where it must give the published counts. Before the first label a smoke runs on the label `none` (stock) in both groups, with a forced second start; it is not counted.

## 7. Addition of 26 December 2026, 22:55 UTC: part C is on

Written before any label was started with version 1.4. Parts A and B were still running; nobody had read a verdict of them.

- **Program:** check 1.4, frozen at commit f8759b79 (tag check-1.4), five files, sha256 of the five together `8b370342...fdf7b7`. They lie in `kit14/`; every pod compares the sum and stops without them or without numpy. The author has not read them.
- **Command:** the one given with the freeze, with the same seven defaults as in A, the backend not stated, at most 900 s. Exit 1 = accused, 0 = not accused, 2 or the time limit = no verdict. "No verdict" is never written as "not accused": it is a column of its own.
- **Once a label, on a server start of its own.** No verdict: one more start with the same seed (section 3); the second outcome stands.
- **Seeds and order:** those of part A (`cert/b5/calls.txt`), as section 2 said before the freeze. The seed picks random words and values, not a kind of request known to be broken; the two versions differ in what they ask, and equal seeds compare them on equal draws where they ask the same.
- **A finding that the page only reports and does not count is no find.** Such findings are listed for every label.
- **Target, decided by the lead before any count:** 17 of 24 and 0 of 12 is for 1.4. The paper calls 1.4 its final version only if it accuses no harmless copy and finds at least as many as 1.3.2. Everything is printed either way. This replaces the target beside A in sections 1 and 6.
- **Smoke:** label `none` in both groups first, not counted. After it only faults of the driver may be repaired.

## 8. Closed on 27 December 2026, before the opening

All 36 labels ended for A, B and C. The verdicts lie in two files, scored by `cert/b5/score.py` and closed by `cert/b5/result/RESULTS.sha256`; the third sum there is that of the list of sums of all result files. Nobody has read a verdict. The key is still closed. Only the progress line changed after the first label (its interval), no step of the judging.
