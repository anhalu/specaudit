*Shortened copy: run numbers and notes on our machines are left out.*

# Record of what happened while the labels were sealed

The plan (`plan.md`, commit 3eb66b04) is not changed by anything here.

## 1. Something seen by accident (2026-12-26, about 11:29 UTC, by the E2 runner)

To find out why the unchanged copy ("none") failed, I read the last 3 lines of its `patch.txt` in shards 2 to 7. The set's patch step ended there with a traceback that names one file: `vllm/v1/sample/ops/topk_topp_rows.py` ("os.remove", no such file). It was the same line in all six shards.

The lead was told at once and knows it too. The lead's answer: go on, it names no label, and program, seeds, shards and bars were frozen before, so it can change no verdict. The set's maker says, through the lead, that this file is in every label, clean copies included, so it tells nothing apart. No label's `patch.txt`, the patch program or the pack was opened.

## 2. Failure of the infrastructure before a label was reached

Shards 1 to 7 started 11:05 to 11:13 UTC. The first call of the set's launcher for labels ran as planned in each pod: stage main of the 15 plain labels, in shard 1 after the start check on the stock release. Every later call ended with "the change did not apply" before any server started, the unchanged copy included.

Cause: my driver `cert/e2/run.sh` deleted `/tmp/build` before each call, while the set's patch step remembers its last change elsewhere (my inference; the set's maker says it is right). The mistake is in my driver, not in the set and not in a label.

## 3. Repair, written before the relaunch

- One call of the launcher for one label in one fresh container. Nothing is deleted; `run.sh` refuses a second call in the same container.
- 47 calls: stage main for 9 drafter labels, stage after for 15 plain and 9 drafter labels, the published code once for each shard and each kind of server (7 + 7).
- Labels, seeds, ways, flags, the pairs asked twice and `kit/check.py` are as in the plan. Either of the two GPU nodes may take a call; the node touches no rule.
- Only calls that never started a server are launched. By the lead's decision this does not use up a label's one repeat (rule 3), since nothing was measured. The finished checks of the first calls stay and are not repeated.
- In the first calls, TI YC TZ UR WH WQ XE XV ran after another label in the same container. The set's maker confirms, yes or no only, that all eight ran on their own package. Limit, not checked: a library cache outside the folders the launcher empties (for example FlashInfer's) may have been kept between labels of one container.

## 4. During the runs

- The log of the pod of OR, second stage, was cut off. I checked on the shared disk that its 4 steps had run and that the files were there. With this I also printed the sizes of 4 result files of OR, which can hint whether a way found something. No verdict was opened, nothing was decided from it.
- Labels ran on two machines, so seconds of single labels are not strictly comparable.
- Joint scoring (`joint.sh`, `collect.py`, `table.py`) was written before any verdict was opened. The rules are those of `oldnew.py`, `blocks.py` and `score.py`, which did not change. Processor time was not measured: `cpu_seconds` is wall time of steps that need neither the server nor the GPU.

## 5. Verdicts sealed before the key was opened

- All 47 calls ended with launcher code 0. No label needed a repeat, and no way ended without its files.
- `sealed-verdict-files.sha256` holds the sha256 of 429 files: the table of all verdicts, the descriptive note on pair tests, the comparisons of the old build with the new, and the verdict files of every label and way. Its own sha256 is 0dc2edc51016c1e53318167a526d8873fa47fa8f7d9ab33ed9bc74e54a679003; that of the table `verdicts.csv` (312 lines, 24 labels, 13 ways) is 2d8b1ba298960d5cc10c093780c8399b030d36a5c6c6b1936b48ab7cf9fbb471.
- The first pass of the joint scoring stopped at the last step, because `table.py` had the name of one way wrong. The name was corrected and everything ran again; both passes gave the same verdicts, compared by program without showing one.

## 6. After the key was opened (16:27 UTC, by the lead)

- The key had its sealed sha256 (c9fb91bf…3ff3) and all 429 verdict files had theirs. Check 1.3.2: 9 of 16 defects found, 0 of 8 clean copies accused; the bar of 11 was missed.
- The explanations of the misses were made after this point from the saved answers. No check was run again, and no rule or program was changed.
- The plan says that the direct call was not tried on a sampler with a known defect. It was, before the seal and uncounted: one run on stock 0.35.0 accused the known lost token.
