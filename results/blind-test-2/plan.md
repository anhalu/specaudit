*Copy of the plan, fixed before any label was judged. Only names were replaced; program paths are those of this package.*

# Judging the sealed set of 24 builds. Plan, written before any label is started (26 December 2026)

The set: 16 real defects put back into vLLM 0.36.0 and 8 clean copies, under neutral labels. Another agent made and sealed it. The author of this plan has seen no label, patch, key, log or description of it, and knows only the numbers 16 and 8, the release, the models, and that some labels run with a drafter.

## 1. The program
- `kit/check.py` 1.3.2, commit 67cc49a9, sha256 `62ec268a176d29cb9934f296c556012acf7864f47b0c39cde511aac3cc4ea222`. Every pod prints the sha and stops if it is another one. Called through `cert/final_check.py`, with the served defaults of the label's server.
- **One check for each label.** It is the first thing that asks a server of that label, before any other way.
- **Found = accused = exit code 1.** Exit code 0 = not accused. Exit code 2 (nothing could be judged) counts as not found, and for a clean copy as not accused; both are listed.
- **Bar: at least 11 of 16 found AND 0 of 8 clean accused.** Both parts are needed.
- Second count, descriptive, no bar: found among the defects that the key marks "at least 1%".
- **Descriptive only, bar and verdict unchanged:** if a label is accused only by pair tests on the boards of the text (no other text test, no rows, no draws), the table also says whether all differing draws lie in one request of 64 answers. The program counts these answers as independent, which can overstate the evidence when one request meets moved scores. Script: `cert/e2/blocks.py`, which judges the saved answers again with the unchanged code. It runs on all labels before the key is opened, and its output is part of the sealed verdict file.
- Also reported: evidence (text, rows, draws) alone, the value that the page names, seconds.

## 2. Seeds and order
- Labels are sorted by name; the label at place i gets seed i of this list, drawn from the operating system's random source before the seal was sent:
  `289134 948331 511788 809115 740841 172026 543312 193976 373258 479938 869883 324890 864174 140792 940429 152949 265501 497307 490097 328967 707062 313882 671138 926333`
- Labels without a drafter are dealt in this order to the shards 1, 2, 3, 1, 2, 3, ... (as many shards as there are GPUs), then the labels with a drafter in the same way. Within a shard they run in the order of their names, each with its own server start, as the launcher of the set prescribes. Never two labels at once in one container.
- Plain script: seeds 5216, 5768, 2684 (the first is "one run"). Direct call: row seed 75576521.

## 3. When something is run again
- Only for a failure of infrastructure: the server or the pod ended or did not start, the label did not reach the server (launcher codes 97, 98), a time limit, a node or storage fault. Then the same label runs once more with the same seed, in a fresh server; what was measured before the failure is kept and listed with its reason.
- If it fails a second time in the same way, the label counts as **not found** ("the server ends"), or for a clean copy as not accused, and is listed.
- A finished check is never repeated or dropped, whatever it says.

## 4. The other ways, on the same labels
Each has its own rule, fixed here. No way is told anything about a label. Requests of one way never run beside those of another.

| Way | Accused when | Access it needs | Code |
|---|---|---|---|
| Plain script, as written, one run | any probe says WRONG | address, defaults | `cert/plain/plainprobe.py`, sha256 `ccfc0ba8...5906` |
| Plain script, repaired, with its own filter, three runs | the same probe says WRONG in all three runs, after dropping: empty answers; probes that rest on equal answers where the script's own equal requests differed; the faulty "-100" probe | address, defaults, three runs | the same and `repaired.py`; filter in `cert/e2/score.py`, rules R1 and R2 of the paper |
| Log-probabilities after the filters, counts | any group at 100,000 to 1, asked again up to 3 rounds | start-up flag `--logprobs-mode processed_logprobs` | `cert/filtered.py`, 80,000 tokens |
| Log-probabilities after the filters, kept tokens | one judged token on the wrong side, or one distance beyond the margin (readings "rows" or "values") | the same flag | `cert/pathmask.py` |
| (the two together) | either of them | the same flag | |
| The server's log | one logged value differs from the asked one | start-up flag `--enable-log-requests`, a front end that writes it | `cert/pathlog.py` on the plan of `kit/pathcheck.py` |
| Test in the process | one sampling value differs from the asked one, over 90 requests built with vLLM's own classes | the engine's package, no GPU | `cert/e2/process.py` (`cert/path_inprocess.py`, only without the label file and with quiet errors) |
| Direct call of the sampler | chi-square of the counts at p <= 0.001 / number of tests; or a forbidden token; or a greedy row without a best token; or equal rows with one seed that differ | the engine's package, a GPU | `cert/e2/direct.py`, new, see its head |
| Old build against new build | 0.0005 for sampled answers, 0.0005 for repeating ones | a build that one trusts | `cert/e2/oldnew.py` with the rule of `cert/path_compare.py`; old = the published code, same seed as the label |

- **Found and false alarms stand side by side.** For every way, as for the program: defects accused of 16, clean copies accused of 8, labels not judged, and total GPU seconds over the 24 labels.
- GPU seconds of a way = the sum of its wall time on all labels while it holds a GPU. The time to start servers is given in a second column: a start is counted for every way that needs it, as if the way were used alone. For the comparison old against new it includes the checks of the published code. The test in the process holds no GPU: 0 GPU seconds, its CPU seconds are given.
- The direct call must accuse nothing on the stock release in the smoke, with the settings of both kinds of labels. If it does, it is repaired before the final sha of this plan; after that no rule changes.
- Seconds: wall time of each way on a label, without the start of a server (starts are given apart).
- The direct call is new: the earlier one replaced parts of the labelled samplers and could only run with their patch read. This one imports the package and calls `Sampler.__call__` with vLLM's own GPU kernels. It is wider than the earlier one (penalties, a bias, seeded and greedy rows). It does not go through the path with a drafter; there its answer is still counted.
- The programs that import the package print no source line and no path of it, only the type of an error and their own line. The packed files are not unpacked, listed or compared by the runner.
- The answers of the published code (for the comparison) are 24 checks of a clean server with the seeds of the labels, and 3 + 3 seeds twice as a yardstick. They are not results of the program. If the program accuses one, that is reported beside the results.
- Left out: vLLM's sampling mask (a further flag and refused requests; the kept tokens above show the same filters) and Token-DiFR (needs a trusted copy of the model and its own scorer).
- A way that cannot run on a label is "not judged" there, counts as not found, and is listed. Exit codes of a way that say "partly refused by the server" are not failures if it gives a verdict.
- The ways know the kinds of defects of earlier rounds, as the program does.

## 5. Order of the work
1. For each label one server start: the check of the program first, then the plain script, then the test in the process and the direct call beside the idle server (the package of a label exists only while the launcher holds it). 2. A second start for the ways that need flags, and the published code for the comparison. 3. A file with every verdict; its sha256 is committed and sent to the lead. 4. Only then the key is opened, by the lead. 5. The table by label. Nothing in 1 to 3 is changed after 4.
- Before the seal: a smoke on the stock release only (label names S1 and S2 for the same published code), seeds 9101 and 9102, not counted. After the smoke only technical faults of the scripts may be repaired. Repairs are listed below.

## 6. Repairs after the smoke
Smoke 1 (stock 0.36.0, plain and with drafter): every way gave a verdict but two, for technical reasons. No rule and no bar was changed.
1. Direct call: the image has no scipy, and the quiet error handler failed too, so no reason was shown. The tail of chi-square now comes from torch (64 bits, `gammaincc`); the handler keeps its own path.
2. Server's log: `kit/pathcheck.py` stops while it judges rows that hold minus infinity (the flag for log-probabilities after the filters is on in the same start), before it writes its plan. `cert/e2/asklog.py` sends the same requests and writes the plan, and judges nothing; the way never used that judgement. Beam search and repeated questions are not among these requests; the comparison did not read beams before either.
3. The output of the log way overwrote the output file of the launcher; it has another name now.

Seen in smoke 1 and NOT repaired, because it is what this way does: the plain script accuses the stock server with a drafter, as written and repaired over three runs (temperature 0 repeated in batch chat gives two different answers). It will probably accuse clean copies with a drafter as well; its false alarms are shown beside what it finds.

Smoke 2 (stock 0.36.0, only the ways that were repaired, and the test in the process): the direct call accuses nothing, 19 tests each, smallest p 0.032 (plain) and 0.051 (beside the server with a drafter), limit 0.00005; no forbidden token, no wrong greedy row, no pair with one seed that differs. The server's log agrees in 1,268 of 1,268 lines, both times. The direct call has not been tried on a sampler with a known defect, so its power is not shown.

This plan is final with the commit that adds this line. No rule changes after it.

## 7. Amendment, 2026-12-26T10:24Z, before the seal
Ordered by the lead, for a reason that has nothing to do with labels. The author of this plan has still seen no label, log or output of the set.
1. **Start command with a drafter.** Every server with a drafter starts with `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`, the flag of the first blind test: the labels with a drafter in both of their starts, and the published code with a drafter for the comparison of the old build with the new. The direct call makes no server of its own; it runs beside such a server. Labels without a drafter: no change.
   Reason, as reported by the lead (not measured here): without the flag stock 0.36.0 with a drafter dies during check.py, in 6 of 6 fresh starts (a known upstream defect, PR #76906); with it 0 of 6 die and none is accused. Both smokes of this plan already used the flag with the drafter, so they stand for this command.
2. **Launcher code 98** also covers a server that died and no longer answers `/health`. It is a failure of infrastructure, and section 3 applies unchanged: once more with the same seed in a fresh server, and a second failure of the same kind counts as not found.
3. **Server times** are not used for any judgement. They are only reported.

Bars, seeds, order, the rules of all ways and the program stay as they are. Sections 1 to 6 are not edited. This plan is final with the commit that adds this section.
