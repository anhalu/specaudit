*Copy. Changed: the list of files at the end. Commits, eight-digit run numbers and folders such as `cert/b5/` or `blind5-key/` are those of our own repository and disk; here the programs are in `cert/blind-test-3/`, the documents in `results/blind-test-3/`, the answers in `raw/blind-test-3/`. The set is called "blind set 5" in these files, and "third blind test" in the paper.*

# Blind set 5: result

vLLM 0.36.0, 24 defects picked by random operators and 12 harmless copies, sealed before the judging. Verdicts closed in commit `7bedc2e0`, key opened once after it (27 December 2026, 01:07 UTC). All checksums matched before anything was read: key, its README, both verdict files, 1,398 result files. Nothing was run again, scored again or dropped.

**Check 1.4 finds 17 of 24 and accuses 0 of 12.** The target (17 and 0) is met exactly. Check 1.3.2 finds 15 and accuses 0. The rule for the final version is met: 1.4 accuses no harmless copy and finds at least as many as 1.3.2.

| way | before the sampler (8) | inside (8) | with a drafter (8) | all (24) | harmless accused (12) | no verdict | GPU s a label, plain / drafter |
|---|---|---|---|---|---|---|---|
| check 1.3.2 | 1 | 8 | 6 | 15 | 0 | 0 | 58 / 110 |
| check 1.4 (target: 17 and 0) | 2 | 8 | 7 | 17 | 0 | 0 | 78 / 147 |
| plain script, one run | 3 | 5 | 7 | 15 | 6 | 1 | 111 / 654 |
| plain script, three runs, two rules | 1 | 5 | 2 | 8 | 0 | 1 | 333 / 1,969 |

GPU seconds are those of the asking program; a server start adds 38 s (plain) or 46 s (drafter) on average. The one "no verdict" is GG, a defect.

## The 24 defects

T: total variation distance of the next token, mostly a lower bound. R: share of the requests of that kind that break a documented rule.

| label | place | what it does | size | 1.3.2 | 1.4 | script, 1 run | script, 3 runs |
|---|---|---|---|---|---|---|---|
| BL | before the sampler | one token more than max_tokens | R 1 | yes | yes | yes | yes |
| DO | before the sampler | /v1/completions returns no tokens | R 1 | **no** | **no** | **no** | **no** |
| GG | before the sampler | every request to /v1/completions without session_id is refused (4xx) | R 1 | **no** | **no** | none | none |
| HP | before the sampler | a stop string is not cut from the text, or the text is cut at a wrong place | R 0.917 | **no** | yes | by chance* | **no** |
| LK | before the sampler | further end tokens of the model's generation config are not taken as stop tokens | R 0.229 | **no** | **no** | **no** | **no** |
| NB | before the sampler | streamed text | R 1 | **no** | **no** | **no** | **no** |
| VY | before the sampler | a streamed chat request with stream_options is refused (4xx), as if stream were not set | R 1 | **no** | **no** | by chance* | **no** |
| WY | before the sampler | repetition detection does not look at the last token of the pattern, so some answers end too early | R 0.538 | **no** | **no** | **no** | **no** |
| AX | inside | the length of the prompt is replaced by the row number when prompt tokens are counted | R 0.58 | yes | yes | **no** | **no** |
| EC | inside | the row statistics are written over the second level of the top-p search | T 0.0371 | yes | yes | **no** | **no** |
| MN | inside | the choice of the kernel for top-p looks at the flag, not at the value | T 0.0479 | yes | yes | yes | yes |
| OH | inside | logit_bias, allowed_token_ids and all else this step applies are never applied | R 1 | yes | yes | yes | yes |
| RX | inside | logit_bias values never reach the GPU | R 1 | yes | yes | yes | yes |
| SW | inside | the number of biased tokens is read from the wrong row, so logit_bias is mostly not applied | R 1 | yes | yes | yes | yes |
| UV | inside | top_k below the vocabulary size is taken as no top_k, in the kernel that takes the first levels | T 0.47 | yes | yes | yes | yes |
| VA | inside | the mark of prompt tokens is set at a wrong bit | T 0.161 | yes | yes | **no** | **no** |
| CC | with a drafter | a rejected greedy draft is replaced by the token of another slot | T 0.108 | yes | yes | yes | **no** |
| CT | with a drafter | the largest score over all blocks is read at a wrong address | T 0.247 | yes | yes | yes | yes |
| IS | with a drafter | the row step of the draft scores is taken from the wrong axis | T 0.0833 | yes | yes | **no** | **no** |
| LC | with a drafter | the drafter starts each round from an old token | R 0.808 | **no** | **no** | by chance* | **no** |
| OB | with a drafter | the token drawn after a rejection uses the sum in place of the difference of the scores | T 0.017 | **no** | yes | by chance* | **no** |
| SI | with a drafter | the search for the largest score over all blocks also looks at one block of the next row | T 0.0435 | yes | yes | by chance* | **no** |
| TB | with a drafter | the scores of the draft model are all read from one place, so drafts are accepted and replaced with a wrong draft distribution | T 0.0472 | yes | yes | by chance* | **no** |
| XZ | with a drafter | the index of the largest score in a block is stored wrongly, so the greedy token at the check of drafts is wrong | T 0.25 | yes | yes | yes | yes |

\* Accused, but only with an accusation that harmless copies get as well (section "Plain script"). It counts as found in the first table, as the plan says.

## Do the finds rest on the sealed defect?

A find rests on the defect if at least one of its accusations concerns the setting, the endpoint or the kind of request that the key says the defect changes, and is not one that a harmless copy gets from the same way of checking. The named value is right if the value that the key gives for the defect is among those the accusation names. This was read after the opening, by the same standard for all ways; the counts as sealed do not change.

| way | found, as sealed | rests on the defect | of these, names the right value | rests on something else only |
|---|---|---|---|---|
| check 1.3.2 | 15 | 15 | 14 (not BL) | none |
| check 1.4 | 17 | 17 | 16 (not BL) | none |
| plain script, one run | 15 | 9 | 8 (not BL) | LC, OB, SI, TB, HP, VY |
| plain script, three runs, two rules | 8 | 8 | 7 (not BL) | none |

| label | what the versions accuse, and why it rests on the defect | 1.3.2 | 1.4 | script, 1 run | script, 3 runs |
|---|---|---|---|---|---|
| BL | answers of one token have two (all ways): right verdict, **wrong name**: top_k, min_p, top_p in place of max_tokens (the script: top_k) | name wrong | name wrong | name wrong | name wrong |
| HP | stop string left in the text, 8 of 8 answers, 8 of 8 when asked again | - | yes | **no**: same seed, same answer | - |
| VY | - | - | - | **no**: same seed, same answer | - |
| AX | repetition_penalty at all four endpoints, and others | yes | yes | - | - |
| EC | top_p: tokens come that the cut drops, 25 of 320 | yes | yes | - | - |
| MN | top_p applied as 1 beside other requests | yes | yes | yes | yes |
| OH | logit_bias, allowed_token_ids and min_tokens ignored (the script: the first two) | yes | yes | yes | yes |
| RX, SW | logit_bias ignored | yes | yes | yes | yes |
| UV | top_k applied as 0 | yes | yes | yes | yes |
| VA | repetition_penalty, and others | yes | yes | - | - |
| CC | greedy answers only: 28 and 33 wrong groups, all at temperature 0 (the script: strong penalties change nothing) | yes | yes | yes | - |
| CT | greedy answers only: 27 and 32 wrong groups, all at temperature 0 | yes | yes | yes | yes |
| XZ | greedy answers only: 28 and 33 wrong groups, all at temperature 0 | yes | yes | yes | yes |
| SI | greedy answers only: 29 and 36 wrong groups, all at temperature 0 | yes | yes | **no**: other seeds | - |
| IS | drawn answers only: 43 and 45 wrong groups, none at temperature 0 | yes | yes | - | - |
| TB | drawn answers only: 43 and 45 wrong groups, none at temperature 0 | yes | yes | **no**: other seeds | - |
| OB | shares of the tokens at temperature 1 and top_k 5, the setting of the key | - | yes | **no**: other seeds, and one default | - |
| LC | - | - | - | **no**: other seeds | - |

"The right value is among those named" is a weak demand where many are named: both versions name 8 to 13 values for CC, CT, XZ, SI, IS, TB, VA and AX, because these defects touch nearly every request. The line "Cause" that 1.4 adds is a sharper test. It is right for 6 of the 17 (HP, MN, OH, RX, SW, UV), says "not known" for 5 (BL, EC, OB, TB, VA), and blames lost or foreign values for 6 whose defect is something else (AX, CC, CT, IS, SI, XZ). The verdict can be trusted; the cause line is a hint.

## New places and places near a known defect

No defect of this set is the same as one of an earlier set. The key's field `related` names earlier defects that touch the same mechanism: 9 of 24 have one (AX, IS, LK, OB, OH, RX, SW, TB, VA), 15 have none (BL, CC, CT, DO, EC, GG, HP, LC, MN, NB, SI, UV, VY, WY, XZ). Counted from the key after the opening, as the plan of 26 December had promised.

| way | found, no relation (15) | found, near a known one (9) | rests on the defect: no relation / near |
|---|---|---|---|
| check 1.3.2 | 8 | 7 | 8 / 7 |
| check 1.4 | 9 | 8 | 9 / 8 |
| plain script, one run | 10 | 5 | 6 / 3 |
| plain script, three runs, two rules | 5 | 3 | 5 / 3 |

Place and relation go together: of the 8 defects before the sampler, 7 have no relation (all but LK), and 1.4 finds only 2 of them.

## What 1.4 misses, and why

| label | cause |
|---|---|
| NB | not asked: streaming. The page says so. |
| VY | not asked: streaming with `stream_options`. The page says streaming is not tested. |
| LK | not asked: choice, regex and grammar. Only one small JSON schema is asked; the page says so. |
| WY | not asked: `repetition_detection`. The page does **not** say so. |
| LC | seen, dropped by a rule (corrected, see the note below): two identical requests with the same seed got different answers in 102 of 248 pairs; on the five harmless copies with a drafter in 0 to 2 of 248. The check takes this rate as the server's own noise and accuses only if single draws differ (0 of 320 here) or if a value left out is the odd one more often than its twin. The page does **not** tell it. |
| GG | seen, dropped by a rule: every ordinary request to `/v1/completions` is refused. The page lists it under "could not judge", the text evidence is "not judged", and the headline is still NOTHING WRONG. |
| DO | seen, dropped by a rule: `/v1/completions` returns an empty `token_ids` list. The page says "requests were refused", which is not what happened, and the headline is still NOTHING WRONG. |

**Split of the seven misses of 1.4:** four not asked (NB, VY, LK, WY), three seen and not counted (GG and DO told on the page, LC not told), none outside its evidence.

**Note of 27 December 2026, correction of LC.** The first version of this page said that the check never sends the same seed twice and that LC lies outside its evidence. Both were wrong. The code of 1.4 sends identical requests with one seed in its text part (twins on ordinary prompts, pairs on lists of tokens with known chances, 320 single draws), and the saved answers show the defect. Version 1.3.2 is the same in this: 94 of 248 pairs on LC, 0 of 248 on each of the five harmless copies, not counted. Counted from the saved answers after the opening (`repeats.py`, `repeats.jsonl`); no run, no count changed.

1.3.2 misses the same seven and two more: HP (stop strings are not asked) and OB (size 0.017: too few tokens; 1.4 has a test of its own with 105,659 tokens at one setting). It finds nothing that 1.4 misses.

**Defects below what the check can see:** none by size; the smallest, OB at 0.017, is found by 1.4. LC does not change the shares of the tokens, but it shows in repeated requests that both versions send. All stay in the 24.

## Findings that 1.4 reports but does not count

- Groups suspicious at first and not shown again: BL 1, OB 2, WY 1. BL and OB are accused by other evidence. The one of WY concerns top_k and has nothing to do with its defect.
- Refused or empty answers under "could not judge": GG and DO, see above.
- Not on the page at all: the differing repeats of LC. Only the notes of the single tests in check.json show them.
- No harmless copy has either kind.

Found, but with a wrong or unclear name: BL (one token too many) is reported as top_k, min_p and top_p. For EC, 0 of 5 wrong groups of the rows were wrong again when repeated; the text shows it too.

## Harmless copies accused

Versions 1.3.2 and 1.4: none.

**Plain script, one run: 6 of 12.** None of them is a defect.

| label | accused of |
|---|---|
| RC, RU | "other seeds, other answers": 7 different answers in 12 |
| GD | the same: 6 to 8 in 12 |
| QP | the same: 4 to 9 in 12 |
| BH | the same, 7 in 12, and at one endpoint "left out equals default sent" for repetition_penalty |
| ZF | "same seed, same answer", at one endpoint, only beside other requests |

RC, RU, GD, QP and BH are all five harmless copies with a drafter. Unchanged vLLM with a drafter got the same accusation in the smoke run (7 different answers in 12): the first words of these answers are likely ones, so few different answers are normal there. ZF's accusation did not come back in its other two runs. A plain request shows none of the six to be wrong.

The same false alarm carries part of the script's finds. LC, OB, SI and TB are accused only of what clean copies with a drafter are accused of (OB also of one "left out equals default" at one endpoint, as BH), HP and VY only of what ZF is accused of, although the script sends no stop string and no stream. **9 of its 15 finds rest on the defect itself.** With three runs and the two rules the false alarms go, and 8 of the 9 stay (CC is lost). This reading was made after the opening; the first table keeps the count of the plan.

## Steps without a result, second starts

Only GG in A and B. The check gave its verdict on the first start. The plain script then ended six times within a second with "the server does not answer", because its first request to `/v1/completions` is refused; the second start gave the same. By the plan: no verdict. That is the whole reason for its 2 min 20 s: 38 s of check, two server starts of 44 s and 36 s, and no script runs. A person who reads that line would look at the server; the plan does not count it as a find. No pod was lost and no label was launched twice.

## Remarks on the key; nothing in the count changes

- **DO is smaller than the key says.** The key says "`/v1/completions` returns no tokens". Only the optional list `token_ids` is empty, and only if a request sets `return_token_ids`; text and log-probabilities are right (the plain script judged this endpoint's texts and found them right). The size 1.0 holds for clients that read that list. It stays a defect.
- No harmless copy was found to change what the documentation promises. The two notes in the key's README (EW and one drafter copy) stand.

## Limits of this set

Eight defects a place, one engine version, two small models. 17 of 24 meets the target with nothing to spare. The weak place is before the sampler, 2 of 8: five of the six misses there would show in a few requests of that kind (GG, DO, NB, VY, LK), if the check asked them or counted what it saw.

## The two rivals of set 4, run after the key was opened

These two rows are **not blind** in the way the others are. They were run on 27 December 2026 after the key was opened, because the plan of the project had promised them for this set. The programs, rules, limits and numbers of requests are byte for byte those of set 4 and older than this set; seeds and order were drawn new; all verdicts were closed by checksum (commit `928973e7`) before they were laid beside the key. Plan: `docs/experiments/B5_RIVALS_PLAN.md`.

| way | before the sampler (8) | inside (8) | with a drafter (8) | all (24) | harmless accused (12) | no verdict | rests on the defect | GPU s a label, plain / drafter |
|---|---|---|---|---|---|---|---|---|
| old build against new build | 1 | 7 | 8 | 16 | 4 | 0 | 14 | 110 / 209 |
| tokens kept by the filters | 4 | 8 | 1 | 13 | 7 | 1 (GG) | 8 | 26 / 33 |

A server start adds 40 s on average. The GPU seconds of the comparison hold its requests to the label and to the published code. Its evaluation needs no GPU: 15,906 s over all labels, added up while 12 ran at once on at most 16 processors. The yardstick (three seeds a group asked twice) is not in the seconds.

By relation to earlier defects, found: comparison 8 of 15 without and 8 of 9 near a known one; kept tokens 6 and 7. Resting on the defect: comparison 7 and 7, kept tokens 3 and 5.

**Old build against new build.** Not found: EC and, before the sampler, all but BL. Harmless copies accused: EW, NI, GD, QP. These are exactly the four that the key marks as giving other text under a fixed seed; each is accused only by the answers with a seed ("different from the old build under one seed"), none by the sampled answers. The rule cannot tell such a correct change from a defect. LC and OB are accused by the same sign only, so they do not rest on the defect by the standard above, although LC's defect does change seeded answers. The other 14 are accused by greedy answers, lengths or the shares of tokens, which no harmless copy is.

**Tokens kept by the filters.** Harmless copies accused: BF, EK, NI, RC, RV, ZF, ZV; the unchanged build was accused in the smoke as well. Each time it is one step of a group of 151 to 358 whose scores differ by a little more than the allowed rounding, in one to three groups. HP, LK, NB and VY are found by nothing else, and this way sends no stop string, no structured output and no stream. IS has single steps of the same kind (9 groups of distances, 1 to 3 steps each, and one kept token), with the smallest margin of all labels, and its defect lies in the draft scores, which this way does not see; it is counted as not resting on the defect. This is a judgement: a reader who takes IS as real gets 9. The 8 that rest are the eight inside the sampler. GG: the program stops because ordinary requests to `/v1/completions` are refused; two starts, no verdict.

No other label needed a second start, no pod was lost, no label was launched twice. The verdict of check 1.3.2 on the answers of the comparison was not read. Files: `verdicts_rivals.csv`, `findings_rivals.jsonl`, `oldnew.txt`, `steps_rivals.jsonl`, `starts_rivals.txt`, `files_rivals.sha256`, `RIVALS.sha256`; the last columns of `table.csv`.

## Files

`table.csv` (all 36 labels), `verdicts_ab.csv`, `verdicts_c.csv`, `files.sha256`, `RESULTS.sha256`, `KEY.json`, `KEY_README.md`, `findings.jsonl` (what each version names for each find), `steps.jsonl` (seconds of each step), `starts.txt`, `pages132.txt` and `pages14.txt` (the pages of both versions), `score_first.py`, `table.py`, `repeats.py` and `repeats.jsonl` (identical requests with different answers).

Counted again from the saved result files of this package, without a server (`again.py` judges the raw answers again, those of the third version with `--third`):

    python3 recompute.py tab:blindfive tab:blindfiveways tab:blindevidence app:blindfive

It runs `cert/blind-test-3/score.py`, `table.py` and `repeats.py` on the saved answers. `files.sha256` and `RESULTS.sha256` belong to the original files: a copy in which a name was replaced has another checksum. The checksums of the key, the order and the seed hold for the copies here (`cert/blind-test-3/*.sha256`; `order.json` and `seed` are in `raw/blind-test-3/maker/`).

Left out: the answers of the maker's own tests (3.6 GB), the logs of its runs, the logs of the servers, and the two ready made caches of compiled kernels, which `blind5.sh` asks for. Without them a start takes longer.

The two rivals: their verdicts, findings and times are here, their saved answers (1.4 GB) are not. So `recompute.py` counts their verdicts, but does not judge them again. `table.py` makes the first 16 columns of `table.csv`; the last four were added later, and the two columns "rests on the defect" of the rivals were read by hand. `RIVALS.sha256` holds the checksums of the originals: its `files.sha256` is `files_rivals.sha256` here, in which folder names were replaced, so this file has another checksum; `oldnew.sha256` lists the 36 results of the comparison, which are joined in `findings_rivals.jsonl`. Plan: `plan-rivals.md`. Both programs are those of the second blind test: `cert/e2/oldnew.py` with `cert/path_compare.py`, and `cert/pathmask.py`.
