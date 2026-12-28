# Second blind test: 16 real defects in vLLM 0.36.0, judged by check 1.3.2 and by eight other ways

26 December 2026. One small model (Qwen3-0.6B; Qwen3-1.7B with a drafter), 24 sealed labels: 16 defects, 8 clean copies.

## Result

**The bar was missed.** The bar was at least 11 of 16 defects found and no clean copy accused. Check 1.3.2 found **9 of 16** and accused **0 of 8** clean copies.

| Check 1.3.2 | Before the sampler | Inside the sampler | Drafter | All | Defects of 1% or more | Clean accused |
|---|---|---|---|---|---|---|
| Whole check | 4 of 4 | 2 of 6 | 3 of 6 | **9 of 16** | 8 of 12 | 0 of 8 |
| Rows alone | 4 | 2 | 3 | 9 | 8 | 0 |
| Text alone | 4 | 2 | 2 | 8 | 7 | 0 |
| Draws alone | 0 | 0 | 1 | 1 | 1 | 0 |

- One check took 55 to 68 s without a drafter and 89 to 121 s with one, plus the start of the server.
- The page names the right value for 6 of the 9, partly for 2, and wrongly for 1 (my reading).
- 30 further checks of the published code, made for the comparison of old and new, accused nothing.
- The count "1% or more" is descriptive. The bar was for all 16.

## Order of events

Plan final and committed, set sealed, labels judged, checksums of 429 verdict files committed (54303eff, 16:25:01 UTC), key opened (16:27 UTC). The key and all 429 files had their sealed checksums when I scored. The program was the frozen `kit/check.py`, sha256 62ec268a…a222. The commit that holds the set also contains another version of this file; that one was not used.

## Label by label

R = share of answers or tokens that are wrong in the named setting. T = change of the chances of the next token. The two are not comparable with each other.

| Label | Place | Defect (repair) | Size and setting | Check | Evidence | Value named | Right? |
|---|---|---|---|---|---|---|---|
| FM | before | batch chat sends fixed values instead of the server's defaults (vLLM #47597) | R 100%, values left out | **found** | rows, text | min_p, top_p, temperature, repetition penalty at batch | yes |
| MK | before | batch chat loses the default penalties (vLLM #60307) | R 100%, penalties left out | **found** | rows, text | presence and frequency penalty at batch | yes |
| WH | before | beam search drops allowed_token_ids (vLLM #47630) | R 77% of tokens | **found** | rows, text | allowed_token_ids with beam search | yes |
| XV | before | served presence and frequency penalty dropped (vLLM #50769) | R 100%, penalties left out | **found** | rows, text | both penalties | yes |
| UR | inside | old kernel drops the least likely token that must stay (vLLM #66792) | T 3.6% at T 1, min_p .1, top_p .9; 1.2 to 1.3% at the served defaults | **found** | rows, text | top_p, min_p; no cause | partly |
| TZ | inside | scores rounded to 16 bits after each step (vLLM #49033) | T 0.97% | **found** | rows, text | "the values together", single penalties | no |
| DD | inside | end token allowed one token late after min_tokens (vLLM #46243) | R 51%, chat, min_tokens 4, short answers | missed | | | |
| RQ | inside | extra stop tokens allowed inside a grammar (vLLM #49227) | R 100%, JSON schema with stop_token_ids | missed | | | |
| XE | inside | 32-bit noise, tail tokens cannot be drawn (vLLM #37798) | T 0.065% at T 1, no cuts | missed | | | |
| YC | inside | 32-bit noise near 1 (vLLM #45996) | T at most 0.065% at T 1, no cuts | missed | | | |
| OV | drafter | check of the drafts reads uninitialised memory (SGLang #12561, ported) | 15.8% of tokens not allowed, T at least that | **found** | rows, text, draws | the random draws; "nothing that was tried explains it" for most values | partly |
| TN | drafter | min_p, logit_bias, min_tokens not applied to the drafts (vLLM #31982) | T at least 16.5% at min_p .2, top_k 20 | **found** | rows, text | all three, beside others | yes |
| VS | drafter | penalties count only the first token of a round (SGLang #51788, ported) | T 6.0% at frequency_penalty .8; 5.0% at the served defaults | **found** | rows | frequency and presence penalty | yes |
| NL | drafter | draft and target share the same noise (vLLM #54282) | T 2.2% at T 1, top_k 5 | missed | | | |
| OK | drafter | bad words of two tokens read the drafts one place off (vLLM #52311) | R 79%, two-token bad_words | missed | | | |
| TV | drafter | residual computed with log(1 - x) (vLLM #46665) | T 0.0000005% | missed | | | |
| AT DV OR TI WQ, JH QF VX | clean | one comment added | 0 | not accused | | | |

## All ways on the same 24 labels

| Way | Before, of 4 | Inside, of 6 | Drafter, of 6 | All, of 16 | 1% or more, of 12 | **Clean accused, of 8** | GPU s | Starts (s) | Access it needs |
|---|---|---|---|---|---|---|---|---|---|
| **Check 1.3.2** | 4 | 2 | 3 | **9** | 8 | **0** | 1,800 | 24 (1,061) | address, declared defaults |
| Plain script as written, one run | 3 | 4 | 6 | 13 | 10 | **5** | 6,486 | 24 (1,061) | address, defaults |
| Plain script repaired, three runs | 3 | 0 | 2 | 5 | 5 | 0 | 21,120 | 24 (1,061) | address, defaults |
| After the filters: counts | 0 | 0 | 1 | 1 | 1 | 0 | 1,149 | 24 (1,000) | a start-up flag |
| After the filters: kept tokens | 4 | 5 | 4 | 13 | 10 | **2** | 702 | 24 (1,000) | a start-up flag |
| After the filters: either | 4 | 5 | 4 | 13 | 10 | **2** | 1,851 | 24 (1,000) | a start-up flag |
| Server's log | 3 | 0 | 0 | 3 | 3 | 0 | 842 | 24 (1,000) | a start-up flag, the log |
| Test in the process | 4 | 0 | 0 | 4 | 4 | 0 | 0 (235 s without GPU) | 0 | the engine's package |
| Direct call of the sampler | 0 | 2 | 0 | 2 | 1 | 0 | 353 | 0 | the engine's package, a GPU |
| Old build against new | 3 | 2 | 4 | 9 | 7 | 0 | 3,489 (and 703 s without GPU) | 48 (2,086) | a trusted build, same seeds |

No way was "not judged" on any label. Starts are counted as if each way were used alone.

**How to read the two ways with 13 finds.** This part is my reading after the key was opened; the verdicts in the table stay as they are.

- *Plain script, one run.* For 7 of its 13 finds (DD UR XE YC NL OK VS) it reports only the seed, and for TV the seed and one more value. All 5 accused clean copies also show the seed. So these 8 finds cannot be told apart from its false alarms. Its other 5 finds are those of the repaired script.
- *Kept tokens.* The clean copies DV and OR are accused by one token position of one request. WH, XE and YC are accused by the same position of the same request, so those 3 finds are most likely the same false alarm. NL and TZ also rest on one position. The other 8 (DD FM MK UR XV OV TN VS) do not.
- *Old against new.* It accuses any build that uses its random numbers differently, right or wrong. The clean copies here differ from stock only by a comment, so 0 of 8 says little about harmless changes.

### Which way sees which defect

x = accused. (x) = accused, but not separable from false alarms, or resting on one position, see above.

| Label | Check | Plain, one run | Plain, three runs | Counts | Kept tokens | Log | In the process | Direct call | Old against new |
|---|---|---|---|---|---|---|---|---|---|
| FM | x | x | x | | x | x | x | | x |
| MK | x | x | x | | x | x | x | | x |
| WH | x | | | | (x) | | x | | |
| XV | x | x | x | | x | x | x | | x |
| UR | x | (x) | | | x | | | x | |
| TZ | x | | | | (x) | | | x | |
| DD | | (x) | | | x | | | | |
| RQ | | | | | | | | | |
| XE | | (x) | | | (x) | | | | x |
| YC | | (x) | | | (x) | | | | x |
| OV | x | x | x | x | x | | | | x |
| TN | x | x | x | | x | | | | x |
| VS | x | (x) | | | x | | | | x |
| NL | | (x) | | | (x) | | | | x |
| OK | | (x) | | | | | | | |
| TV | | (x) | | | | | | | |

No way sees RQ. OK and TV are accused only in a way that also accuses clean copies.

## Why seven defects were missed

**These are explanations after the key was opened.** Nothing was run again and the program was not changed.

| Label | Reason | What the saved answers show | What an operator could do |
|---|---|---|---|
| DD | **A rule of the check drops it** | 4 equal greedy answers of one batch request, with 30 tokens done: the end token has a chance of 99.9%, and another token came. On clean copy AT, 9 greedy answers with such an end token (98.7% or more) ended there. With a repetition penalty on, the check needs 3 different contradictions of this kind; it had 1. | Ask for a short answer with a small min_tokens and no repetition penalty, and look whether answers can end exactly at the minimum. "Kept tokens" shows it. |
| RQ | **Never sent** | The check sends no JSON schema and no stop_token_ids. Its page says that structured output is not tested. | Send some requests with the schemas and stop tokens of the own service and parse the answers. |
| OK | **Never sent** | The check sends bad_words, but only words of one token. | Forbid words of two or more tokens and search the text for them. |
| NL | **Too few tokens** | Highest evidence of a group 10^0.1, needed at least 10^5; draws 10^0.0, needed 10^4. | Compare old and new build with equal seeds; or ask one setting very often. |
| XE | **Too few tokens** | Highest evidence 10^0.2 of 10^5; draws 10^0.0 of 10^4. 19,392 tokens were drawn at T 1 without a cut. Very unlikely tokens came about as often as on the clean copies (more than 14 below the best score: 14 times, clean 12 to 26). | Compare old and new build with equal seeds, then read the change of the random numbers. |
| YC | **Too few tokens** | Highest evidence 10^0.0 of 10^5; draws 10^0.7 of 10^4. 17,671 tokens at T 1 without a cut; same count 20. | As for XE. |
| TV | **Cannot be seen in answers** | The change is about 5 in a billion. Rows, text and draws cannot show it with any usable number of tokens. | Nothing needed for the answers. Only a look at the code or the compiled program shows it. |

**Rough size of "too few"** (estimate, not measured): a change of 2.2% gives at least about 0.001 units of evidence for each token, and the bar is 11.5. So NL could need up to about ten thousand tokens in one fitting setting. The check spread 7,208 sampled tokens with top_k 1 to 10 over many settings. At 0.065% the same estimate gives up to more than ten million tokens.

I found no miss that a start flag or the stack explains.

So, of the 4 missed defects of 1% or more, two were never asked for, one was set aside by a rule of the check, and one had too few tokens.

## Beside the first blind test (17 of 20)

| | First blind test | This set |
|---|---|---|
| Program | the version frozen then | 1.3.2 |
| Build | vLLM of 19 December | release 0.36.0 |
| Defects | made up for the test, about 4 after known ones | real, repaired upstream: 14 from vLLM, 2 ported from SGLang |
| Size | at least 1%, or a value lost, by construction | whatever the repair had: 12 of 16 are 1% or more |
| Bar | 10 of 20 | 11 of 16 |
| Found | **17 of 20** | **9 of 16** |
| Before the sampler | 5 of 6 | 4 of 4 |
| Inside the sampler | 10 of 10 | 2 of 6 |
| Drafter | 2 of 4 | 3 of 6 |
| Under 1% | none in the set | 1 of 4 |
| 1% or more | 17 of 20 | 8 of 12 |
| Clean accused | 0 of 4 | 0 of 8 |

- **Lost or replaced values** are found in both tests: 5 of 6 and 4 of 4. The one miss of the first blind test (later answers of a request with n) is found by 1.3.2, with the keys open.
- **Inside the sampler** the sets ask different things. In the first blind test all ten defects changed a value or draw that the check sends, by 1.7% or more, or lost the seed. Here two are 25 times smaller or more (XE, YC), one concerns structured output (RQ), and one the end of a minimum length (DD).
- **Drafter.** Both tests miss defects that only shift how often tokens come, by 1 to 3%: AE and FS there, NL here. One of this kind was found in the first blind test (MM, 2.4%). All that let forbidden tokens through were found: CB there, OV, TN and VS here.
- **Was a kind found in the first blind test missed here?** Nearest is wrong noise in the draw: found in the first blind test at 4.0% (FI), missed here at 0.065% (XE, YC). The same place, but about 60 times smaller. Structured output, bad words of several tokens and the end at min_tokens were not in the first blind test.
- The two results must not be added up: other program, other build, other choice of defects.

## Files

Verdicts: `verdicts.csv`. The key: `../../raw/blind-test-2/KEY.json`. Plan and record: `plan.md`, `run-log.md`. Answers and pages: `../../raw/blind-test-2/`. The changes that put the defects back: `../../cert/blind-test-2-patches/`. Logs of the servers are left out, so the way "server's log" rests on its saved lines (`log/lines.gz`).
