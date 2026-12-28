# Real defects outside the sampler, put back (path test, 25 December 2026)

Logs: `56966712.txt` and `1c80dfbe.txt` (the check on the untouched build), `dfeed0c6.txt` (the labelled run, once). Before them, the builder's own requests showed each of the six defects (runs 63f9de86 and f15955f9).

## What was put back
Build: vLLM 28813522cd, 19 December 2026. Labels were drawn at random. The key (sha256 df6efc75cbb1c550fee1e1a1ad21fbe150506b22e31e93b319fe42fc2893a654, recorded before any run) was opened after the verdicts below were written.

| Label | Group | What | Endpoint | Value | How |
|---|---|---|---|---|---|
| M | 1 | census 21, pull request 50769 | completions, chat, batch chat, Responses | presence and frequency penalty of the server's default | the two keys are hidden from the server's defaults |
| U | 1 | census 11, 47597 | batch chat | temperature 0.7, top_p 1, min_p 0, repetition 1 instead of the server's defaults | the four defaults of the endpoint are filled in for what the client left out |
| V | 1 | census 24, 60307 | batch chat | presence and frequency penalty 0 | as U |
| W | 1 | census 27, 47630 | beam search, completions and chat | allowed_token_ids | the list is not handed on; offline beam search is not touched |
| K | 1 | clean | | | the same functions rebuild their data with the same content |
| X | 2 | census 9, 47066 | any, temperature above 0, DFlash drafter with probabilistic drafts | how often tokens of one request come | a port in Python: padded rows point to request slot 0 instead of -1. It needs the graph sizes 1, 2, 4, 8 and all 8 slots busy, with some requests ending earlier |
| N | 2 | clean | | | the same fill with -1 |
| Q | 3 | census 29, 62426 | completions, chat, Responses of the Rust frontend | presence and frequency penalty of the server's default | an equivalent change: the frontend is a compiled binary, so the two keys are taken out of the defaults that it gets at its start |
| Z | 3 | clean | | | the same defaults in another order |

No label changes a function that a direct call of the sampler would test. Not put back, of the 11 vLLM defects of the census that such a call misses: 1, 17, 22, 23 (the older model runner is gone from this build) and 28 (its kernel was replaced).

Group 1 and 3: Qwen3-0.6B with the server's defaults temperature 0.9, top_p 0.85, top_k 40, min_p 0.04, presence 0.6, frequency 0.4, repetition 1.15. Group 2: Qwen3-8B with a DFlash drafter, 8 requests at a time.

## Marks, fixed before the run
1. At least 6 defects show themselves in the builder's own request: met, 6 of 6.
2. At least 5 of them accused, with the right endpoint, kind of value or neighbour: met, 5.
3. No clean label accused: met, 0 of 3.
4. At least 3 of the accused ones not visible in the server's log: NOT met. It was 1 (W), or 2 if the frontend without a log counts (Q).

Fixed before the labelled run: findings about thinking_token_budget with the Rust frontend are set aside for all labels of group 3, because the untouched build has this defect (vLLM issue 70098, opened 26 November 2026).

## Verdicts, written before the key was opened

| Label | Groups of requests accused | Again when repeated | Server log | Sampled comparison with the untouched build: groups that differ | Greedy comparison: groups that differ |
|---|---|---|---|---|---|
| K | 0 of 107 | | agrees | 0 of 76 | 24 of 31 |
| M | 8 of 107 | 5 | disagrees | 1 of 76 | 23 of 31 |
| U | 8 of 107 | 8 | disagrees | 5 of 76 | 25 of 31 |
| V | 2 of 107 | 1 | disagrees | 0 of 76 | 25 of 31 |
| W | 2 of 107 | 2 | agrees (does not show the list) | 0 of 76 | 25 of 31; all beam answers with a list differ |
| N | 0 of 92 | | agrees | 0 of 63 | 14 of 29 |
| X | 0 of 92 (highest evidence 10^3.9, bar 10^5) | | agrees | 0 of 63 | 11 of 29 |
| Q | 8 of 104, besides the budget | 7 | none written | 1 of 75 | 18 of 29 |
| Z | 0 of 104, besides the budget | | none written | 0 of 75 | 16 of 29 |

## How the check was written
The program is `pathcheck.py` (626 lines), which imports `answercheck.py`. Its writer did not see the defects, the labels' content or the key. The notes of the project were in the writer's context, and name some known defects in one line each. The grid of the check was planned by somebody who knew the census. The check was tuned on 24 faulty variants of its own, on a made-up server: 72 of 72 faulty runs caught, 0 of 200 correct runs accused; five variants were missed before the plan was improved. After the first run on the untouched build, the bar was raised from 1,000 to 100,000 to 1 per group, repeats were added, and the probe for min_tokens was repaired. No change after the labelled run.

## The other methods, made again with the key open
Printed results: `path_rivals.txt`. The comparison columns of the table above are the first version (each group alone, not pooled) and are replaced by this one.

| Method | M | U | V | W | Q | X | Clean labels accused |
|---|---|---|---|---|---|---|---|
| Rows (blind, above) | yes | yes | yes | yes | yes | no | 0 of 3 |
| In process, from the request to SamplingParams: 90 requests, 74 lines of Python, no server, 9 s | yes | yes | yes | yes | no | no | 0 of 3 |
| Comparison with the untouched build, pooled, at most 1 in 1,000 per label | yes | yes | no | open | yes | no | 0 of 3, sampled answers only |

- The rule of the comparison was fixed before it was computed for any faulty label, on the untouched build and the clean labels only. Its author knew the key and the first results. The author of the in-process test knew the key, too.
- W, comparison: of 8 beam requests with 3 beams, 4 could be paired. All 4 differ in the first tenth, against 0 of 24 on clean labels; p 0.0095 after correction, the bar is 0.0005. The others have no partner because the check had asked again after it accused W, which changed the numbers of the later requests.
- The comparison names endpoints and "more repeated tokens", not the lost value.
- Not tested: how often the comparison accuses wrongly on greedy, beam and seeded answers. The clean labels are its yardstick there.
- The in-process test also runs unchanged on vLLM 0.33.0, 0.34.0 and 0.35.0 (88, 89, 89 requests, nothing wrong).
