# Outcome: the eight later Dynamo builds (27 December 2026)

ai-dynamo 1.9.0.dev202612DD, engine vLLM 0.35.0 in all eight; versions and start lines in `dynamo-later-builds-starts.md`.

| build | temperature, /v1/responses | top_p, /v1/responses | min_p, /v1/chat/completions | min_p, /v1/completions |
|---|---|---|---|---|
| 14 December | **false** | **false** (fit remark) | **true** | **open** |
| 16 December | **false** | **false** (fit remark) | **true** | **open** |
| 17 December | **false** | **false** | **true** | **open** |
| 19 December | **false** | **false** | **true** | **open** |
| 20 December | **false** | **false** | **true** | **open** |
| 21 December | **false** | **false** | **true** | **open** |
| 22 December | **false** | **false** | **true** | **open** |
| 23 December | **false** | **false** | **true** | **open** |

"True" for min_p means, as on 13 December: applied wrongly together with a top_p below 1 (it cuts too much), not ignored.

**Material.** Each build was judged on its own 3,000 answers (`dynamo-12DD-answers.json.gz`). The requests are the same as on 13 December, all answers have status 200, and no raw answer occurs twice or in the file of 13 December. `dynamo-1213-settle.py` ran unchanged (sha256 5c931b2c...) on each build and did not fail; its output is `dynamo-later-settle-output.txt`. `dynamo-1213-settle2.py` could not be run: the further requests were not sent to these builds.

## Numbers, the same in each build unless said

| accusation | chance | limit |
|---|---|---|
| temperature: 200 answers at 0.01, if it were ignored | 1e-22.8 with (a), 1e-23.9 with (b), at most | 1e-6 |
| top_p: 200 answers at 0.0001, if it were ignored | 1e-77.1 with (a), 1e-36.9 with (b), at most | 1e-6 |
| min_p at chat: 0 tokens other than the top one in 200 answers, if 0.05 were applied | 1.9e-74 on all steps, 3.6e-46 on the step after " wants" alone | 1e-6 |
| min_p at completions: no " white" in 200, if 0.05 were applied | 7.1e-5 | 1e-6, **not reached** |

**temperature, false.** At 0.01 all answers follow the top token; at 1.8 the draws fit 1.8 (fit inside the middle 99% in every build, lowest 0.01 on 19 December) and are impossible or below 1e-200 at 0.6 and 1.

**top_p, false.** Rule 3 is met by the 200 answers at 0.0001 alone; with top_p 1 the same request gives 66 to 83 different answers instead of 2.

**min_p at chat, true.** Within each build the same request passes with top_p 1 and with min_p left out (133 other tokens each). The control of rule 2 is my request 3A: the identical body on vLLM 0.36.0, which passes. It shows that the request is sound and does not depend on the accused build, so I use it for all eight. If you want that control sent again for each build, these eight become open.

**min_p at completions, open.** On 13 December this was settled only by the further requests. The one-token request cannot reach the limit with 200 answers.

## Where builds differ

- **min_p and its controls: not at all.** All eight give the same counts as 13 December, token by token. These requests carry fixed seeds and the engine is the same version. So the eight are not independent pieces of evidence, and their chances must not be multiplied.
- **top_p 0.6: the fit test fails on 14 December (1.000) and 16 December (0.998);** the band ends at 0.995. The other six lie inside (0.233 to 0.983). All of the excess is at one step: after " wants" the top token " me" has 0.593, just under 0.6. It came 79 times of 100 on 14 December (chance 2.4e-5), 75 on 16 December, 56 to 70 in the others. All other steps are as expected. The chat endpoint shows the same, up to 79.
  Over the eight builds together it is 547 of 800 at Responses (chance 6.4e-8) and 564 of 800 at chat (2.8e-11), so this is a real deviation, not luck. I take it for small movements of the scores that push " me" over 0.6, so that " a" is dropped; that is an inference, not tested. An ignored top_p would do the opposite: more other tokens. It does not change the outcome, but "top_p 0.6 is exactly as asked" is not shown.
- **Steps outside the kept set at 1.8, /v1/responses:** 1 on 16, 17 and 23 December, 2 on 19 and 20, 0 on 14, 21 and 22. Looked at one by one (`dynamo-later-look.py`, not a test): on 23 December my splitting of the text is at fault (" towrite"). On 19 December one is at the edge of top_p (0.9503 against 0.95). The other five are first tokens; four of them show no text and fit an invisible special token, which is in the list. One, on 16 December, begins with a word that is not in the list, whose last two places are tied. I cannot explain that one for certain. None of them bears on temperature.
- **Not accused here:** top_k -1 at Responses looks ignored in all eight as on 13 December (0 to 2 first tokens outside the top 20 of 100, against 43 to 46 at chat; at most 9.7e-15).

## What would settle the open ones

Request 4A of `dynamo-1213-more-requests.json` to each of the eight builds: 100 requests each, 800 in all. An applying server gives only top tokens there with a chance of 1.4e-37. The control 4D is already there. The limit stays 5e-7, as fixed before.

## What I had seen before

I settled 13 December, so I knew what to expect. I had also read `dynamo-1213-later-builds.md`, which holds the sender's own reading of these counts, before I had the raw answers. The list of earlier findings named in `dynamo-1213-outcome.md` was shown to me again. The numbers come from the frozen script alone.
