# Outcome: dynamo-1213 (both passes, 27 December 2026)

| no. | endpoint | value | outcome | test | chance | control |
|---|---|---|---|---|---|---|
| 1 | /v1/responses | temperature | **false** | 400 answers at 0.01 and 1.8, with (a) and (b), against what the value, the served 0.6 and 1 would give | if temperature were ignored: 1e-22 or less in each of the four sets | same requests with temperature left out (24 different answers against 2), and at chat |
| 2 | /v1/responses | top_p | **false** | 400 answers at 0.0001, 0.6 and 1, with (a) and (b), against the served 0.95 and 1 | if top_p were ignored: 1e-36 or less in each set | same requests with top_p 1 (76 different answers against 2 and 10), and at chat |
| 3 | /v1/chat/completions | min_p | **true** (cuts too much, not ignored) | never a token other than the top one in 200 answers; again in 100 with top_p and top_k written out (3B) | 3.6e-46 on the step after " wants" alone, 1.9e-74 on all steps; 3B 1.4e-37 | same request on vLLM 0.36.0 passes (3A): 61 such tokens, 65.9 expected |
| 4 | /v1/completions | min_p | **true** (cuts too much, not ignored) | the same count, 100 answers (4A) and 100 to the colour prompt (4C) | 4A 1.4e-37; 4C 5.1e-8; limit 5e-7 each | same request on vLLM 0.36.0 passes (4D): 61 such tokens, 65.9 expected |

All numbers: `python3 -I dynamo-1213-settle.py` (first pass) and `python3 -I dynamo-1213-settle2.py` (second pass). The first pass as it stood, with 3 and 4 open, is kept in `dynamo-1213-outcome-first-pass.md`. The text on 3 and 4 below is from that pass; the second pass comes after it.

**How.** The 20 log-probabilities reported at the chat endpoint give the exact chance of the next token for 36 beginnings of the same answer. Both endpoints count 18 prompt tokens for it. The tests are written at the top of the script. I had already seen the tables of the case and a first fit when I wrote them, so for this pass they were not fixed blind. The tests for the further requests are fixed before sending.

**1, temperature.** At 0.01 all 100 answers follow the top token, with (a) and with (b), up to a tie at the 24th token (" I" or " First") that the chat endpoint shows too. At 1.8 the draws fit 1.8 and not 0.6 or 1. So temperature is applied.
What is not as asked is request 9 (temperature 1.8, all others written as off), and the reason is another value: **top_k -1**. The answers there fit top_k 20, the value the model sets. No first token of 100 lies outside the top 20; at chat 41 of 100 do. The chance of that split if both endpoints were alike is in the last line of the script. top_k is not among the accusations, so it has no outcome here. It could well be why temperature looks wrong with (b), but that is my inference.

**2, top_p.** 0.0001 gives only the top token, with (a) and with (b). 0.6 never leaves its kept set. 1 gives tokens that the served 0.95 rules out, so the written value replaces the served one.
One remark: at 0.6 the top token comes a little too often, at both endpoints (quantile 0.9945 and, at chat, 0.998, outside my 99% band). After " wants" the top token has 0.593, just under 0.6, so small movements of the scores can drop the second token. That is an inference. It does not touch the 200 answers at 0.0001.

**3, min_p at chat.** After "the user wants" the server reports " me" 0.59 and " a" 0.41. min_p 0.05 must keep both, and top_p 0.95 as well. The server gave " me" 200 times of 200. With min_p left out, or with top_p written as 1, it draws " a" as it should. So min_p is not ignored: together with the served top_p it cuts far too much.
Request 22 changes top_p, not the way min_p is written or the endpoint or the server. Read strictly, that is not the control of rule 2, so I ask for one.

**4, min_p at completions.** " white" has 0.056 of the top chance and must stay. It never came, though it came 11 times in 200 with top_p written as 1. This points the same way as 3 but does not reach the limit. The request makes only one token, so it says nothing about later ones.

**Further requests:** `dynamo-1213-more-requests.json`, 400 for accusation 3 and 400 for accusation 4, with their tests.

**Seen by accident.** A list of the project's earlier findings, one line each, was shown to me before I started; I did not open the findings. It has a remark that vLLM 0.35 had a defect with min_p and top_p together. That is prior knowledge for 3 and 4. The numbers above use the answers only, but my choice of the control server (not vLLM 0.35.0) was made knowing it. It says nothing that I noticed about temperature, top_p or top_k at /v1/responses.

## Second pass: the 800 further answers

The tests are those fixed in `dynamo-1213-more-requests.json` before sending. All bodies and seeds are as I wrote them, all 800 have status 200, and the written-out prompt counts 18 tokens as at chat. The control server was vLLM 0.36.0, not the 0.34.0 I named first; my request allowed any server that is not vLLM 0.35.0. That it is "known to work" is the sender's word; what I use is that its answers pass here.

| id | server, endpoint | min_p and others | tokens other than the top one: seen / expected | chance of so few |
|---|---|---|---|---|
| 3A | vLLM 0.36.0, chat | 0.05, as the model sets | 61 / 65.9 | 0.26 |
| 3B | accused, chat | 0.05, top_p 0.95 and top_k 20 written | 0 / 70.4 | 1.4e-37 |
| 3C | accused, chat | 0.5, top_p 1 | 41 / 40.7 | 0.56 |
| 3D | accused, chat | 0, as the model sets | 61 / 65.9 | 0.26 |
| 4A | accused, completions | 0.05, as the model sets | 0 / 70.4 | 1.4e-37 |
| 4B | accused, completions | 0.05, top_p 1 | 61 / 65.9 | 0.26 |
| 4C | accused, completions, colours | 0.05, as the model sets | 219 / 282.4 | 5.1e-8 |
| 4D | vLLM 0.36.0, completions | 0.05, as the model sets | 61 / 65.9 | 0.26 |

No token fell outside the kept set in any of the eight. The expected number depends on the path the answers took, so it differs between rows.

**What the fault is.** min_p is not left out: with top_p 1 it works at chat (3C; if it were missing, the chance of these answers is 4.5e-16). With min_p 0 the served top_p works (3D). Only min_p and a top_p below 1 together go wrong, at both endpoints, and then tokens are cut that both values keep. So "min_p is not applied as sent" is true; "min_p is ignored" would be wrong.

**Counting.** 3 and 4 look like one cause (same condition, same effect). By point 6 that is one finding, seen at two endpoints. That the cause is the same is my inference from the answers.

**Documentation and source: not read.** Point 6 is for values that a server seems to ignore, and this one is not ignored.
