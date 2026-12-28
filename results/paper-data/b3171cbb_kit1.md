# WRONG: vllm 0.35.0, model Qwen3-0.6B

**What is wrong:**

- the values you sent are ruled out, without a forbidden token. Affected: requests with temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 in one batch of more than 64 rows with a greedy request. Seen in ordinary traffic with temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 (beside greedy requests, more than 64 rows). What could explain it: the last allowed token is lost, in 50% of the steps where top_p drops nothing; or the filter itself is wrong.
- top_p lets forbidden tokens through. Affected: requests with top_p in one batch of more than 64 rows with a greedy request. Seen in ordinary traffic with temperature 0.2, top_p 0.8 (34 tokens; beside greedy requests, more than 64 rows).
- min_p together with top_p loses the last allowed token. Affected: requests with min_p and top_p and top_k in one batch with a greedy request. Seen in 7 settings beside a cut (beside greedy requests, up to 64 rows); 7 settings beside a cut (beside greedy requests, more than 64 rows).
- min_p together with top_p loses the last allowed token. Affected: requests with min_p and top_p, without top_k, in one batch of more than 64 rows with a greedy request. Seen in 8 settings beside a cut (beside greedy requests, more than 64 rows).

Every token was judged against the log-probabilities that the server itself returned for the same step.

| Part | Checked | Wrong |
|---|---|---|
| Ordinary traffic: temperature 0.7, top_p 0.8, top_k 20 | 30,000 tokens in 150 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 1, top_p 0.95 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 0.2, top_p 0.8 | 30,000 tokens in 150 answers | no forbidden token; values fit |
| Ordinary traffic beside greedy requests, more than 64 rows: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 | 29,800 tokens in 149 answers | no forbidden token; **values ruled out** |
| Ordinary traffic beside greedy requests, more than 64 rows: temperature 0.2, top_p 0.8 | 30,000 tokens in 150 answers | 34 forbidden tokens in 26 answers; **values ruled out** |
| Requests beside a cut | 64 settings, 64 answers each | 0 settings |
| The same beside greedy requests, up to 64 rows | 64 settings, 56 answers each (with 4 greedy requests this stays below 64 rows) | 7 settings |
| The same beside greedy requests, more than 64 rows | 64 settings, 64 answers each | 15 settings |
| Presence and frequency penalty, greedy | 64 answers | 0 answers |

Not judged: 544 ordinary tokens too close to a cut; 0 settings beside a cut whose scores moved too far between two requests (0 alone, 0 up to 64 rows, 0 above). Time: 80 s.

## Which values did the server apply?

The row gives the chance of every token under every value. A value is ruled out when the others explain the returned tokens 1,000 times better; for a right server this happens at most once in 1,000 checks of one kind of traffic.

- temperature 0.7, top_p 0.8, top_k 20: the values you sent fit.
  - top_p: you sent 0.8; the answers allow 0.8 to 0.8016 (0.7992 and 0.804 are ruled out)
  - top_k: you sent 20; the answers allow 19 to 20 (18 is ruled out)
  - temperature: you sent 0.7; the answers allow 0.7 to 0.7035 (0.6993 and 0.707 are ruled out)
- temperature 1, top_p 0.95: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.95 to 0.9509 (0.949 and 0.9519 are ruled out)
  - temperature: you sent 1; the answers allow 0.999 to 1.02 (0.998 and 1.05 are ruled out)
- temperature 0.7, top_p 0.95, min_p 0.05, top_k 40: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.95 to 0.9509 (0.949 and 0.9519 are ruled out)
  - min_p: you sent 0.05; the answers allow 0.049 to 0.0525 (0.0475 and 0.055 are ruled out)
  - temperature: you sent 0.7; the answers allow 0.6986 to 0.707 (0.6965 and 0.714 are ruled out)
  - top_k: 40 cannot be measured, a row shows only 20 scores
- temperature 0.2, top_p 0.8: the values you sent fit.
  - top_p: you sent 0.8; the answers allow 0.796 to 0.808 (0.792 and 0.816 are ruled out)
  - temperature: you sent 0.2; the answers allow 0.198 to 0.204 (0.196 and 0.21 are ruled out)
- temperature 0.7, top_p 0.95, min_p 0.05, top_k 40, beside greedy requests, more than 64 rows: **the values you sent are ruled out**; what could explain it: the last allowed token is lost, in 50% of the steps where top_p drops nothing; or the filter itself is wrong.
  - top_k: 40 cannot be measured, a row shows only 20 scores
- temperature 0.2, top_p 0.8, beside greedy requests, more than 64 rows: **the values you sent are ruled out, and no value fits: the filter itself is wrong**.

## Ordinary traffic returned forbidden tokens (beside greedy requests, more than 64 rows)

Parameters: temperature 0.2, top_p 0.8. Example: prompt 3, output token 18. **top_p = 0.8, but the better tokens already hold 0.939397 of the probability.**

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 5555 | -1.3489 | 1.000000 |  |
| 3039 | -1.5989 | 0.286505 |  |
| 2849 | -1.8489 | 0.082085 | **returned** |
| 4115 | -2.8489 | 0.000553 |  |
| 20044 | -2.9739 | 0.000296 |  |
| 274 | -3.3489 | 0.000045 |  |

## min-p together with top-p and top-k (beside greedy requests, up to 64 rows): an allowed token comes too rarely or never

7 of 8 settings. Example: token 1657 is allowed. It came 0 times in 56 tries, about 16 were due.

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 1753 | -0.3528 | 1.000000 |  |
| 1657 | -1.2278 | 0.416862 | **came 0 times** |
| 1558 | -6.6028 | 0.001930 |  |
| 374 | -7.2278 | 0.001033 |  |
| 653 | -7.4778 | 0.000805 |  |
| 646 | -7.7903 | 0.000589 |  |

Repeat it:

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"model": "Qwen3-0.6B", "prompt": "David and Dasha went to the carnival, where there are 9 rides. Each ride costs 2 ride tickets at $2 per ticket. You can also buy a ride bracelet for $30 which gives you 9 rides. If David buys a ride bracelet and Dasha buys tickets, and they ride all 9 rides, how", "n": 56, "max_tokens": 1, "ignore_eos": true, "logprobs": 20, "return_tokens_as_token_ids": true, "repetition_penalty": 1.0, "temperature": 1.0, "top_p": 0.95, "top_k": 40, "min_p": 0.02836781475885953, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 1}' \
  | python3 -c "import json, sys, collections; a = json.load(sys.stdin); print(collections.Counter(c['logprobs']['tokens'][-1] for c in a['choices']).most_common())"
```

We sent this once: token 1657 should come about 16 times in 56 answers; it came 0 times.

## min-p together with top-p (beside greedy requests, more than 64 rows): an allowed token comes too rarely or never

8 of 8 settings. Example: token 279 is allowed. It came 0 times in 64 tries, about 26 were due.

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 264 | -1.5161 | 1.000000 |  |
| 279 | -1.7661 | 0.699673 | **came 0 times** |
| 1059 | -2.8286 | 0.153355 |  |
| 5257 | -3.0161 | 0.117319 |  |
| 3807 | -3.0161 | 0.117319 |  |
| 5248 | -3.2661 | 0.082085 |  |

Repeat it:

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"model": "Qwen3-0.6B", "prompt": "Meredith is a freelance blogger who writes about health topics and submits to", "n": 256, "max_tokens": 1, "ignore_eos": true, "logprobs": 20, "return_tokens_as_token_ids": true, "repetition_penalty": 1.0, "temperature": 0.7, "top_p": 0.95, "top_k": -1, "min_p": 0.32756410135832503, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 1}' \
  | python3 -c "import json, sys, collections; a = json.load(sys.stdin); print(collections.Counter(c['logprobs']['tokens'][-1] for c in a['choices']).most_common())"
```

We sent this once: token 279 should come about 105 times in 256 answers; it came 0 times.

## min-p together with top-p and top-k (beside greedy requests, more than 64 rows): an allowed token comes too rarely or never

7 of 8 settings; all of them are already shown above.

## Not checked

Whether the log-probabilities themselves are right (weights, attention, cache, quantization), seeds, how often each allowed token comes, repetition penalty, stop rules, tools and structured output.
