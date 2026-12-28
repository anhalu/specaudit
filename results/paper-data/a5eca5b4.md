# HOLD: something is new, 2 known. vllm 0.35.0, model Qwen3-0.6B, compared with vllm 0.26.0

**New, not in vllm 0.26.0:**

- min_p together with top_p loses the last allowed token. Affected: requests with min_p and top_p and top_k in one batch of more than 64 rows with a greedy or seeded request. Seen in ordinary traffic with temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 (beside greedy requests, more than 64 rows); 7 settings beside a cut (beside greedy requests, more than 64 rows). The old result has a defect of this kind too, but no single value explains both results.

**Known, the same in both:**

- min_p together with top_p loses the last allowed token. Affected: requests with min_p and top_p and top_k in one batch of up to 64 rows with a greedy or seeded request. Seen in 6 settings beside a cut (beside greedy requests, up to 64 rows).
- min_p together with top_p loses the last allowed token. Affected: requests with min_p and top_p, without top_k, in one batch of more than 64 rows with a greedy or seeded request. Seen in 7 settings beside a cut (beside greedy requests, more than 64 rows).

**Gone, only in vllm 0.26.0:**

- top_p lets forbidden tokens through. Affected: requests with top_p alone and in one batch of more than 64 rows with a greedy or seeded request. Seen in ordinary traffic with temperature 0.7, top_p 0.8, top_k 20; ordinary traffic with temperature 0.7, top_p 0.95, min_p 0.05, top_k 40; ordinary traffic with temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 (beside greedy requests, more than 64 rows). Not seen in ordinary traffic with temperature 1, top_p 0.95.
- min_p lets forbidden tokens through. Affected: requests with min_p. Seen in ordinary traffic with temperature 0.7, top_p 0.95, min_p 0.05, top_k 40; 3 settings beside a cut; 3 settings beside a cut (beside greedy requests, up to 64 rows); 3 settings beside a cut (beside greedy requests, more than 64 rows).
- min_p drops allowed tokens. Affected: requests with min_p. Seen in 2 settings beside a cut; 2 settings beside a cut (beside greedy requests, up to 64 rows); 2 settings beside a cut (beside greedy requests, more than 64 rows).
- min_p together with top_p loses the last allowed token. Affected: requests with min_p and top_p, without top_k, in one batch of up to 64 rows with a greedy or seeded request. Seen in 6 settings beside a cut (beside greedy requests, up to 64 rows).
- presence or frequency penalty is applied wrongly. Affected: requests with presence_penalty or frequency_penalty. Seen in greedy requests with penalties.

A defect that touches few requests can be missed by one run. Before you blame the new version, run the check on the old server once more.

Every token was judged against the log-probabilities that the server itself returned for the same step.

| Part | Checked | Wrong |
|---|---|---|
| Ordinary traffic: temperature 0.7, top_p 0.8, top_k 20 | 30,000 tokens in 150 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 1, top_p 0.95 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic beside greedy requests, more than 64 rows: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 | 29,800 tokens in 149 answers | no forbidden token; **values do not fit** |
| Requests beside a cut | 64 settings, 64 answers each | 0 settings |
| The same beside greedy requests, up to 64 rows | 64 settings, 56 answers each (with 4 greedy requests this stays below 64 rows) | 6 settings |
| The same beside greedy requests, more than 64 rows | 64 settings, 64 answers each | 14 settings |
| Presence and frequency penalty, greedy | 64 answers | 0 answers |

Not judged: 444 ordinary tokens too close to a cut; 3 settings beside a cut whose scores moved too far between two requests (1 alone, 1 up to 64 rows, 1 above). Time: 53 s.

## Which values did the server apply?

The row gives the chance of every token under every value. A value is ruled out when the others explain the returned tokens 1,000 times better; for a right server this happens at most once in 1,000 checks of one kind of traffic.

- temperature 0.7, top_p 0.8, top_k 20: the values you sent fit.
  - top_p: you sent 0.8; the answers allow 0.8 to 0.8016 (0.7992 and 0.804 are ruled out)
  - top_k: you sent 20; the answers allow only 20 (19 is ruled out)
  - temperature: you sent 0.7; the answers allow 0.6986 to 0.7035 (0.6965 and 0.707 are ruled out)
- temperature 1, top_p 0.95: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.95 to 0.9509 (0.949 and 0.9519 are ruled out)
  - temperature: you sent 1; the answers allow 0.999 to 1.01 (0.998 and 1.02 are ruled out)
- temperature 0.7, top_p 0.95, min_p 0.05, top_k 40: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.95 to 0.9509 (0.949 and 0.9519 are ruled out)
  - min_p: you sent 0.05; the answers allow 0.049 to 0.0525 (0.0475 and 0.055 are ruled out)
  - temperature: you sent 0.7; the answers allow 0.6986 to 0.707 (0.6965 and 0.714 are ruled out)
  - top_k: 40 cannot be measured, a row shows only 20 scores
- temperature 0.7, top_p 0.95, min_p 0.05, top_k 40, beside greedy requests, more than 64 rows: **ruled out: the answers do not fit the values you sent. They allow only this defect: the last allowed token is lost, in 50% of the steps where top_p drops nothing**.
  - top_k: 40 cannot be measured, a row shows only 20 scores

## min-p together with top-p and top-k (beside greedy requests, up to 64 rows): an allowed token never comes back

6 of 8 settings. Example: token 646 is allowed and should come in about 30% of the answers. It never came in 56 tries.

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 702 | -2.4088 | 1.000000 |  |
| 4278 | -2.4088 | 1.000000 |  |
| 646 | -2.5338 | 0.855345 | **never returned** |
| 3171 | -2.9088 | 0.535261 |  |
| 37102 | -3.1588 | 0.391606 |  |
| 1558 | -3.1588 | 0.391606 |  |

Repeat it alone (with a seed, vLLM uses the same kernels as beside greedy requests):

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"model": "Qwen3-0.6B", "prompt": "Jordan plays video games for 2 hours every day. He also has a part-time job where he earns $10 an hour. How much money would Jordan earn in one week if he", "n": 56, "max_tokens": 1, "ignore_eos": true, "logprobs": 20, "return_tokens_as_token_ids": true, "repetition_penalty": 1.0, "temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.5787555986124843, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 1}' \
  | python3 -c "import json, sys, collections; a = json.load(sys.stdin); print(collections.Counter(c['logprobs']['tokens'][-1] for c in a['choices']).most_common())"
```

## min-p together with top-p (beside greedy requests, more than 64 rows): an allowed token never comes back

7 of 8 settings. Example: token 15 is allowed and should come in about 35% of the answers. It never came in 64 tries.

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 1051 | -0.6484 | 1.000000 |  |
| 15 | -1.2734 | 0.535261 | **never returned** |
| 20 | -3.1484 | 0.082085 |  |
| 19 | -3.2734 | 0.072440 |  |
| 23 | -4.0859 | 0.032145 |  |
| 803 | -4.3359 | 0.025035 |  |

Repeat it alone (with a seed, vLLM uses the same kernels as beside greedy requests; some of the 256 copies may still land in a batch of up to 64 rows):

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"model": "Qwen3-0.6B", "prompt": "John collects peaches for 3 hours. He can collect 2", "n": 256, "max_tokens": 1, "ignore_eos": true, "logprobs": 20, "return_tokens_as_token_ids": true, "repetition_penalty": 1.0, "temperature": 1.0, "top_p": 0.95, "top_k": -1, "min_p": 0.20961139964491046, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 1}' \
  | python3 -c "import json, sys, collections; a = json.load(sys.stdin); print(collections.Counter(c['logprobs']['tokens'][-1] for c in a['choices']).most_common())"
```

## min-p together with top-p and top-k (beside greedy requests, more than 64 rows): an allowed token never comes back

7 of 8 settings; 6 of them are already shown above. Example: token 323 is allowed and should come in about 46% of the answers. It never came in 64 tries.

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 11060 | -0.9363 | 1.000000 |  |
| 323 | -1.0613 | 0.855345 | **never returned** |
| 2783 | -2.1863 | 0.209611 |  |
| 2790 | -3.0613 | 0.070211 |  |
| 6757 | -3.4363 | 0.043937 |  |
| 3349 | -4.4363 | 0.012588 |  |

Repeat it alone (with a seed, vLLM uses the same kernels as beside greedy requests; some of the 256 copies may still land in a batch of up to 64 rows):

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"model": "Qwen3-0.6B", "prompt": "Rory orders 2 subs for $7.50 each, 2 bags of chips for $1.50 each and 2 cookies for $1.00 each for delivery. There\u2019s a 20% delivery fee added at check out and she wants to add a $5.00 tip. What will her delivery", "n": 256, "max_tokens": 1, "ignore_eos": true, "logprobs": 20, "return_tokens_as_token_ids": true, "repetition_penalty": 1.0, "temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.4234266412852628, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 1}' \
  | python3 -c "import json, sys, collections; a = json.load(sys.stdin); print(collections.Counter(c['logprobs']['tokens'][-1] for c in a['choices']).most_common())"
```

## Not checked

Whether the log-probabilities themselves are right (weights, attention, cache, quantization), seeds, how often each allowed token comes, repetition penalty, stop rules, tools and structured output.
