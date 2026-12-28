# WRONG: vllm 0.29.0, model Qwen3-0.6B

**What is wrong:**

- the values you sent are ruled out, without a forbidden token. Affected: requests with temperature 0.7, top_p 0.95, min_p 0.05, top_k 40, in a batch of more than 64 rows in which any request has a seed (a greedy request can have the same effect). Seen in ordinary traffic with temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 (with a seed, more than 64 rows). What could explain it: the last allowed token is lost, in 99% of the steps where top_p drops nothing; or the filter itself is wrong.
- top_p lets forbidden tokens through. Affected: requests with top_p, in a batch of more than 64 rows in which any request has a seed (a greedy request can have the same effect). Seen in ordinary traffic with temperature 0.2, top_p 0.8 (410 tokens; with a seed, more than 64 rows).
- min_p together with top_p loses the last allowed token. Affected: requests with min_p and top_p, with or without top_k, in a batch in which any request has a seed (a greedy request can have the same effect). Seen in 8 settings beside a cut (with a seed, up to 64 rows); 8 settings beside a cut (with a seed, more than 64 rows); 7 settings beside a cut (with a seed, up to 64 rows); 7 settings beside a cut (with a seed, more than 64 rows).

Every token was judged against the log-probabilities that the server itself returned for the same step.

| Part | Checked | Wrong |
|---|---|---|
| Ordinary traffic: temperature 0.7, top_p 0.8, top_k 20 | 30,000 tokens in 150 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 1, top_p 0.95 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 0.2, top_p 0.8 | 30,000 tokens in 150 answers | no forbidden token; values fit |
| Ordinary traffic with a seed, more than 64 rows: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 | 29,800 tokens in 149 answers | no forbidden token; **values ruled out** |
| Ordinary traffic with a seed, more than 64 rows: temperature 0.2, top_p 0.8 | 57,344 tokens in 448 answers x 128 | 410 forbidden tokens in 410 answers; **values ruled out** |
| Requests beside a cut | 64 settings, 64 answers each | 0 settings |
| Requests beside a cut, with a seed, up to 64 rows | 64 settings, 56 answers each | 15 settings |
| Requests beside a cut, with a seed, more than 64 rows | 64 settings, 160 answers each | 15 settings |
| Presence and frequency penalty, greedy | 64 answers | 0 answers |

Batch size, from the server's own counters (a step counts one token for each row, and also the tokens of new prompts):

- ordinary traffic with a seed, more than 64 rows: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40: 201 engine steps, 200 with more than 64 tokens; 148.3 rows a step on average
- ordinary traffic with a seed, more than 64 rows: temperature 0.2, top_p 0.8: 138 engine steps, 109 with more than 64 tokens; 415.5 rows a step on average
- requests beside a cut, with a seed, up to 64 rows: 128 engine steps, 67 with more than 64 tokens; 28.0 rows a step on average
- requests beside a cut, with a seed, more than 64 rows: 128 engine steps, 66 with more than 64 tokens; 80.0 rows a step on average

Not judged: 665 ordinary tokens too close to a cut; 18 settings beside a cut whose scores moved too far between two requests. Time: 78 s.

## Which values did the server apply?

The row gives the chance of every token under every value. A value is ruled out when the others explain the returned tokens 1,000 times better; for a right server this happens at most once in 1,000 checks of one kind of traffic.

- temperature 0.7, top_p 0.8, top_k 20: the values you sent fit.
  - top_p: you sent 0.8; the answers allow 0.8 to 0.8016 (0.7992 and 0.804 are ruled out)
  - top_k: you sent 20; the answers allow only 20 (19 is ruled out)
  - temperature: you sent 0.7; the answers allow 0.6993 to 0.7035 (0.6986 and 0.707 are ruled out)
- temperature 1, top_p 0.95: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.95 to 0.9509 (0.949 and 0.9519 are ruled out)
  - temperature: you sent 1; the answers allow 0.999 to 1.01 (0.998 and 1.02 are ruled out)
- temperature 0.7, top_p 0.95, min_p 0.05, top_k 40: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.95 to 0.9509 (0.949 and 0.9519 are ruled out)
  - min_p: you sent 0.05; the answers allow 0.049 or more (0.0475 is ruled out)
  - temperature: you sent 0.7; the answers allow 0.6986 to 0.707 (0.6965 and 0.714 are ruled out)
  - top_k: 40 cannot be measured, a row shows only 20 scores
- temperature 0.2, top_p 0.8: the values you sent fit.
  - top_p: you sent 0.8; the answers allow 0.796 to 0.808 (0.792 and 0.816 are ruled out)
  - temperature: you sent 0.2; the answers allow 0.198 to 0.204 (0.196 and 0.21 are ruled out)
- temperature 0.7, top_p 0.95, min_p 0.05, top_k 40, with a seed, more than 64 rows: **the values you sent are ruled out**; what could explain it: the last allowed token is lost, in 99% of the steps where top_p drops nothing; or the filter itself is wrong.
  - top_k: 40 cannot be measured, a row shows only 20 scores
- temperature 0.2, top_p 0.8, with a seed, more than 64 rows: **the values you sent are ruled out**; what could explain it: top_p 1 or more (you sent 0.8); or the filter itself is wrong.

## Ordinary traffic returned forbidden tokens (with a seed, more than 64 rows)

Parameters: temperature 0.2, top_p 0.8. Example: prompt 65, answer 5 of 128. **top_p = 0.8, but the better tokens already hold 0.911657 of the probability.**

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 1817 | -1.7317 | 1.000000 |  |
| 10856 | -2.1067 | 0.153355 |  |
| 30 | -2.1067 | 0.153355 |  |
| 3786 | -2.2317 | 0.082085 | **returned** |
| 1939 | -2.6067 | 0.012588 |  |
| 30055 | -2.6067 | 0.012588 |  |

## min-p together with top-p (with a seed, up to 64 rows): an allowed token comes too rarely or never

8 of 8 settings. Example: token 40513 is allowed. It came 0 times in 56 tries, about 16 were due.

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 3039 | -1.3856 | 1.000000 |  |
| 40513 | -1.9481 | 0.447727 | **came 0 times** |
| 42632 | -2.6981 | 0.153355 |  |
| 48038 | -2.9481 | 0.107298 |  |
| 220 | -2.9481 | 0.107298 |  |
| 16302 | -3.4481 | 0.052527 |  |

Repeat it:

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"model": "Qwen3-0.6B", "prompt": "When Freda cooks canned tomatoes into sauce, they lose half their volume. Each 16 ounce can of tomatoes that she uses contains three", "n": 56, "max_tokens": 1, "ignore_eos": true, "logprobs": 20, "return_tokens_as_token_ids": true, "repetition_penalty": 1.0, "temperature": 0.7, "top_p": 0.95, "top_k": -1, "min_p": 0.23965103644177577, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 1048000}' \
  | python3 -c "import json, sys, collections; a = json.load(sys.stdin); print(collections.Counter(c['logprobs']['tokens'][-1] for c in a['choices']).most_common())"
```

We sent this once more: token 40513 should come about 16 times in 56 answers; it came 0 times.

## min-p together with top-p and top-k (with a seed, up to 64 rows): an allowed token comes too rarely or never

7 of 8 settings. Example: token 3555 is allowed. It came 0 times in 56 tries, about 23 were due.

| Token | Log-probability in the row | Relative to the best, at this temperature | |
|---|---|---|---|
| 2585 | -0.8819 | 1.000000 |  |
| 3555 | -1.2569 | 0.687289 | **came 0 times** |
| 1260 | -2.1319 | 0.286505 |  |
| 1416 | -3.3819 | 0.082085 |  |
| 5301 | -3.5069 | 0.072440 |  |
| 576 | -3.8819 | 0.049787 |  |

Repeat it:

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"model": "Qwen3-0.6B", "prompt": "John drives to his friend'\''s house 200 miles away. He drives at a speed of 70 mph. He had to take a detour that added 10 miles to his trip.", "n": 56, "max_tokens": 1, "ignore_eos": true, "logprobs": 20, "return_tokens_as_token_ids": true, "repetition_penalty": 1.0, "temperature": 1.0, "top_p": 0.95, "top_k": 40, "min_p": 0.44374731008107987, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 1056000}' \
  | python3 -c "import json, sys, collections; a = json.load(sys.stdin); print(collections.Counter(c['logprobs']['tokens'][-1] for c in a['choices']).most_common())"
```

We sent this once more: token 3555 should come about 23 times in 56 answers; it came 0 times.

## min-p together with top-p (with a seed, more than 64 rows): an allowed token comes too rarely or never

8 of 8 settings; all of them are already shown above.

## min-p together with top-p and top-k (with a seed, more than 64 rows): an allowed token comes too rarely or never

7 of 8 settings; all of them are already shown above.

## Not checked

Whether the log-probabilities themselves are right (weights, attention, cache, quantization), seeds, how often each allowed token comes, repetition penalty, stop rules, tools and structured output.
