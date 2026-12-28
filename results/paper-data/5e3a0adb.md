# NOTHING WRONG FOUND: vllm 0.36.0rc1.dev408+g28813522c, model Qwen3-0.6B

Every token was judged against the log-probabilities that the server itself returned for the same step.

| Part | Checked | Wrong |
|---|---|---|
| Ordinary traffic: temperature 0.7, top_p 0.8, top_k 20 | 30,000 tokens in 150 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 1, top_p 0.95 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 0.2, top_p 0.8 | 30,000 tokens in 150 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 1 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 0.7, top_k 10 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic: temperature 1.2, min_p 0.1 | 30,000 tokens in 150 answers | no forbidden token; values fit |
| Ordinary traffic with a seed, more than 64 rows: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40 | 29,800 tokens in 149 answers | no forbidden token; values fit |
| Ordinary traffic with a seed, more than 64 rows: temperature 0.2, top_p 0.8 | 57,344 tokens in 448 answers x 128 | no forbidden token; values fit |
| Requests beside a cut | 64 settings, 64 answers each | 0 settings |
| Requests beside a cut, with a seed, up to 64 rows | 64 settings, 56 answers each | 0 settings |
| Requests beside a cut, with a seed, more than 64 rows | 64 settings, 160 answers each | 0 settings |
| Presence and frequency penalty, greedy | 64 answers | 0 answers |

Batch size, from the server's own counters (a step counts one token for each row, and also the tokens of new prompts):

- ordinary traffic with a seed, more than 64 rows: temperature 0.7, top_p 0.95, min_p 0.05, top_k 40: 250 engine steps, 203 with more than 64 tokens; 119.2 rows a step on average
- ordinary traffic with a seed, more than 64 rows: temperature 0.2, top_p 0.8: 245 engine steps, 227 with more than 64 tokens; 234.1 rows a step on average
- requests beside a cut, with a seed, up to 64 rows: 128 engine steps, 82 with more than 64 tokens; 28.0 rows a step on average
- requests beside a cut, with a seed, more than 64 rows: 130 engine steps, 91 with more than 64 tokens; 78.8 rows a step on average

Not judged: 530 ordinary tokens too close to a cut; 0 settings beside a cut whose scores moved too far between two requests. Time: 79 s.

## Which values did the server apply?

The row gives the chance of every token. Two tests, the same for every server, say whether the tokens come as often as they should. First, the values you sent are ruled out when the alternatives explain the tokens 1,000 times better on average; half of the weight is on other values, half on places among the allowed tokens (the best, the last, the least likely, those with high numbers and so on come too often or too rarely). Second, the mean log-chance of the tokens is compared with its expectation (goodness of fit, two-sided). Each test accuses a right server at most once in 1,000 checks of one kind of traffic (the second one nearly so: it uses the normal distribution), so the risk is 2 in 1,000 for each of the 9 kinds below. What explains the tokens best is looked for only after that; it is a description, not a proof.

- temperature 0.7, top_p 0.8, top_k 20: the values you sent fit.
  - top_p: you sent 0.8; the answers allow 0.7998 to 0.8016 (0.7996 and 0.8024 are ruled out)
  - top_k: you sent 20; the answers allow only 20 (19 is ruled out)
  - temperature: you sent 0.7; the answers allow 0.6995 to 0.7049 (0.6993 and 0.707 are ruled out)
- temperature 1, top_p 0.95: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.95 to 0.9514 (0.9497 and 0.9519 are ruled out)
  - temperature: you sent 1; the answers allow 0.999 to 1.015 (0.9985 and 1.02 are ruled out)
- temperature 0.7, top_p 0.95, min_p 0.05, top_k 40: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.9495 to 0.9514 (0.9493 and 0.9519 are ruled out)
  - min_p: you sent 0.05; the answers allow 0.0485 to 0.0525 (0.048 and 0.0535 are ruled out)
  - temperature: you sent 0.7; the answers allow 0.6972 to 0.707 (0.6965 and 0.7105 are ruled out)
  - top_k: 40 cannot be measured, a row shows only 20 scores
- temperature 0.2, top_p 0.8: the values you sent fit.
  - top_p: you sent 0.8; the answers allow 0.7988 to 0.808 (0.7984 and 0.812 are ruled out)
  - temperature: you sent 0.2; the answers allow 0.1994 to 0.204 (0.1992 and 0.206 are ruled out)
- temperature 1: the values you sent fit.
  - other values cannot be told apart: in 26,129 of 29,800 rows tokens outside the 20 shown may stay, or one more has the score of the last one; the tokens were judged given that they are among those shown
- temperature 0.7, top_k 10: the values you sent fit.
  - top_p: you sent 1; the answers allow 0.9995 or more (0.9993 is ruled out)
  - top_k: you sent 10; the answers allow only 10 (9 and 11 are ruled out)
  - temperature: you sent 0.7; the answers allow 0.686 to 0.735 (0.679 and 0.749 are ruled out)
- temperature 1.2, min_p 0.1: the values you sent fit.
  - top_p: you sent 1; the answers allow 0.985 or more (0.98 is ruled out)
  - min_p: you sent 0.1; the answers allow 0.096 to 0.101 (0.095 and 0.1015 are ruled out)
  - temperature: you sent 1.2; the answers allow 1.195 to 1.218 (1.194 and 1.224 are ruled out)
- temperature 0.7, top_p 0.95, min_p 0.05, top_k 40, with a seed, more than 64 rows: the values you sent fit.
  - top_p: you sent 0.95; the answers allow 0.9497 to 0.9514 (0.9495 and 0.9519 are ruled out)
  - min_p: you sent 0.05; the answers allow 0.0485 to 0.055 (0.048 and 0.0575 are ruled out)
  - temperature: you sent 0.7; the answers allow 0.6979 to 0.707 (0.6972 and 0.7105 are ruled out)
  - top_k: 40 cannot be measured, a row shows only 20 scores
- temperature 0.2, top_p 0.8, with a seed, more than 64 rows: the values you sent fit.
  - top_p: you sent 0.8; the answers allow 0.788 to 0.8012 (0.784 and 0.8016 are ruled out)
  - temperature: you sent 0.2; the answers allow 0.194 to 0.2008 (0.192 and 0.201 are ruled out)

## Not checked

Whether the log-probabilities themselves are right (weights, attention, cache, quantization), seeds, repetition penalty, stop rules, tools and structured output.
