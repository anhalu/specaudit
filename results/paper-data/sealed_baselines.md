# Baselines on the 16 sealed sampler faults

vLLM commit 28813522c, 16 faults and 4 correct samplers (1C, 1G, 2C, 2E), plus the untouched sampler. Six kinds of client. The keys were open when these baselines were written, so this is a detection curve, not a blind test. Code: `cert/sampdirect.py`, `cert/uniform.py`, branch `kit/sealed-baselines`, commit b106cef0. CPU only.

A sampler is accused when at least one client falls below 1 in 1,000, or when a forbidden token comes. The budget is tokens per client.

## Table: faults found of 16 / correct or untouched samplers accused

| Method | 3,000 | 6,000 | 15,000 | 30,000 | 300,000 |
|---|---|---|---|---|---|
| Sampler called directly, against the declared rule | 10 / 0 | 11 / 0 | 14 / 0 | 15 / 0 | 16 / 0 |
| - same, rows as they come | 7 / 0 | 8 / 0 | 11 / 0 | 13 / 0 | 15 / 0 |
| Old against new, same rows and same scores | 9 / 0 | 10 / 0 | 12 / 0 | 14 / 0 | 16 / 0 |
| - same, rows as they come | 4 / 0 | 8 / 0 | 11 / 0 | 12 / 0 | 14 / 0 |
| Server rows, uniformity, KS | 2 / 0 | 4 / 0 | 4 / 0 | 10 / 0 | not run |
| Server rows, uniformity, chi-square 20 bins | 2 / 0 | 2 / 0 | 7 / 0 | 9 / 0 | not run |
| Server rows, last allowed token (paper) | 4 / 0 | 6 / 0 | 8 / 0 | 10 / 0 | not run |
| Server rows, goodness of fit (paper) | 7 / 0 | 9 / 0 | 10 / 0 | 11 / 0 | not run |
| Server rows, places and values (paper, ours) | 7 / 0 | 9 / 0 | 13 / 0 | 13 / 0 | not run |

## How stable is this?

The direct call was repeated on ten batches of other rows. The table above shows the first batch, fixed beforehand; 300,000 is the ten batches added up. Here: mean number of faults found, then accused pairs of correct sampler and batch.

| Method | 3,000 | 6,000 | 15,000 | 30,000 |
|---|---|---|---|---|
| Direct | 9.6; 1 of 60 | 11.2; 1 of 60 | 13.6; 1 of 60 | 15.2; 1 of 60 |
| Direct, rows as they come | 7.6; 0 of 60 | 9.2; 0 of 60 | 11.9; 0 of 60 | 13.3; 0 of 60 |
| Old against new | 8.5; 1 of 50 | 10.4; 1 of 50 | 12.4; 0 of 50 | 14.6; 1 of 50 |
| Old against new, rows as they come | 6.2; 0 of 50 | 9.2; 0 of 50 | 11.0; 0 of 50 | 12.8; 1 of 50 |

## Which clients accuse, at 30,000 tokens

| Fault | Direct | Direct, as they come | Old/new | Old/new, as they come | KS | Chi-square 20 | Last token | Fit | Ours |
|---|---|---|---|---|---|---|---|---|---|
| 1A | – | – | – | – | – | – | – | – | – |
| 1B | 1,2,3 | 1,2,3 | 1,2,3 | 1,2,3 | 1,3 | 1,3 | 1,2,3 | 1,2,3 | 1,2,3 |
| 1D | 1,3 | – | – | – | – | – | – | – | – |
| 1E | 1,2,3,4,5,6 | 1,2,3,4,5,6 | 1,2,3,4,5,6 | 2,3,4,5,6 | 1,4,6 | 1,4,6 | 1,2,3,5,6 | 1,3,4,5,6 | 1,2,3,4,5,6 |
| 1F | 1 | – | 1 | – | 1 | – | 1 | 1 | 1 |
| 1H | 1,2 | 2 | 1,2 | 2 | 1,2 | 1,2 | 1 | 1,2 | 1,2 |
| 1I | 1,2,3,4,5,6 | 2,3,4,5 | 1,2,3,4,5,6 | 2,3,4,5 | 4 | 4 | – | – | 1,2,3,4,5,6 |
| 1J | 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6 |
| 2A | 2,3,4,5 | 2,3,4,5 | 2,3,4,5 | 2,3,4,5 | – | 4,5 | 2 | 2,3,4,5 | 2,4,5 |
| 2B | 3,5,6 | 6 | 6 | 6 | 6 | 6 | 6 | 3,5,6 | 5,6 |
| 2D | 4,5,6 | 4,5 | 4,5,6 | 4,5 | 4 | 2,4,5,6 | 2,5,6 | 2,4,5 | 2,3,4,5,6 |
| 2F | 4,5 | 4 | 4,5 | – | – | – | 5 | 5 | 5 |
| 2G | 1,3,5 | 5 | 1,3,5 | 5 | – | – | – | – | – |
| 2H | 2,3,4,5,6 | 2,3,4,5,6 | 2,4,5,6 | 2,3,4,5,6 | 4 | – | – | 2,4,5,6 | 2,4,5 |
| 2I | 1,2,3,4,5,6 | 1,2,3,4,5,6 | 1,2,3,4,5,6 | 1,2,3,4,5,6 | 1,2,3,4,5,6 | 1,2,3,4,5,6 | 1,2,3,6 | 1,2,3,4,5,6 | 1,2,3,4,5,6 |
| 2J | 4 | 4 | 4 | 4 | – | – | – | – | 4 |

Client numbers: (1) T .7 top_p .8 top_k 20; (2) T 1 top_p .95; (3) T .7 min_p .05 top_p .95; (4) T 1; (5) T .7 top_k 10; (6) T 1.2 min_p .1.

At 300,000 the direct call also finds 1A, on chosen rows only (client 6 p 3e-7, client 5 p 9e-4). On rows as they come 1A stays unseen.

## Methods

1. **Direct call.** `Sampler.__call__` of the patched package on recorded bfloat16 rows (151,936 scores), batches of 180 rows, 30 per client, 1,000 draws per row in each of ten batches. Pearson chi-square per row against the declared rule in 64 bits; tokens expected fewer than 5 times are pooled; the sums of a client's 30 rows are added. Rows: decided by the rule (no tie or token beside a cut). "Chosen" rows also have a best token of at most 99 %. "As they come" drops that condition.
2. **Old against new.** The same draws of the untouched sampler against each label, two-sample chi-square per row, tokens seen fewer than 10 times in both together pooled.
3. **Uniformity.** Saved server rows. Randomized quantile of the returned token among the allowed shown tokens, order by rank; rows left open are not judged (28,607 of 30,000 judged on average). KS, and chi-square with 20 bins. Seed 1 is the verdict.

## False alarms

Counted over correct samplers and over clients which a fault does not touch according to the key: direct call 9 of 5,040 checks below 1 in 1,000 (5 expected), old against new 4 of 4,560 (4.6 expected), uniformity 0. One of the nine is in the main table: 1D at 3,000 with rows as they come is accused through client 2, which that fault cannot touch. So that cell is 6 real finds and one lucky one.

## What must be written to call the sampler

- 22 lines, one statement per line (`engine` in `cert/sampdirect.py`): four imports (three of them from internal modules), the request table, the sampler, the batch object, adding a request in each slot, two calls which send the staged values, and the call. The rule and the test are the same for all versions and are not counted. Running without a GPU took about 15 more lines of stand-ins; a tester with a GPU does not need them.
- 0.25.1 to 0.26.0: no line changes, but 0.26.0 writes into the scores, so the call must pass a copy.
- 0.26.0 to 0.35.0: 2 lines (the sampler wants a configuration, `add_request` lost `prompt_len`).
- 0.35.0 to this commit: 1 line (one more field of the configuration is read).
- Unseeded requests on the Gumbel path need one more line which advances the position.
- Another engine needs its own block. None was written, so there is no number for SGLang.

## Defects a direct call cannot see

All of these sit outside the call:

- scores handed over in the wrong type, or changed before the sampler;
- sampling values lost or changed between the API and the sampler, including server defaults;
- rows given to the wrong request, or a wrong batch or position in the runner;
- token history for penalties, stop rules, minimum length, grammar masks, when fed wrongly by the engine;
- seeds and positions as the engine sets them;
- the accept or reject path of speculative decoding;
- network, attention cache, quantization, several GPUs;
- the returned log-probabilities and text.

None of the 16 faults is of these kinds. All sit inside the call.

## What could be unfair

In favour of the baselines:

- All 16 faults are inside the sampler, the one place a direct call can see.
- The direct call knows all 151,936 scores; server methods see 20 log-probabilities.
- It draws up to 1,000 times from the same row; on a server each row comes once.
- The chosen rows leave out easy rows. With rows as they come the direct call finds 13, not 15, at 30,000.
- The keys had been read before the tests were fixed. The tests were checked on correct samplers first and not changed after the faults were read.
- Old against new has identical scores here. On real servers the scores of two builds also move, so a correct new build could be accused. That was not measured. It also needs the draws of both builds, twice the budget.

Against the baselines:

- Only 30 different rows per client and batch, from other prompts than the server answers. More rows with fewer draws each might find more.
- The chi-square is a general test; no test was fitted to a fault.
- Uniformity depends on its random part: some verdicts at 30,000 change with the seed (KS 1F client 1 found with 52 % of 100 seeds, 2B client 5 47 %, 2H client 4 58 %; chi-square 2A client 4 56 %, client 5 53 %).
- Tokens per client is the paper's cost. A direct draw is far cheaper than a served token, so its 300,000 column is a realistic budget.

Other limits:

- No GPU. The kernels for temperature and min-p, and the FlashInfer draw of the untouched sampler, are torch stand-ins in 32 bits. The filter and draw of all 20 labels are the patched code itself.
- Draws of a row are repeated from the state which the patched code prepared once. For the races, columns after the last allowed token are left out. The law is the same.
- 1E depends on the order of the batch. Rows were shuffled for it.
- One server run stands behind each server number; the direct numbers have ten batches.
