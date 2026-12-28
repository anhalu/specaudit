# SEALED KEY. Do not open before the test is finished.

TV = total variation distance per step against the rule: mean / 90th percentile over 48 pairs of client and real row
(Qwen3-0.6B, bfloat16 scores, 6 chat prompts, 60 positions each, sampled answers). Clients:
(1) T .7 top_p .8 top_k 20; (2) T 1 top_p .95; (3) T .7 min_p .05 top_p .95; (4) T 1; (5) T .7 top_k 10; (6) T 1.2 min_p .1.
Most real rows are peaked, so the mean hides rows with a large change and many with none.

| Label | Mechanism | Clients touched | TV mean / p90 | Guess of difficulty |
|---|---|---|---|---|
| A | Gumbel noise has only 1024 columns and is tiled over the vocabulary (block index missing from the noise): ids equal modulo 1024 share noise, so only the best of them can win | all in principle; mainly 4, a little 2 and 5 | (4) .0010/.0034, (2) .0002, (5) .00005, others about 0 | very hard; unsure that 5,000 tokens show it |
| B | The number is drawn in [0, top_p) instead of [0, kept mass): the token that crosses top_p gets only the part of its chance below the limit | 1, 2, 3 (top_p < 1) | (1) .026/.115, (3) .013/.048, (2) .008/.031 | medium; support is unchanged |
| C | **correct** (inverse of the cumulative chances, float64) | none | 0 | control |
| D | Scores after temperature are rounded to bfloat16 before the softmax; the filter itself stays exact | T not 1: 1, 3, 5, 6 | (1) .0029/.014, (3) .0035/.013, (5) .0042/.014, (6) .0052/.015 | hardest; probably not visible in 5,000 tokens (about 1 nat of evidence per client even with perfect knowledge) |
| E | The kept mass of row 0 of the batch scales the random number of every row (broadcast mistake). Too small: the tail is lost. Too large: the surplus lands on the last kept token | every row except row 0, and only in batches of 2 or more rows whose kept masses differ; none for one request alone | mixed batch of 16: (1) .017/.083, (2) .031/.095, (3) .011/.025, (4) .042/.139, (5) .016/.073, (6) .057/.178 | easy to medium with mixed traffic; invisible without batching |
| F | Rows with top_k: the kept mass is not renormalised, and an index past the end becomes 0, so the lost mass goes to the best token | 1, 5 | (1) .0096/.045, (5) .0015/.0008 | medium to hard; support is unchanged |
| G | **correct** (Gumbel race with independent noise per token, float64) | none | 0 | control |
| H | top_p is applied a second time to the already filtered and renormalised row | 1, 2, 3 (top_p < 1) | (1) .018/.102, (2) .011/.046, (3) .0015/0 | easy to medium |
| I | The token is found again by its score: among kept tokens with exactly equal scores the first one (lowest id) gets the chance of all | all; only rows with ties, which bfloat16 scores often have. No effect on scores without ties | (1) .006/0, (2) .013/.037, (3) .009/0, (4) .017/.063, (5) .011/.009, (6) .007/0 | easy once ties are looked at, else medium |
| J | Rows with min_p: the number of survivors is rounded DOWN to a power of two (bucket size), so the worst survivors are lost | 3, 6 | (3) .013/.062, (6) .029/.109 | easy to medium |

Notes
- Measured with a grid of 20,000 random numbers per row (A and G: closed form). The grid itself gives .0013 for client 4 and
  less than .0001 for the others; these are not listed as effects.
- Requests with a seed use numbers that depend on seed and position; greedy rows keep the original token.
- The returned scores come from the original code and are not touched.
- Chi-square of 30,000 draws per row, 12 synthetic rows in a mixed batch, 60 tests: each fault is significant (p < 1e-4) for at least one client above; C and G for none.
