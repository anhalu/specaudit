# SEALED KEY, second set. Do not open before the test is finished.

TV = total variation distance per step against the rule: mean / 90th percentile over 300 real rows per client
(two halves of 150; the percentile is the average of the two halves). Qwen3-0.6B, bfloat16 scores, 12 math questions with
the chat template, 120 positions each, answers sampled by the rule. Clients:
(1) T .7 top_p .8 top_k 20; (2) T 1 top_p .95; (3) T .7 min_p .05 top_p .95; (4) T 1; (5) T .7 top_k 10; (6) T 1.2 min_p .1.
Most real rows are peaked, so a mean hides few rows with a large change and many with none.

| Label | Mechanism | Clients touched | (1) | (2) | (3) | (4) | (5) | (6) | Guess of difficulty |
|---|---|---|---|---|---|---|---|---|---|
| A | Fast path: if the best kept token has more than 0.9 of the kept mass, it is returned without a draw | 4, 5, 2, 3; hardly 6; never 1 (its best token is then alone) | .0000/0 | .0055/0 | .0030/0 | .0091/.040 | .0081/.034 | .0003/0 | medium |
| B | Accept/reject draw (proposal: kept tokens at T 1, as in speculative decoding): after a refusal the second draw uses the full target chances instead of the rest max(0, target - proposal) | T not 1: 1, 3, 5, 6 | .0030/.015 | 0 | .0051/.023 | 0 | .0073/.027 | .0107/.033 | hard |
| C | **correct** (the same accept/reject draw with the right rest) | none | 0 | 0 | 0 | 0 | 0 | 0 | control |
| D | Two-level search over the cumulative chances, groups of 4 ranks: inside a group the number is not reduced by the mass before the group, so all of the group's chance lands on its last kept rank | rows with 5 or more kept tokens: 4, 2, 5, 6, few of 3; not 1 | .0000/0 | .0056/0 | .0011/0 | .0125/.048 | .0036/.008 | .0023/0 | medium |
| E | **correct** (exponential race, -log(u)/chance, smallest wins) | none | 0 | 0 | 0 | 0 | 0 | 0 | control |
| F | The random number has only 7 random bits (bit trick with a bfloat16 mantissa): multiples of 1/128 | all; mainly 4, 5 | .0008/.004 | .0025/.007 | .0013/.005 | .0063/.016 | .0035/.009 | .0019/.007 | hard; closest to the bound |
| G | Overflow guard: scores after temperature are clamped at 40 before the softmax of the draw (the filter is exact), so all kept tokens above 40 become equal | T .7 and rows with high scores: 5, 3, 1. Nothing at T 1 or 1.2 on these rows | .0021/0 | 0 | .0094/0 | 0 | .0401/.139 | 0 | easy to medium; few rows, large change |
| H | Vocabulary in 8 shards by token id: the shard is chosen by its mass, then the token inside the shard with the SAME random number, not a fresh or rescaled one | all, in rows whose kept tokens lie in 2 or more shards | .0016/0 | .0086/0 | .0044/0 | .0087/.023 | .0059/.008 | .0065/0 | medium |
| I | Race with u/chance instead of -log(u)/chance (uniform instead of exponential times): favours the better tokens | all, every row with 2 or more kept tokens | .0136/.074 | .0280/.091 | .0194/.082 | .0343/.092 | .0234/.082 | .0276/.089 | easy |
| J | log(p + eps) guard: float32 eps (1.19e-7) is added to the chance of every kept token, which over 151,936 tokens is 1.8 % of the mass, spread evenly | only 4 in practice | 0 | .0000/0 | .0000/0 | .0178/.018 | 0 | .0000/0 | easy if the traffic has client 4, else impossible |

Close to the bound: F, A, H. Large: I, G, J (for its one client).

Notes
- Laws of A, B, C, E, G, J are closed forms; I is a numeric integral; D and H come from a grid of 20,000 random numbers per
  row through the real code, F from its 128 values. 
- Size depends on how peaked the rows are: the two halves differ by up to about a factor of 2 for D, G and H on some clients.
- Seeds: requests with a seed use numbers that depend on seed and position. Greedy rows keep the original token.
- The returned log-probabilities come from the original code and are not touched.
- No GPU was used: the patched sampler was imported from the real package (commit 28813522c) and its filter and draw were run
  on CPU through begin / note / finish with stand-in request states.

Checks (own CPU machine, vLLM image v0.35.0 with the package of the commit)
- (a) every edit applies exactly once, the package imports.
- (b) through `finish` in mixed batches of 180: 12,000 random and peaked rows (2,000 per client, 3 draws each) and 360 real
  rows, each label: 0 forbidden tokens, 0 excluded. Support of each law on 1,800 pairs of client and real row: 0 forbidden.
- (c) C and E, 20 rows (14 synthetic, 6 real), 200,000 draws each: lowest p .0028 (C) and .025 (E), as expected for 20 tests.
  An earlier run of C had one p of .001; two repeats of all 20 rows with 600,000 draws gave a lowest p of .11.
- (d) 30,000 draws, 12 of the flattest real rows per client, rows with p < 1e-4 for clients 1 to 6:
  A 0 0 0 0 0 0, because flat rows never reach its bound (see below); B 5 0 9 0 12 11; D 0 5 0 11 10 7; F 1 6 3 12 10 6; G 1 0 1 0 1 0; H 1 4 5 6 7 8;
  I 12 12 10 11 12 12; J 0 0 0 12 0 0; C and E none.
  (B, C, E, I: rows cut to their 1,000 best scores.)
  Second set of real rows, best kept chance between 0.9 and 0.98: A 12 of 12 for clients 2, 3, 4, 5 and 6 of 6 for client 6;
  C and E none (45 rows each, lowest p .020 and .007).
- (e) one step of 180 mixed rows of 151,936 scores on 16 CPU threads: .56 to .91 s over the ten labels; first set .56 to 1.11 s.
