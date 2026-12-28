# The second program on untouched builds, 25 December 2026

Program: `pathcheck.py`, the version that was frozen for the sealed labels, unchanged. Logs: `bcbf6bcb.txt` (b, f), `a860a25b.txt` (a, c, e), `5fb836a8.txt` (d) for the build of 25 December (vLLM 22b45754ab, 0.36.0rc1.dev845); `d87c0910.txt` (a to f) for the release 0.35.0.

Deployments: a Python frontend with a reasoning parser; b Rust frontend; c four API servers; d DFlash drafter; e DSpark drafter with the Rust frontend; f little cache memory. a and f: defaults set by a flag; b to e: from the file of the model. a, b, c, f: Qwen3-0.6B; d, e: Qwen3-8B.

- Accused on both builds: b, thinking_token_budget (issue 70098). Accused on 0.35.0: e, min_p 0.3 with the model's defaults, alone: the lost token (66792). Nothing else was accused.
- A mark was fixed before the runs: at least one defect that nobody has reported, or at least two reported and open ones that we did not know. Not met: both defects were known to us by then.
- With a reasoning parser, the thinking budget held on completions and chat (e, both builds; a).
- f, build of 25 December: at least 71 requests were thrown out of the cache and computed again, by the server's log.
- d did not start on the build of 25 December with the default of 512 requests at once (an assert on the GPU during warm-up). It ran with 64, on both builds.

## Counts of the second-best token, requests with min_p 0.3 and the model's other defaults, alone on the server
| Build | Drafter | came | due |
|---|---|---|---|
| 0.35.0 | DSpark | 36 | 128.9 |
| 0.35.0 | DFlash | 14 | 45.9 |
| 25 December | DFlash | 35 | 36.6 |

0.35.0 with DFlash, the same request beside others: 19 of 53.3. The frozen version did not accuse the DFlash server: evidence 10^0.6 and 10^-0.2.

Source of 0.35.0: with speculation, rejection_sampler.py always calls apply_sampling_params of sampler.py, that is vLLM's own kernel, whatever else is in the batch.

## A later version, made after the key was opened (`path_fit.json`)
For each sampled group it also asks whether each place among the allowed tokens comes as often as its chance says, over all answers and for one answer alone. Weights 1/2 (other values), 1/4, 1/4; the bar is the same. Bars were fixed before any faulty answer was judged. The same saved answers were judged again, without a server; beam search groups were not.
Clean folders: 18, nothing accused but thinking_token_budget. X (47066): 3 groups, 10^6.3, 10^5.2 (its repeat showed nothing) and 10^10.6. 0.35.0: the lost token accused in b (2 groups), c (2), d (1), e (1); open in a, d, f (one group each, no repeat saved).
On made-up correct servers: 0 of 200 accused.
