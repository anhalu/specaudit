# Predictions for 12 releases the check has not seen

Written 2026-12-25, before the check ran on any of these releases. Source: public code at each release tag, read only. No kernel, server or GPU was run, so nothing here is confirmed by execution.

**Not fully blind.** The brief gave four known mechanisms and the results for vLLM 0.25.1, 0.26.0, 0.35.0 and SGLang 1.0.1. My project notes also say that SGLang 1.0.0 still has the late penalties. I opened no result files.

**Terms**
- **Lost token:** with min_p + top_p, the last token the filters allow is never returned.
- **Alone:** no greedy row and no seeded row in the batch.
- **Small / large:** every judged row has a seed; 8 to 64 rows, or more than 64 rows, *in one engine step*.
- **k40:** top_k 40 is also set. **no k:** top_k is not set.

Files: **R** = `vllm/v1/worker/gpu/sample/sampler.py`, **O** = `vllm/v1/sample/ops/topk_topp_sampler.py`, **T** = `vllm/v1/sample/ops/topk_topp_triton.py`.

## Table 1a. vLLM

| Release | Lost, alone | Lost, small: no k / k40 | Lost, large: no k / k40 | Forbidden at T 0.2: alone / small / large | Forbidden, other three kinds | Penalties wrong |
|---|---|---|---|---|---|---|
| 0.16.0 | no | no / no | no / no | no / no / no | no | no |
| 0.17.0 | **yes**, less sure | **yes / yes**, less sure | **yes / yes**, less sure | **yes / yes / yes** | no | no |
| 0.27.1 | no | **yes / yes** | **yes / yes** | no / **yes / yes** | no | no |
| 0.28.0 | no | **yes / yes** | **yes / yes** | no / **yes / yes** | no | no |
| 0.29.0 | no | **yes / yes** | **yes / yes** | no / **yes / yes** | no | no |
| 0.30.0 | no | no / **yes** | **yes / yes** | no / no / **yes** | no | no |
| 0.31.0 | no | no / **yes** | **yes / yes** | no / no / **yes** | no | no |
| 0.32.0 | no | no / **yes** | **yes / yes** | no / no / **yes** | no | no |
| 0.33.0 | no | no / **yes** | **yes / yes** | no / no / **yes** | no | no |
| 0.34.0 | no (see "Not read") | no / **yes** | **yes / yes** | no / no / **yes** | no | no |

I predict nothing else for these releases. For T 0.2, "yes" means tens of tokens in 30,000, going by the 0.35.0 count; the code does not give a rate.

## Table 1b. SGLang

| Release | Lost token, any batch size, with or without a seed | Forbidden tokens, all four kinds | Penalties wrong |
|---|---|---|---|
| 0.5.23 | no; **unsure (probably no)** for min_p + top_p + top_k | no | **yes**, one token late |
| 1.0.0 | no | no | **yes**, one token late |

## Does a seeded row take the same path as a greedy row?

**vLLM 0.25.1 to 0.35.0: yes.** One condition turns the FlashInfer sampler off if any row is greedy *or* any row has an explicit seed. The whole batch then goes through `apply_top_k_top_p`.

| Tag | Greedy test, seed test (R) | Tag | Greedy test, seed test (R) |
|---|---|---|---|
| 0.25.1 | 226, 227 | 0.31.0 | 307, 308 |
| 0.26.0 | 240, 241 | 0.32.0 | 310, 311 |
| 0.27.1 | 246, 247 | 0.33.0 | 310, 311 |
| 0.28.0 | 278, 279 | 0.34.0 | 307, 308 |
| 0.29.0 | 304, 305 | 0.35.0 | 307, 308 |
| 0.30.0 | 306, 307 | | |

**vLLM 0.16.0 and 0.17.0: a seed changes nothing in the filter.** FlashInfer is off by default (`vllm/envs.py:48` in both), so every batch uses the native path. The seed only selects the random generator (O:327-331 in 0.16.0, O:341-345 in 0.17.0).

**SGLang, default server: depends on the release.**
- **0.5.23: the seed is ignored.** It is read only with `enable_deterministic` (`srt/sampling/sampling_batch_info.py:157-172`). The batch stays on FlashInfer.
- **1.0.0: the seed is used.** One seeded, non-greedy row (`sampling_batch_info.py:50-73`) moves the whole batch from FlashInfer to the PyTorch sampler (`srt/layers/sampler.py:405-408`). That sampler sorts and keeps a token when the mass above it is at most top_p (:865), which is correct.
- **1.0.1: same switch** (`sampler.py:389-392`, rule at :1088).

So a seed never creates a vLLM-like "large batch" case on SGLang. On 1.0.0 and 1.0.1 it tests a *different* sampler from the one unseeded traffic uses.

## Code behind each "yes" and each change of route

**Lost token.** In the single-pass Triton kernel, the search for the top_p cut starts at the probability of the smallest surviving token and counts only tokens strictly above the cut. If top_p needs every survivor of min_p, the smallest one is dropped. This needs at least one survivor with a token id below 8192; otherwise the token is kept.

**Forbidden at T 0.2.** The same kernel scales by mean + 10 standard deviations instead of the row maximum. For some rows at low temperature every exponential underflows, the cut becomes NaN, and the final guard skips the mask.

| Tag | Search start; strict tests (T) | Scale; final guard (T) |
|---|---|---|
| 0.17.0 | 690; 730, 740, 835, 845 | 633; 919 |
| 0.27.1 | 677; 714, 780 | 620; 830 |
| 0.28.0, 0.29.0 | 678; 715, 781 | 621; 831 |
| 0.30.0 | 700; 737, 803 | 643; 853 |
| 0.31.0, 0.32.0 | 699; 736, 802 | 642; 852 |
| 0.33.0, 0.34.0 | 702; 739, 805 | 645; 855 |

**Route changes between tags**
- **0.16.0 -> 0.17.0:** the Triton kernel arrives, for batches of 8 rows or more (O:251). 0.16.0 has only the PyTorch sort. Both use the V1 runner by default (`vllm/v1/worker/gpu_worker.py:120` and `:151`).
- **0.17.0 -> 0.25.1:** FlashInfer becomes the default (`envs.py:49`), and the V2 runner becomes the default for this model (`vllm/config/vllm.py:520, 557-574`). "Alone" leaves Triton. I did not read the releases in between.
- **0.26.0 -> 0.27.1:** scores are copied to 32 bit again (R:159; 0.26.0 has `logits.clone()` at R:168). The Triton file is byte-identical to 0.25.1.
- **0.27.1 to 0.29.0:** Triton for 8 rows or more, PyTorch sort (correct) below that (O:360).
- **0.29.0 -> 0.30.0:** two changes.
  - Batches of 64 rows or fewer use a new split kernel for rows without top_k (T:984, 1673). It scales by the row maximum (T:1317) and keeps the whole row when top_p needs all of it (T:1197). Rows with top_k 40 stay in the old kernel, whose top_p pass runs when top_k removes nothing (T:618).
  - The 8-row minimum is gone (O:374), so even one seeded row with top_k 40 now reaches the old kernel.
- **0.30.0 to 0.34.0:** same routing. Batch limit and split test: T:983, 1672 (0.31.0, 0.32.0); T:986, 1681 (0.33.0, 0.34.0).
- **0.33.0 -> 0.34.0:** the V1 sampler is removed. This model already used V2.

**SGLang penalties.** The penalty step counts `output_ids[-1]` while the next batch is prepared. With overlap scheduling, on by default, the previous result has not been processed yet, so the newest token is missing.
- 0.5.23: `srt/managers/schedule_batch.py:3715-3734`, 3770; loop `scheduler.py:2061-2134`.
- 1.0.0: `schedule_batch.py:3208-3227`, 3263; loop `scheduler.py:2225-2290`.

**SGLang 0.5.23, the unsure cell.** With min_p it applies top_k and rescales *before* top_p (`srt/layers/sampler.py:408-409`). 1.0.0 applies top_p first. A token just inside the top_p cut can therefore fall outside in 0.5.23. The shift is the mass top_k removes, so it matters only for prompts very close to the cut.

## Table 2. Symptoms that are new or gone

| Upgrade | New | Gone | Stays | Confidence |
|---|---|---|---|---|
| vLLM 0.16.0 -> 0.17.0 | Lost token at all sizes, with and without k40; forbidden top_p tokens at T 0.2 | none | none | high for T 0.2, medium for the lost token |
| 0.17.0 -> 0.25.1 | none | Both symptoms, *alone only* | Both, in seeded or greedy batches | medium |
| 0.26.0 -> 0.27.1 | none | Forbidden top_p tokens in the first kind; wrong penalties | Lost token and T 0.2, small and large | high |
| 0.27.1 -> 0.28.0 | none | none | Lost token and T 0.2, small and large | high |
| 0.28.0 -> 0.29.0 | none | none | same | high |
| 0.29.0 -> 0.30.0 | Only below 8 rows: lost token with k40 | Small batches: lost token without top_k; forbidden at T 0.2 | Small: lost token with k40. Large: both symptoms | medium-high |
| 0.30.0 -> 0.31.0 | none | none | same as 0.30.0 | high |
| 0.31.0 -> 0.32.0 | none | none | same | high |
| 0.32.0 -> 0.33.0 | none | none | same | medium-high |
| 0.33.0 -> 0.34.0 | none | none | same | medium-high |
| 0.34.0 -> 0.35.0 | none | none | same | medium-high |
| SGLang 0.5.23 -> 1.0.0 | none | Possibly a rare loss with min_p + top_p + top_k | Late penalties | medium-high |
| SGLang 1.0.0 -> 1.0.1 | none | Late penalties | none | high |

If *every* judged request is seeded, 0.17.0 -> 0.25.1 shows nothing gone, because the repair is visible only in unseeded batches.

## What could break the check itself

1. **`n` = 128 does not guarantee a batch above 64 rows.** vLLM sends the copies to the engine one by one (0.30.0: `vllm/v1/engine/async_llm.py:497-504`), and the engine starts a step as soon as it has work (`vllm/v1/engine/core.py:1429-1458`). One-token answers can therefore be spread over several steps. This matters most from 0.30.0 on without top_k, where a step of 64 rows or fewer does not lose the token. Long answers do not have this problem once all rows are running.
2. **Token budget.** The default is 8192 tokens per step on this GPU class (`vllm/engine/arg_utils.py:1978` in 0.17.0, `:2744` in 0.30.0). Without prefix-cache hits, 65 rows fit in one step only if the prompt has at most 126 tokens.
3. **Rows below 8, 0.17.0 to 0.29.0.** Such steps use the correct PyTorch sort. If a few copies land there, the "lost" token can appear a few times, so the symptom may look like "too rare" rather than "never".
4. **Seeds.** vLLM gives copy *i* the seed `seed + i` (`parallel_sampling.py:80`, `:81` from 0.31.0). Separate requests need different seeds; the same prompt with the same seed is expected to repeat the same draw.
5. **Omitted fields.** vLLM fills them from the model's `generation_config` by default. Send top_k, top_p, min_p and temperature explicitly, or the "no k" cells may silently get a top_k.
6. **Row values.** vLLM returns raw log-probabilities. SGLang returns them after temperature. I found no change of this between the tags I compared.
7. **Request fields.** `logprobs`, `top_k`, `min_p`, `seed` and `ignore_eos` exist in the vLLM completions protocol at every tag checked; the limit of 20 log-probabilities is the default maximum.

## Calibration: does this reading explain the known results?

- **0.26.0, 0.35.0:** yes, all reported symptoms.
- **0.25.1:** yes, *if* the lost token was seen beside greedy or seeded rows. The brief does not say. If it was lost alone, my reading does not explain it.
- **SGLang 1.0.1:** consistent, but I read only the sampler and that the old penalty code was replaced, not all of the new penalty code.

## Not read, or not from the code

- **From the brief, not found by me:** issue 68411, PR 48641 and its revert 49033, PR 52035. I checked the matching code, not the discussions. I used no release notes.
- **From memory:** the default `generation_config` values of Qwen3-0.6B.
- **FlashInfer:** the version changes across these releases. I read only part of the sampling changes. The top-k code rewritten in 0.7.3, which vLLM 0.34.0 pins, was not read, so "alone with top_k" on 0.34.0 is less sure.
- **Random numbers:** vLLM changed its noise generator in 0.31.0. I did not check the quality of either version.
- **0.17.0 lost token:** its search narrows by thirds and ends equal to the smallest probability up to rounding. Some prompts may keep the token. Later tags bisect and end slightly above it.

## Three least certain cells

1. **vLLM 0.17.0, lost token (all sizes):** decided by rounding, so it may differ by prompt.
2. **SGLang 0.5.23, lost token with min_p + top_p + top_k:** depends on how close the prompt is to the cut.
3. **vLLM 0.30.0 to 0.34.0, lost token, large, no top_k, made with `n` = 128:** the kernel loses it above 64 rows, but the copies may not share one step.
