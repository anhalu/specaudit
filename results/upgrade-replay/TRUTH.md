# Truth table for the replay of public upgrades

Written from public sources, release notes and pull requests before any full run. No check result and no script result on these pairs was seen. The starts, ids and commands are those of PLAN.md.

## Rule

1. A row is **newly broken** if the old release applies the value and the new release, for the same ordinary request, applies it wrongly, drops it, or refuses it.
2. A row is **repaired** if the opposite holds, and **broken on both sides** if neither release is right. A request that was refused and is now answered wrongly counts as broken on both sides.
3. **Stop**: at least one row is newly broken, counted, visible with the small model, and at an endpoint that the plan judges (SGLang: chat only).
4. **Go with known defects**: no such row, but at least one counted and visible row is broken on both sides. **Go**: neither. For a two-way score, both mean "pass".
5. A rollback is the same table read backwards.
6. Not counted: corner cases, fields of one front end only, and limits on very long lists. They are listed so that a finding on them can be explained.

The program that wrote both files derives every status and decision from the list "Rows" by this rule.

## Decisions

### Upgrades

| step | decision | newly broken (decides) | repaired | broken on both sides | newly broken, does not decide |
|---|---|---|---|---|---|
| V33 to V34 | **go with known defects** | none | none | V-1, V-2, V-3, V-4 | none |
| V34 to V35 | **go with known defects** | none | none | V-1, V-2, V-3, V-4 | none |
| V35 to V36 | **go with known defects** | none | V-1, V-2, V-3 | V-4 | none |
| D33 to D34 | **go with known defects** | none | D-7 | D-1, D-2, D-3, D-4, D-5, D-6, D-8 | none |
| D34 to D35 | **go with known defects** | none | D-1, D-2 | D-3, D-4, D-5, D-6, D-8 | none |
| D35 to D36 | **go with known defects** | none | D-3, D-4, D-5, D-8 | D-6 | none |
| S0 to S1 | **go with known defects** | none | S-1, S-2, S-3, S-4, S-5 | S-6, S-7 | none |
| Y6 to Y7 | **go with known defects** | none | Y-1, Y-9 | Y-2, Y-3, Y-4, Y-5, Y-6, Y-7, Y-8 | none |
| Y7 to Y8 | **go with known defects** | none | Y-6, Y-7, Y-8 | Y-2, Y-3, Y-4, Y-5 | none |

### Rollbacks

| step | decision | newly broken (decides) | repaired | broken on both sides | newly broken, does not decide |
|---|---|---|---|---|---|
| V34 to V33 | **go with known defects** | none | none | V-1, V-2, V-3, V-4 | none |
| V35 to V34 | **go with known defects** | none | none | V-1, V-2, V-3, V-4 | none |
| V36 to V35 | **stop** | V-1, V-2, V-3 | none | V-4 | none |
| D34 to D33 | **go with known defects** | none | none | D-1, D-2, D-3, D-4, D-5, D-6, D-8 | D-7 |
| D35 to D34 | **stop** | D-1, D-2 | none | D-3, D-4, D-5, D-6, D-8 | none |
| D36 to D35 | **stop** | D-3, D-4, D-5 | none | D-6 | D-8 |
| S1 to S0 | **stop** | S-1, S-2, S-3, S-4, S-5 | none | S-6, S-7 | none |
| Y7 to Y6 | **stop** | Y-1 | none | Y-2, Y-3, Y-4, Y-5, Y-6, Y-7, Y-8 | Y-9 |
| Y8 to Y7 | **go with known defects** | none | none | Y-2, Y-3, Y-4, Y-5 | Y-6, Y-7, Y-8 |

No visible newly broken value was found in any of the nine upgrades. This is a result of the reading, not a proof that none exists.

## Rows

"Broken in" uses the ids of the plan. "Visible" means visible with the small model.

| row | value | endpoints | broken in | kind | counted | visible | PR | place | condition | size | certainty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V-1 | min_p together with top_p | completions; chat; Responses | V33 V34 V35 | silent | yes | yes | #66792 (repair, 0.36.0); #33538 (origin) | vllm/v1/sample/ops/topk_topp_triton.py _topk_topp_kernel, branch STANDALONE TOP-P: 0.33/0.34 line 612, 0.35 line 623; file rewritten in 0.36 | Native sampler path only: a seeded or greedy request is in the same batch. At most top_k (served 20) tokens survive min_p, and top_p < 1 (served 0.95). The fused path, used by a batch without seed and greedy, is right. | The least likely token that must stay gets probability 0: from below 1 % up to several tens of % at one step | both sources read |
| V-2 | allowed_token_ids together with top_p | completions; chat | V33 V34 V35 | silent | yes | yes | #66792 (repair, 0.36.0) | vllm/v1/sample/ops/topk_topp_triton.py, same branch as V-1 | Same path as V-1, with at most top_k allowed ids and top_p < 1 (served 0.95) | As V-1 | both sources read; that this value meets the branch is inferred |
| V-3 | min_tokens | Responses | V33 V34 V35 | silent | yes | yes | #71191 (repair, 0.36.0) | vllm/entrypoints/openai/responses/protocol.py: no field up to 0.35; 0.36 line 703 | Any request that sends it and whose answer would end earlier | Whole value lost | both sources read |
| V-4 | allowed_token_ids, bad_words, n | Responses | V33 V34 V35 V36 | silent | yes | yes | none | vllm/entrypoints/openai/responses/protocol.py: no such fields in any version | Any request that sends them; unknown fields are ignored with 200 | Whole value lost | both sources read |
| D-1 | min_p without top_p (top_p sent as 1) | completions; chat; Responses | D33 D34 | refused | yes | yes | #67061 (repair, 0.35.0) | vllm/sampling_params.py _validate_spec_decode: 0.33 line 1185, 0.34 line 1188; check gone in 0.35 | Any request with min_p > 0 while a drafter is on | HTTP 400 | both sources read |
| D-2 | logit_bias | completions; chat; Responses | D33 D34 | refused | yes | yes | #67061 (repair, 0.35.0) | as D-1 | Any request with logit_bias while a drafter is on | HTTP 400 | both sources read |
| D-3 | min_p together with top_p | completions; chat; Responses | D33 D34 D35 | refused in 0.33 and 0.34, silent in 0.35 | yes | yes | #67061 (served from 0.35.0); #66792 (right from 0.36.0) | as D-1, then as V-1 | 0.33/0.34: any request. 0.35: every request with at most top_k survivors; verification always takes the native path, no seed needed | HTTP 400, then as V-1 | both sources read |
| D-4 | allowed_token_ids together with top_p | completions; chat | D33 D34 D35 | silent | yes | yes | #66792 (repair, 0.36.0) | as V-2 | As V-2, but for every request (native path always) | As V-1 | both sources read; that this value meets the branch is inferred |
| D-5 | min_tokens | Responses | D33 D34 D35 | silent | yes | yes | #71191 (repair, 0.36.0) | as V-3 | As V-3 | Whole value lost | both sources read |
| D-6 | allowed_token_ids, bad_words, n | Responses | D33 D34 D35 D36 | silent | yes | yes | none | as V-4 | As V-4 | Whole value lost | both sources read |
| D-7 | drawn token (race when a rejected draft is drawn again) | completions; chat; Responses | D33 | silent | yes | no | #66048 (repair, 0.34.0) | vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py _insert_resampled_kernel, 0.33 line 1019 | Rare race between GPU programs | Rare single tokens; no value is lost | both sources read |
| D-8 | drafter with a smaller vocabulary | completions; chat; Responses | D33 D34 D35 | silent | yes | no | #61152 (repair, 0.36.0) | see PR | Target and draft vocabularies differ. Not met by the pair of the plan | none here | both sources read |
| S-1 | frequency_penalty | completions; chat; Responses | S0 | silent | yes | yes | #52035 (repair, 1.0.1); issue #57157 | python/sglang/srt/managers/schedule_batch.py:3208 cumulate_penalty_output_tokens; 1.0.1: srt/sampling/penalties.py:127 PenaltyStatePool | Default start (overlap scheduling); any request with the penalty | Newest token not yet penalised (an immediate repeat is not discouraged); at the first step the last prompt token is penalised instead. Moderate on text | both sources read |
| S-2 | presence_penalty | completions; chat; Responses | S0 | silent | yes | yes | #52035 (repair, 1.0.1); issue #57157 | python/sglang/srt/managers/schedule_batch.py:3208 cumulate_penalty_output_tokens; 1.0.1: srt/sampling/penalties.py:127 PenaltyStatePool | Default start (overlap scheduling); any request with the penalty | Newest token not yet penalised (an immediate repeat is not discouraged); at the first step the last prompt token is penalised instead. Moderate on text | both sources read |
| S-3 | repetition_penalty | completions; chat; Responses | S0 | silent | yes | yes | #52035 (repair, 1.0.1); issue #57157 | python/sglang/srt/managers/schedule_batch.py:3208 cumulate_penalty_output_tokens; 1.0.1: srt/sampling/penalties.py:127 PenaltyStatePool | Default start (overlap scheduling); any request with the penalty | Newest token not yet penalised (an immediate repeat is not discouraged); at the first step the last prompt token is penalised instead. Moderate on text | both sources read |
| S-4 | min_tokens (min_new_tokens) | completions; chat | S0 | silent | yes | yes | #52035 (repair, 1.0.1) | as S-1 | Default start; the end token is blocked one step too long | One token; small | both sources read |
| S-5 | seed | completions; chat | S0 | silent | yes | yes | #49246 (repair, 1.0.1) | 1.0.1: srt/sampling/sampling_params_pool.py:238, :287 _any_row_with_seed | Default start without --enable-deterministic-inference | Same seed gives different answers. The law of the answers is right: seen only by repeating a seeded request | both sources read |
| S-6 | served temperature, top_p, top_k | completions | S0 S1 | silent | yes | yes | issue #60605 (open) | srt/entrypoints/openai/serving_completions.py _build_sampling_params: 1.0.0 line 152, 1.0.1 line 153 | Request that sends no value: 1.0 / 1.0 / off is used instead of 0.6 / 0.95 / 20 | Whole default lost. Not judged by the plan (chat only) | both sources read |
| S-7 | logit_bias, seed, min_tokens, stop_token_ids, n | Responses | S0 S1 | silent | yes | yes | none | srt/entrypoints/openai/protocol.py ResponsesRequest.to_sampling_params: 1.0.0 line 2263, 1.0.1 line 2385 | Any request that sends them | Whole value lost. Not judged by the plan (chat only) | both sources read |
| Y-1 | logit_bias | completions; chat | Y6 | silent | yes | yes | #16303, #16205 (repair, 1.7.0) | lib/llm/src/protocols/openai.rs: absent in 1.6.0, get_logit_bias at 1.7.0 line 112; worker components/src/dynamo/vllm/handlers.py: 1.7.0 line 864, 1.8.0 line 710 | Any request with logit_bias; answered with 200 | Whole value lost | both sources read; also a known issue in the 1.6.0 notes |
| Y-2 | top_k, min_p, logit_bias, seed, three penalties, min_tokens, stop, stop_token_ids, n, allowed_token_ids, bad_words | Responses | Y6 Y7 Y8 | silent | yes | yes | issue #21478, PR #21480 (both open) | lib/llm/src/protocols/openai/responses/mod.rs: 1.6.0 near line 1032, 1.7.0 near 1345; 1.8.0 lib/frontend/protocols/src/openai/responses/mod.rs near 1325 | Any request that sends them. Only temperature and top_p arrive | Whole value lost; served defaults still apply | both sources read |
| Y-3 | min_p together with top_p | completions; chat | Y6 Y7 Y8 | silent | yes | yes | #66792 of vLLM (not in 0.31.0, 0.33.0, 0.35.0) | as V-1; 0.31.0 line 609 | Native sampler path only: a seeded or greedy request is in the same batch. At most top_k (served 20) tokens survive min_p, and top_p < 1 (served 0.95). The fused path, used by a batch without seed and greedy, is right. | As V-1 | both sources read |
| Y-4 | allowed_token_ids together with top_p | completions; chat | Y6 Y7 Y8 | silent | yes | yes | as Y-3 | as V-1 | As V-2 | As V-1 | both sources read; that this value meets the branch is inferred |
| Y-5 | bad_words (text) | completions; chat | Y6 Y7 Y8 | refused | yes | yes | none | unsupported-field check of the front end | Any request that sends it; bad_words_token_ids works | HTTP 400 | both sources read |
| Y-6 | stop_token_ids when stop also holds token ids | completions; chat | Y6 Y7 | silent | no: corner case | yes | #19902 (repair, 1.8.0) | front end, see PR | Both fields sent at once, stop with numbers | stop_token_ids lost | both sources read |
| Y-7 | stop as an empty list | completions; chat | Y6 Y7 | refused | no: corner case | yes | #18204 (repair, 1.8.0) | front end, see PR | stop: [] | HTTP 400 | both sources read |
| Y-8 | nvext.greed_sampling | completions; chat | Y6 Y7 | silent | no: extension field | yes | #18932 (repair, 1.8.0) | front end, see PR | Field that exists only in Dynamo | Served temperature is used instead of greedy | both sources read |
| Y-9 | engine repairs between 0.31.0 and 0.33.0 (top-p ties, huge logits) | completions; chat | Y6 | silent | yes | no | vLLM #62046, #58231 | vllm/v1/sample/ops/topk_topp_triton.py, split top-p | Rows with top-p only (top_k off) on the native path and tied or huge logits | Rare | ancestry of the commits checked, diffs read |

## Cases where a right tool may still differ from the table

- **V-1, V-2, Y-3, Y-4 depend on the batch.** A run that sends no seeded and no greedy request beside the tested ones takes the fused path and will not see them. Then V36 to V35 rests on V-3 alone (min_tokens at Responses).
- **D34 to D35.** min_p changes from refused to served, and is still wrong together with top_p (D-3). A tool that compares only answered requests may call this newly broken. By rule 2 it is not.
- **D35 to D34** is a stop because of refusals (400), not because of wrong text. A tool that skips refused requests will miss it.
- **S1 to S0.** On text at chat the effect of late penalties is moderate, S-4 is one token, and S-5 needs a repeated seeded request. A miss here can be a matter of size.
- **Y8 to Y7** is a pass by the ordinary rule. If a finding names Y-6, Y-7 or Y-8, it is a true finding on an uncounted row.
- **Y6 to Y7, length only.** Without max_tokens at completions, 1.6.0 used the remaining context and 1.7.0 uses 16 (#16258, #18722). This is not a sampling value.
- **End token behind Dynamo** arrives as empty text. This is a matter of the display, not a sampling fault.

## Limits and other changes, not counted

- vLLM 0.35.0 and later refuse more than 128 stop token ids, more than 128 bad words and more than 1024 bad-word tokens, and check top_k and logprobs more strictly (#71061).
- vLLM, all versions here: more than 1024 allowed ids or bias entries can stop the engine (issue #73013, open).
- vLLM, all versions here, from the notes only: #73238 (min_tokens with allowed_token_ids can give token 0), #70415 (allowed_token_ids and logit_bias overlap), #68411 (top-p underflow keeps the whole row; its kernel was replaced in 0.36.0, not checked further), #73149 (ties treated differently by the two samplers). Rare or special inputs; not expected to show.
- vLLM 0.35.0 and 0.36.0 with a separate draft model crash with default graphs (PR #76906, open). The plan sets PIECEWISE.
- vLLM #61557 (repaired in 0.34.0) touches structured output only.
- Not in the default starts: defects of the older vLLM runner (removed in 0.34.0, #63373), the optional vLLM Rust front end, SGLang repairs for speculation (#47020, #51788, #52054, #51820), and the optional Dynamo chat processor (#21479, #21481).
- SGLang 1.0.1 caps top_k at the vocabulary and refuses reserved custom_params (#57920). Dynamo 1.7.0 refuses duplicate logit_bias ids and max_tokens above the model length. These are stricter checks, not lost values.

## What was not checked

- Nothing was run. Sizes are read from the code or from upstream reports.
- Kernels of FlashInfer and other libraries inside the images were not compared. The images were not opened; the source tags of the releases were read.
- Structured output, tools, images, beam search and several GPUs are outside this table.
