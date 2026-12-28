#!/usr/bin/env python3
"""Undo one real upstream sampling fix in the current vLLM or SGLang release.

    python3 plant.py <ID> [root]

V.. IDs change vLLM 0.35.0, S.. IDs change SGLang 1.0.1. `root` is the package
directory (the one holding __init__.py); by default it is located with
importlib.util.find_spec, which does not import the package. TABLE.md lists every
candidate and KEY.md describes every ID.
"""

import ast
import importlib.util
import os
import sys

EDITS = {}

# --------------------------------------------------------------------- vLLM

# 913
EDITS["V01"] = [(
    "v1/worker/gpu/sample/penalties.py",
    """        or sampling_params.frequency_penalty != 0.0
        or sampling_params.presence_penalty != 0.0
""",
    """        or sampling_params.frequency_penalty > 0.0
        or sampling_params.presence_penalty > 0.0
""")]

# 1577
EDITS["V02"] = [(
    "v1/worker/gpu/sample/penalties.py",
    "        scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)\n",
    "        scale = tl.where(output_bin_mask, rep_penalty, 1.0)\n")]

# 2667
EDITS["V03"] = [(
    "sampling_params.py",
    "    length_penalty: float = 1.0\n",
    "    length_penalty: float = 0.0\n")]

# 4468
EDITS["V04"] = [(
    "sampling_params.py",
    """                if not self.ignore_eos:
                    assert self.stop_token_ids is not None
                    eos_ids.update(self.stop_token_ids)
                    self.stop_token_ids = list(eos_ids)
""",
    """                assert self.stop_token_ids is not None
                eos_ids.update(self.stop_token_ids)
                self.stop_token_ids = list(eos_ids)
""")]

# 4531
EDITS["V05"] = [(
    "sampling_params.py",
    """        if self.seed == -1:
            self.seed = None

""",
    "")]

# 5849
EDITS["V06"] = [(
    "sampling_params.py",
    "                self._all_stop_token_ids.update(eos_ids)\n",
    "")]

# 11219
EDITS["V07"] = [(
    "entrypoints/openai/chat_completion/protocol.py",
    '        "temperature": 1.0,\n',
    '        "temperature": 0.7,\n')]

# 14301
EDITS["V08"] = [(
    "v1/worker/gpu/sample/states.py",
    "        self.top_k.np[req_idx] = top_k\n",
    "        self.top_k.np[req_idx] = sampling_params.top_k\n"), (
    "v1/worker/gpu/sample/states.py",
    "        do_top_k = np.any(top_k_np != self.vocab_size)\n",
    "        do_top_k = np.any(top_k_np > 0)\n")]

# 15407
EDITS["V09"] = [(
    "sampling_params.py",
    "        self._all_stop_token_ids.update(self.stop_token_ids)\n",
    "        self._all_stop_token_ids = set(self.stop_token_ids)\n")]

# 16863
EDITS["V10"] = [(
    "v1/engine/output_processor.py",
    """            self.output.add(output, aggregate=self.aggregate)
""",
    """            if self.aggregate:
                self.output.add(output, aggregate=True)
            else:
                self.output = output
""")]

# 22014
EDITS["V11"] = [(
    "v1/engine/detokenizer.py",
    """        if token_offsets is not None and self.num_output_tokens() > self.min_tokens:
""",
    """        if token_offsets is not None:
"""), (
    "v1/engine/detokenizer.py",
    """            stop_check_offset = token_offsets[max(self.min_tokens - num_prev_tokens, 0)]
""",
    """            stop_check_offset = token_offsets[0]
""")]

# 23938
EDITS["V12"] = [(
    "v1/engine/detokenizer.py",
    """        if token_offsets is not None and self.num_output_tokens() > self.min_tokens:
""",
    """        if (
            not stop_terminated
            and token_offsets is not None
            and self.num_output_tokens() > self.min_tokens
        ):
""")]

# 26005
EDITS["V13"] = [(
    "v1/engine/async_llm.py",
    """        # Use cloned params that may have been updated in process_inputs()
        params = request.params
""",
    """        # Use cloned params that may have been updated in process_inputs()
        original_params = params
        params = request.params
"""), (
    "v1/engine/async_llm.py",
    """        parent_request = ParentRequest(request)
""",
    """        unprocessed_params = copy(original_params)
        unprocessed_params.max_tokens = parent_params.max_tokens
        unprocessed_params._eos_token_id = parent_params._eos_token_id
        request.sampling_params = unprocessed_params
        parent_request = ParentRequest(request)
""")]

# 29313
EDITS["V14"] = [(
    "v1/engine/llm_engine.py",
    """        # Use cloned params that may have been updated in process_inputs()
        params = request.params
""",
    """        # Use cloned params that may have been updated in process_inputs()
        original_params = params
        params = request.params
"""), (
    "v1/engine/llm_engine.py",
    """        parent_req = ParentRequest(request)
""",
    """        unprocessed_params = copy(original_params)
        unprocessed_params.max_tokens = params.max_tokens
        unprocessed_params._eos_token_id = params._eos_token_id
        request.sampling_params = unprocessed_params
        parent_req = ParentRequest(request)
""")]

# 33251
EDITS["V15"] = [(
    "v1/worker/gpu/sample/penalties.py",
    """    for prev_pos in tl.range(pos):
        prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
        token_match = block == prev_token
        output_bin_counts = output_bin_counts + token_match.to(tl.int32)
""",
    "")]

# 34063
EDITS["V16"] = [(
    "entrypoints/serve/utils/api_utils.py",
    """            fallback_max_tokens,
            override_max_tokens,
            platform_max_tokens,
""",
    """            fallback_max_tokens,
            default_sampling_params.get("max_tokens"),
            platform_max_tokens,
""")]

# 45996
EDITS["V17"] = [(
    "v1/worker/gpu/sample/gumbel.py",
    """            gumbel_noise = -tl.log(-_log1p_neg_stable(u))
""",
    """            gumbel_noise = -tl.log(-tl.log(tl.minimum(u, 0.9999999403953552)))
""")]

# 46243
EDITS["V18"] = [(
    "v1/worker/gpu/sample/logit_bias.py",
    "    if num_stop_token_ids > 0 and pos + 1 < min_len:\n",
    "    if num_stop_token_ids > 0 and pos < min_len:\n")]

# 46245
EDITS["V19"] = [(
    "v1/worker/gpu/sample/logit_bias.py",
    "        tl.debug_barrier()  # save must read original logits before the -inf overwrite\n",
    ""), (
    "v1/worker/gpu/sample/logit_bias.py",
    "        tl.debug_barrier()  # -inf overwrite must finish before restoring saved logits\n",
    "")]

_REJ = "v1/worker/gpu/spec_decode/rejection_sampler_utils.py"

# 46533
EDITS["V20"] = [(
    _REJ,
    """        # Avoid possible OOB ptr access.
        draft_sampled = tl.maximum(0, draft_sampled)
        if not is_greedy and FLY_WINDOW_SIZE == 0:
            # A -1 placeholder ends verification. Greedy is excluded because it
            # stores the target argmax upon first rejection, so it rejects the
            # placeholder via `accepted` instead.
            verifying &= is_valid_draft
""",
    ""), (
    _REJ,
    """                        draft_sampled,
                        is_valid_draft,
                        logit_idx,
                        req_state_idx,
""",
    """                        draft_sampled,
                        True,
                        logit_idx,
                        req_state_idx,
""")]

# 46665
EDITS["V21"] = [(
    _REJ,
    "            target_log_probs + tldevice.log1p(-ratio),\n",
    "            target_log_probs + tl.log(1 - ratio),\n")]

# 47126
_BEAM = "entrypoints/generate/beam_search/online.py"
EDITS["V22"] = [(
    _BEAM,
    """            candidates = []
            for i, result in enumerate(output):
                current_beam = all_beams[i]
""",
    """            candidates = []
            flat_idx = -1
            for i, result in enumerate(output):
                current_beam = all_beams[i]
"""), (
    _BEAM,
    """                    for token_id, logprob_obj in logprobs.items():
                        candidate_logprob = (
                            current_beam.cum_logprob + logprob_obj.logprob
                        )
""",
    """                    for token_id, logprob_obj in logprobs.items():
                        candidate_logprob = (
                            all_beams[i].cum_logprob + logprob_obj.logprob
                        )
                        # Every beam is taken to have logprobs_num candidates.
                        flat_idx += 1
                        source = min(flat_idx // logprobs_num, len(all_beams) - 1)
                        source_logprobs = output[source].outputs[0].logprobs
                        if allowed is None and source_logprobs is not None:
                            current_beam = all_beams[source]
                            logprobs = source_logprobs[0]
""")]

_CHAT = "entrypoints/openai/chat_completion/protocol.py"

# 47597
EDITS["V23"] = [(
    _CHAT,
    """    temperature: float | None = None
    top_p: float | None = None
    user: str | None = None
    tool_choice: Literal["none"] | None = "none"
""",
    """    temperature: float | None = 0.7
    top_p: float | None = 1.0
    user: str | None = None
    tool_choice: Literal["none"] | None = "none"
"""), (
    _CHAT,
    """    use_beam_search: bool = False
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    watermarking: bool | None = None
    length_penalty: float | None = 1.0
""",
    """    use_beam_search: bool = False
    top_k: int | None = None
    min_p: float | None = 0.0
    repetition_penalty: float | None = 1.0
    watermarking: bool | None = None
    length_penalty: float | None = 1.0
""")]

# 47616
EDITS["V24"] = [(
    "v1/engine/detokenizer.py",
    """                num_kept = bisect_left(token_offsets, stop_end, lo=1)
                del self.token_ids[first_new_token_index + num_kept :]
""",
    "")]

# 47630
EDITS["V25"] = [(
    _CHAT,
    """            beam_width=n,
            allowed_token_ids=self.allowed_token_ids,
""",
    """            beam_width=n,
"""), (
    "entrypoints/openai/completion/protocol.py",
    """            beam_width=n,
            allowed_token_ids=self.allowed_token_ids,
""",
    """            beam_width=n,
""")]

# 49391
EDITS["V26"] = [(
    "v1/engine/detokenizer.py",
    "        if end < best_end:\n",
    "        if best_stop_str is None:\n")]

# 50769
EDITS["V27"] = [(
    "config/model.py",
    """            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "temperature",
""",
    """            "repetition_penalty",
            "temperature",
""")]

# 52311
EDITS["V28"] = [(
    "v1/worker/gpu/sample/bad_words.py",
    "input_ids_ptr + cur_req_first_pos + spec_offset + 1)",
    "input_ids_ptr + cur_req_first_pos + spec_offset)")]

# 53017
EDITS["V29"] = [(
    "v1/worker/gpu/sample/gumbel.py",
    "            + col * logits_cache_stride_1\n",
    "            + col * vocab_size\n")]

# 54282
EDITS["V30"] = [(
    "v1/worker/gpu/sample/gumbel.py",
    """        if IS_DRAFTING:
            pos = pos + _DRAFT_NOISE_SALT
""",
    "")]

# 56211
EDITS["V31"] = [(
    _BEAM,
    """            beam.text = tokenizer.decode(
                tokens, skip_special_tokens=params.skip_special_tokens
            )
""",
    """            beam.text = tokenizer.decode(tokens)
"""), (
    "entrypoints/generate/beam_search/offline.py",
    """                beam.text = tokenizer.decode(
                    beam.tokens, skip_special_tokens=params.skip_special_tokens
                )
""",
    """                beam.text = tokenizer.decode(beam.tokens)
""")]

# 56592
EDITS["V32"] = [(
    "entrypoints/openai/responses/protocol.py",
    "    stop_token_ids: list[int] | None = []\n",
    ""), (
    "entrypoints/openai/responses/protocol.py",
    "            stop_token_ids=self.stop_token_ids,\n",
    "")]

_TOPP = "v1/sample/ops/topk_topp_triton.py"

# 58231
EDITS["V33"] = [(
    _TOPP,
    """        fin = best_fin
    # numdup/numkeep are exact small integers held in fp32.
    ties = numkeep < numdup
    num_preceding = 0.0
""",
    """        fin = best_fin
    logZ = tl.log(Z)
    pivot_logit = tl.log(pivot) + logZ + M
    # numdup/numkeep are exact small integers held in fp32.
    ties = numkeep < numdup
    num_preceding = 0.0
"""), (
    _TOPP,
    """        # Mask in probability space (bitwise the step kernels' predicate);
        # the logit-space pivot rounds to M for huge |M|.
        prob = tl.exp(x - M) / Z
        keep = (prob > pivot) | (x == M)
        if ties:
            dmask = prob == dup
""",
    """        keep = x > pivot_logit
        if ties:
            dmask = tl.exp(x - M) / Z == dup
""")]

# 58784
EDITS["V34"] = [(
    "v1/worker/gpu/spec_decode/rejection_sampler.py",
    """        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            self.sampler.req_states.prefill_len.gpu,
        )
""",
    """        draft_sampled = input_batch.input_ids[input_batch.logits_indices]
        pos = input_batch.positions[input_batch.logits_indices]
""")]

# 60307
EDITS["V35"] = [(
    _CHAT,
    """    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    logprobs: bool | None = False
    top_logprobs: TopLogprobsParam = 0
    logprob_token_ids: list[int] | None = Field(
        default=None,
        description=(
            "Specific vocab token IDs to return logprobs for at each generated "
            "position, in addition to the sampled token. Requires "
            "`logprobs=True`."
        ),
    )
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    n: int | None = 1
    presence_penalty: float | None = None
    response_format: Any | None = None
""",
    """    frequency_penalty: float | None = 0.0
    logit_bias: dict[str, float] | None = None
    logprobs: bool | None = False
    top_logprobs: TopLogprobsParam = 0
    logprob_token_ids: list[int] | None = Field(
        default=None,
        description=(
            "Specific vocab token IDs to return logprobs for at each generated "
            "position, in addition to the sampled token. Requires "
            "`logprobs=True`."
        ),
    )
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    n: int | None = 1
    presence_penalty: float | None = 0.0
    response_format: Any | None = None
""")]

# 61161
EDITS["V36"] = [(
    _REJ,
    "            step_seed = spec_step_seed(seed, i) if USE_BLOCK_VERIFICATION else seed\n",
    "            step_seed = seed\n"), (
    "v1/worker/gpu/sample/gumbel.py",
    """    if logits_cache_ptr is not None:
        seed = spec_step_seed(seed, col)
""",
    ""), (
    "v1/worker/gpu/sample/watermark.py",
    """            if logits_cache_ptr is not None:
                seed = spec_step_seed(seed, col)
""",
    "")]

# 62046
EDITS["V37"] = [(
    _TOPP,
    "            num_preceding += tl.sum(dmask.to(tl.float32))\n",
    "")]

_BUTIL = "entrypoints/generate/beam_search/utils.py"

# 62072
EDITS["V38"] = [(
    _BUTIL,
    """    params = SamplingParams()
    params.update_from_generation_config(generation_config, eos_token_id)
    return params.all_stop_token_ids
""",
    """    return {eos_token_id} if eos_token_id is not None else set()
""")]

# 62928
EDITS["V39"] = [(
    _BUTIL,
    "        return get_beam_search_score(len(x.logprobs), x.cum_logprob, length_penalty)\n",
    "        return get_beam_search_score(len(x.tokens), x.cum_logprob, length_penalty)\n")]

# 65459
EDITS["V40"] = [(
    "entrypoints/anthropic/protocol.py",
    """    min_tokens: int = Field(
        default=0,
        description=(
            "Minimum number of tokens to generate before EOS or a stop "
            "sequence can end the response."
        ),
    )
""",
    ""), (
    "entrypoints/anthropic/serving.py",
    "            min_tokens=anthropic_request.min_tokens,\n",
    "")]

# 66048
EDITS["V41"] = [(
    _REJ,
    """        # The kernel reads and updates num_sampled in place. Multiple warps can
        # observe the increment before loading the original resampling index.
        num_warps=1,
""",
    "")]

# ------------------------------------------------------------------- SGLang

_REQ = "srt/managers/req.py"
_DETOK = "srt/managers/detokenizer_manager.py"
_PIPE = "srt/sampling/sampling_pipeline.py"
_PEN = "srt/sampling/penalties.py"
_EAGLE = "srt/speculative/eagle_utils.py"
_SGPROTO = "srt/entrypoints/openai/protocol.py"

# 1650
EDITS["S01"] = [(
    _DETOK,
    """            # NOTE: We can always assume the last token is the matched stop token
            return output[:-1]
""",
    """            return output
""")]

# 1766
EDITS["S02"] = [(
    "srt/hf_transformers/common.py",
    "    tokenizer.additional_stop_token_ids = stop_ids or None\n",
    "    tokenizer.additional_stop_token_ids = None\n")]

# 2475
EDITS["S03"] = [(
    "srt/configs/model_config.py",
    "        self.hf_eos_token_id = self._get_hf_eos_token_id()\n",
    "        self.hf_eos_token_id = None\n")]

# 7207
EDITS["S04"] = [(
    _EAGLE,
    """    coins_for_final_sampling = torch.rand(
        (candidates.shape[0],), dtype=torch.float32, device=device
    )
    return coins, coins_for_final_sampling


def _verify_uses_greedy(
""",
    """    coins_for_final_sampling = coins[:, 0].contiguous()
    return coins, coins_for_final_sampling


def _verify_uses_greedy(
""")]

# 7347
_CHATSRV = "srt/entrypoints/openai/serving_chat.py"
EDITS["S05"] = [(
    _CHATSRV,
    "        stop = copy.copy(conv.stop_str or [] if not request.ignore_eos else [])\n",
    "        stop = conv.stop_str or [] if not request.ignore_eos else []\n"), (
    _CHATSRV,
    """            # A template declares stop_str as a string, a tuple or a list.
            stop = [stop] if isinstance(stop, str) else list(stop)
""",
    """            # A template declares stop_str as a string, a tuple or a list.
            if isinstance(stop, str):
                stop = [stop]
            elif not isinstance(stop, list):
                stop = list(stop)
""")]

# 11304
EDITS["S06"] = [(
    _SGPROTO,
    """                return model_generation_config.get(
                    param_name, self._DEFAULT_SAMPLING_PARAMS[param_name]
                )
            return value

        # add per user request
""",
    """                return {"temperature": 0.7}.get(
                    param_name, self._DEFAULT_SAMPLING_PARAMS[param_name]
                )
            return value

        # add per user request
""")]

# 11462
EDITS["S07"] = [(
    "srt/managers/scheduler_components/output_streamer.py",
    """                if should_output:
                    # check_match_stop_str_prefix if  tail_str's suffix match stop_str prefix
                    should_output &= not req.check_match_stop_str_prefix()
""",
    "")]

# 11819
EDITS["S08"] = [(
    _REQ,
    """        for i, token_id in enumerate(new_accepted_tokens):
            if self.sampling_params.stop_token_ids:
                matched_eos |= token_id in self.sampling_params.stop_token_ids
""",
    """        for i, token_id in enumerate(new_accepted_tokens):
            if i != len(new_accepted_tokens) - 1:
                continue
            if self.sampling_params.stop_token_ids:
                matched_eos |= token_id in self.sampling_params.stop_token_ids
""")]

# 12561
EDITS["S09"] = [(
    _EAGLE,
    "            else torch.zeros_like(target_probs)\n",
    "            else torch.empty_like(target_probs)\n")]

# 15498
EDITS["S10"] = [(
    _SGPROTO,
    '            "sampling_seed": self.seed,\n',
    ""), (
    "srt/entrypoints/openai/serving_completions.py",
    '            "sampling_seed": request.seed,\n',
    "")]

# 22049
EDITS["S11"] = [(
    _PIPE,
    """        if rows is None:
            penalties.apply(logits)
        else:
            penalties.apply_verify(logits, rows)
""",
    """        if rows is None:
            penalties.apply(logits)
"""), (
    _PIPE,
    """    rows_per_request = 1 if rows is None else rows.width
    apply_logit_bias(logits, sampling_info, rows_per_request=rows_per_request)
""",
    """    if rows is None:
        apply_logit_bias(logits, sampling_info, rows_per_request=1)
""")]

# 23802
EDITS["S12"] = [(
    _REQ,
    """        return min(
            max_len_tail_str + max(new_accepted_len - 1, 0), len(self.output_ids)
        )
""",
    """        return min(max_len_tail_str, len(self.output_ids))
""")]

# 25980
EDITS["S13"] = [(
    _REQ,
    "                return start + token_count\n",
    "                return len(self.output_ids)\n"), (
    _DETOK,
    "            return output[:end] if no_stop_trim else output[:pos]\n",
    "            return output if no_stop_trim else output[:pos]\n")]

# 28802
EDITS["S14"] = [(
    _REQ,
    "        if self._check_str_based_finish(new_accepted_len):\n",
    """        if self._check_token_based_finish(
            new_accepted_tokens
        ) or self._check_str_based_finish(new_accepted_len):
""")]

# 31378
EDITS["S15"] = [(
    _PEN,
    "        | (req.eos_token_ids or set())\n",
    "")]

# 33758
EDITS["S16"] = [(
    _REQ,
    """            self.to_finish = None
            return

        new_accepted_tokens = self.output_ids[-new_accepted_len:]

        # Sanitize out-of-range / NaN token ids before any decode.
""",
    """            self.to_finish = None
            return

        if len(self.output_ids) >= self.sampling_params.max_new_tokens:
            self.finished_reason = FINISH_LENGTH(
                length=self.sampling_params.max_new_tokens,
                ignored_stop_position=self.ignored_stop_token_len,
            )
            self.finished_len = self.sampling_params.max_new_tokens
            return

        new_accepted_tokens = self.output_ids[-new_accepted_len:]

        # Sanitize out-of-range / NaN token ids before any decode.
""")]

# 38730
EDITS["S17"] = [(
    "srt/sampling/custom_logit_processor.py",
    """                for i in rows_host
                for offset in range(rows_per_request)
""",
    """                for i in rows_host
                for offset in range(1)
""")]

# 41916
EDITS["S18"] = [(
    "srt/layers/sampler.py",
    """                    if sampling_info.facts.need_top_p:
                        probs = request_top_p_renorm(
                            probs,
                            sampling_info.top_ps,
                            sampling_info,
                            top_p_renorm_prob,
                        )
                    if sampling_info.facts.need_top_k:
                        probs = top_k_renorm_prob(probs, sampling_info.top_ks)
                    batch_next_token_ids = min_p_sampling_from_probs(
""",
    """                    if sampling_info.facts.need_top_k:
                        probs = top_k_renorm_prob(probs, sampling_info.top_ks)
                    if sampling_info.facts.need_top_p:
                        probs = request_top_p_renorm(
                            probs,
                            sampling_info.top_ps,
                            sampling_info,
                            top_p_renorm_prob,
                        )
                    batch_next_token_ids = min_p_sampling_from_probs(
"""), (
    _EAGLE,
    """    if sampling_info.facts.need_top_p:
        probs = request_top_p_renorm(
            probs,
            torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),
            sampling_info,
            top_p_renorm_prob,
        )
        maybe_detect_nan(probs, "verify: target_probs after top_p_renorm")
    if sampling_info.facts.need_top_k:
        probs = top_k_renorm_prob(
            probs,
            torch.repeat_interleave(sampling_info.top_ks, draft_token_num, dim=0),
        )
        maybe_detect_nan(probs, "verify: target_probs after top_k_renorm")
    return probs
""",
    """    if sampling_info.facts.need_top_k:
        probs = top_k_renorm_prob(
            probs,
            torch.repeat_interleave(sampling_info.top_ks, draft_token_num, dim=0),
        )
        maybe_detect_nan(probs, "verify: target_probs after top_k_renorm")
    if sampling_info.facts.need_top_p:
        probs = request_top_p_renorm(
            probs,
            torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),
            sampling_info,
            top_p_renorm_prob,
        )
        maybe_detect_nan(probs, "verify: target_probs after top_p_renorm")
    return probs
""")]

# 44047
EDITS["S19"] = [(
    _SGPROTO,
    """        return (
            self.max_completion_tokens
            if self.max_completion_tokens is not None
            else self.max_tokens
        )
""",
    """        return self.max_completion_tokens or self.max_tokens
""")]

# 51788
EDITS["S20"] = [(
    _PIPE,
    """            info.penalties.commit(
                accept.accept_tokens(), accept_mask=accept.accept_mask()
            )
""",
    """            positions = torch.arange(accept.width, device=accept.accept_lens.device)
            info.penalties.commit(
                accept.accept_tokens(),
                accept_mask=positions == accept.accept_lens[:, None] - 1,
            )
""")]

_CUT = """        if info.facts.custom_logit_processor:
            batch_indices = first_row_only_batch_indices(info)
            if batch_indices is not None:
                accept = accept.first_row_only(batch_indices)
"""

# 51820
EDITS["S21"] = [(_PIPE, _CUT, ""), (
    _PIPE,
    """            rows_per_request=self.rows.width,
            uncommitted_output_ids=uncommitted_output_ids,
        )
        return verify_logits, sampling_info
""",
    """            rows_per_request=self.rows.width,
            uncommitted_output_ids=None,
        )
        return verify_logits, sampling_info
""")]

# 52035
EDITS["S22"] = [(
    _PEN,
    """class PenaltyStatePool:
    def __init__(self, vocab_size: int, device):
""",
    """def _history_is_late() -> bool:
    \"\"\"Overlap decode without speculation.\"\"\"
    from sglang.srt.runtime_context import get_schedule, get_spec

    return (
        not get_schedule().disable_overlap_schedule
        and get_spec().speculative_algorithm is None
    )


class PenaltyStatePool:
    def __init__(self, vocab_size: int, device):
"""), (
    _PEN,
    """        self.pending_init: Dict[int, List[int]] = {}
        self.tables = self._empty_tables()
""",
    """        self.pending_init: Dict[int, List[int]] = {}
        self.pending_late: Dict[int, int] = {}
        # [capacity] int64: the token the next commit counts, -1 for none.
        self.late_tokens = torch.empty((0,), dtype=torch.int64, device=device)
        self.tables = self._empty_tables()
"""), (
    _PEN,
    """                self.pending_init[req.penalty_index] = list(req.output_ids)
""",
    """                self.pending_init[req.penalty_index] = list(req.output_ids)
                self.pending_late[req.penalty_index] = (
                    int(req.origin_input_ids[-1])
                    if len(req.output_ids) == 0 and len(req.origin_input_ids) > 0
                    else -1
                )
"""), (
    _PEN,
    """        self.pending_init.pop(index, None)
        self.free_indices.append(index)
""",
    """        self.pending_init.pop(index, None)
        self.pending_late.pop(index, None)
        self.free_indices.append(index)
"""), (
    _PEN,
    """            self.kinds.clear()
            self.tables = self._empty_tables()
""",
    """            self.kinds.clear()
            self.tables = self._empty_tables()
            self.late_tokens = self.late_tokens.new_empty((0,))
"""), (
    _PEN,
    """        if self.pending_params or self.pending_init:
            self._write_pending()

""",
    """        if self.pending_params or self.pending_init:
            self._write_pending()

        capacity = self.tables.lens.shape[0]
        if self.late_tokens.shape[0] < capacity:
            self.late_tokens = _grown(self.late_tokens, (capacity,), -1)
        if self.pending_late:
            late = async_h2d_tensor(
                torch.tensor(
                    [list(self.pending_late), list(self.pending_late.values())],
                    dtype=torch.int64,
                ),
                self.device,
            )
            self.pending_late.clear()
            self.late_tokens.index_copy_(0, late[0], late[1])

"""), (
    _PEN,
    """        if _is_cuda and token_ids.is_cuda:
            from sglang.kernels.ops.sampling.penalty_counts import (
""",
    """        if accept_mask is None and _history_is_late():
            sampled = token_ids[rows].view(-1).long()
            late = self.late_tokens[indices]
            self.late_tokens[indices] = sampled
            token_ids = token_ids.clone()
            token_ids[rows] = late.view(-1, 1).to(token_ids.dtype)
        if _is_cuda and token_ids.is_cuda:
            from sglang.kernels.ops.sampling.penalty_counts import (
""")]

# 52054
EDITS["S23"] = [(
    _PEN,
    """                logits,
                verify_rows.draft_tokens,
                verify_rows.next_child,
""",
    """                logits,
                torch.full_like(verify_rows.draft_tokens, -1),
                verify_rows.next_child,
"""), (
    _PEN,
    "        tokens = verify_rows.draft_tokens[self.rows].long()\n",
    "        tokens = torch.full_like(verify_rows.draft_tokens[self.rows], -1).long()\n")]

# 52184
EDITS["S24"] = [(
    _PIPE,
    """        if info.facts.custom_logit_processor:
            batch_indices = first_row_only_batch_indices(info)
""",
    """        if info.facts.custom_logit_processor and self.rows.is_block:
            batch_indices = first_row_only_batch_indices(info)
"""), (
    _PIPE,
    """        _adjust_after_watermark(
            verify_logits,
            sampling_info,
            logprob_logits=None if verify_logits is logits else logits,
            rows_per_request=self.rows.width,
            uncommitted_output_ids=uncommitted_output_ids,
        )
""",
    """        logprob_logits = None if verify_logits is logits else logits
        if self.rows.is_block:
            _adjust_after_watermark(
                verify_logits,
                sampling_info,
                logprob_logits=logprob_logits,
                rows_per_request=self.rows.width,
                uncommitted_output_ids=uncommitted_output_ids,
            )
        else:
            _sanitize_stage(verify_logits, logprob_logits=logprob_logits)
""")]

# 52277
_RECV = "srt/managers/scheduler_components/request_receiver.py"
EDITS["S25"] = [(
    _RECV,
    "import pickle\nimport secrets\n",
    "import pickle\nimport random\n"), (
    _RECV,
    "def _draw_filler_seeds(recv_reqs: List) -> None:\n",
    "_FILLER_SEED_RNG = random.Random(0)\n\n\ndef _draw_filler_seeds(recv_reqs: List) -> None:\n"), (
    _RECV,
    "tokenized_req.filler_seed = secrets.randbits(63)\n",
    "tokenized_req.filler_seed = _FILLER_SEED_RNG.getrandbits(63)\n")]

# 52410
EDITS["S26"] = [(
    "srt/sampling/watermarking/synthid/adapter.py",
    """            # The fused sample skips the stages after the watermark.
            and not sampling_info.facts.custom_logit_processor
""",
    "")]


def default_root(package):
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        sys.exit("cannot find the package " + package + "; pass its directory")
    return list(spec.submodule_search_locations)[0]


def main(argv):
    if len(argv) not in (2, 3) or argv[1] not in EDITS:
        sys.exit("usage: plant.py <ID> [root]; IDs: " + " ".join(EDITS))
    bug = argv[1]
    root = argv[2] if len(argv) == 3 else default_root(
        "vllm" if bug[0] == "V" else "sglang"
    )
    sources = {}
    # Check every edit before writing any file.
    for name, old, new in EDITS[bug]:
        path = os.path.join(root, name)
        if path not in sources:
            with open(path, encoding="utf-8", newline="") as f:
                sources[path] = f.read()
        found = sources[path].count(old)
        if found != 1:
            sys.exit(
                "%s: expected the text once in %s, found it %d times; nothing changed"
                % (bug, path, found)
            )
        sources[path] = sources[path].replace(old, new)
    for path, text in sources.items():
        ast.parse(text, path)
    for path, text in sources.items():
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    print("PLANTED " + bug)


if __name__ == "__main__":
    main(sys.argv)
