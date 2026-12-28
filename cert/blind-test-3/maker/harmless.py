"""The 12 harmless copies, written by hand: group, file, [(old, new)], does the text change under a fixed seed, why the behaviour stays."""
G = "vllm/v1/worker/gpu/sample/"; R = "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
H = [
 ("plain", G + "gumbel.py", [("    h ^= domain\n", "    h ^= domain\n    h ^= 0x5BD1E995\n")], True, "another start value of the hash: other random numbers, still one fixed function of seed, position and token"),
 ("plain", G + "gumbel.py", [("""    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
""", """    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
""")], True, "position enters the hash before the seed: other random numbers, same inputs"),
 ("plain", G + "gumbel.py", [("""    logits = logits.to(tl.float32)
    logits = logits / temperature
    tl.store(""", """    inverse_temperature = 1.0 / temperature
    logits = logits.to(tl.float32) * inverse_temperature
    tl.store(""")], False, "times 1/T for divided by T: equal up to the last bit"),
 ("plain", G + "penalties.py", [("""    logits -= freq_penalty * output_bin_counts
    # Apply presence penalties.
    logits -= pres_penalty * output_bin_mask
""", """    subtract = pres_penalty * output_bin_mask + freq_penalty * output_bin_counts
    # Apply both together with the presence penalties.
    logits = logits - subtract
""")], False, "both subtractions in one, other order: equal up to the last bit"),
 ("plain", G + "min_p.py", [("    threshold = max_val + tl.log(min_p)\n", "    log_min_p = tl.log(min_p)\n"), ("        logits = tl.where(logits < threshold, float(\"-inf\"), logits)\n", "        gap = logits.to(tl.float32) - max_val\n        logits = tl.where(gap < log_min_p, float(\"-inf\"), logits)\n")], False, "distance to the best score against log(min_p): the same inequality"),
 ("plain", "vllm/v1/core/sched/utils.py", [("""    for n in range(1, pattern_len + 1):
        target_token = token_ids[-n]
        for m in range(1, repetition_min_count):
            if token_ids[-(pattern_len * m + n)] != target_token:
                return False
    return True
""", """    size = len(token_ids)
    tail = list(token_ids[size - pattern_len : size])
    for m in range(2, repetition_min_count + 1):
        begin = size - pattern_len * m
        if list(token_ids[begin : begin + pattern_len]) != tail:
            return False
    return True
"""), ("""    last_token_id = request.output_token_ids[-1]
    if last_token_id == sampling_params.eos_token_id:
        request.status = RequestStatus.FINISHED_STOPPED
        return True

    if last_token_id in sampling_params.stop_token_ids_set:
        request.status = RequestStatus.FINISHED_STOPPED
        request.stop_reason = last_token_id
        return True

    if (
        request.num_tokens >= max_model_len
        or request.num_output_tokens >= request.max_tokens
    ):
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True
""", """    last_token_id = request.output_token_ids[-1]
    is_eos = last_token_id == sampling_params.eos_token_id
    if is_eos or last_token_id in sampling_params.stop_token_ids_set:
        request.status = RequestStatus.FINISHED_STOPPED
        if not is_eos:
            request.stop_reason = last_token_id
        return True

    left_in_context = max_model_len - request.num_tokens
    left_for_request = request.max_tokens - request.num_output_tokens
    if min(left_in_context, left_for_request) <= 0:
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True
""")], False, "the ending rules rewritten, same conditions in the same order"),
 ("plain", "vllm/v1/engine/detokenizer.py", [("""    best_stop_str: str | None = None
    best_stop_index = 0
    best_end = sys.maxsize
    for stop_str in stop:
        stop_string_len = len(stop_str)
        # Avoid searching already-searched text.
        stop_index = output_text.find(stop_str, 1 - new_char_count - stop_string_len)
        if stop_index == -1:
            continue

        # Prefer the stop string that completes earliest in the text.
        end = stop_index + stop_string_len
        if end < best_end:
            best_stop_str = stop_str
            best_stop_index = stop_index
            best_end = end

    if best_stop_str is None:
        return None
""", """    found: list[tuple[int, int, int]] = []
    for rank, stop_str in enumerate(stop):
        # Avoid searching already-searched text.
        length = len(stop_str)
        stop_index = output_text.find(stop_str, 1 - new_char_count - length)
        if stop_index >= 0:
            found.append((stop_index + length, rank, stop_index))
    if not found:
        return None

    # The stop string that completes earliest; ties by the order of the list.
    best_end, rank, best_stop_index = min(found)
    best_stop_str = stop[rank]
""")], False, "search for stop strings rewritten with a list and min; ties as before"),
 ("drafter", G + "gumbel.py", [("_DRAFT_NOISE_SALT = tl.constexpr(1 << 30)", "_DRAFT_NOISE_SALT = tl.constexpr(3 << 28)")], True, "another offset for the noise of the drafter, far above every position: other proposals, same law"),
 ("drafter", R, [("            u = tl_rand32(step_seed, pos, includes_zero=False)\n", "            u = 1.0 - tl_rand32(step_seed, pos, includes_zero=True)\n")], True, "1 - u for u in the test of a proposal: u is uniform, so is 1 - u"),
 ("drafter", R, [("                    accepted = target_logprob > tl.log(u) + draft_logprob\n", "                    log_ratio = target_logprob - draft_logprob\n                    accepted = tl.log(u) < log_ratio\n")], False, "the same inequality, one term on the other side"),
 ("drafter", R, [("            target_log_probs + tldevice.log1p(-ratio),\n", "            target_log_probs + tl.log(1.0 - ratio),\n")], False, "log(1 - r) for log1p(-r): the same number up to 1e-7"),
 ("drafter", "vllm/sampling_params.py", [("""                logit_bias = {
                    int(token): min(100.0, max(-100.0, bias))
                    for token, bias in logit_bias.items()
                }
""", """                clipped_logit_bias = {}
                for token, bias in logit_bias.items():
                    bias = bias if bias > -100.0 else -100.0
                    clipped_logit_bias[int(token)] = bias if bias < 100.0 else 100.0
                logit_bias = clipped_logit_bias
""")], False, "clipping of logit_bias as a loop, same limits, same errors"),
]
def text(i, src):
    for a, b in H[i][2]: assert src.count(a) == 1, (i, src.count(a), a[:50]); src = src.replace(a, b)
    return src
if __name__ == "__main__":
    import sys
    for i, h in enumerate(H): s = open(sys.argv[1] + "/" + h[1]).read(); n = text(i, s); compile(n, h[1], "exec"); print(i, h[0], h[3], len(n) - len(s))
