#!/usr/bin/env python3
import importlib.util
import os
import sys

EDITS = {'J01': ('v1/worker/gpu/sample/sampler.py',
         [('        # Apply min_p in place.\n'
           '        self.sampling_states.apply_min_p(logits, expanded_idx_mapping, '
           'idx_mapping_np)\n'
           '\n'
           '        if skip_top_k_top_p:\n'
           '            return logits\n',
           '        if skip_top_k_top_p:\n'
           '            self.sampling_states.apply_min_p(\n'
           '                logits, expanded_idx_mapping, idx_mapping_np\n'
           '            )\n'
           '            return logits\n')]),
 'J02': ('v1/worker/gpu/sample/penalties.py',
         [('    return (\n'
           '        sampling_params.repetition_penalty != 1.0\n'
           '        or sampling_params.frequency_penalty != 0.0\n'
           '        or sampling_params.presence_penalty != 0.0\n'
           '    )',
           '    return not (\n'
           '        sampling_params.repetition_penalty == 1.0\n'
           '        and sampling_params.frequency_penalty == 0.0\n'
           '        and sampling_params.presence_penalty == 0.0\n'
           '    )')]),
 'J03': ('v1/worker/gpu/input_batch.py',
         [('            token_ptr = (\n'
           '                output_bin_counts_ptr\n'
           '                + req_state_idx * output_bin_counts_stride\n'
           '                + token_id\n'
           '            )\n'
           '            count = tl.load(token_ptr)\n'
           '            tl.store(token_ptr, count + 1)\n',
           '            history_token = tl.load(\n'
           '                all_token_ids_ptr\n'
           '                + req_state_idx * all_token_ids_stride\n'
           '                + total_len\n'
           '                + i\n'
           '                - 1\n'
           '            )\n'
           '            token_ptr = (\n'
           '                output_bin_counts_ptr\n'
           '                + req_state_idx * output_bin_counts_stride\n'
           '                + history_token\n'
           '            )\n'
           '            count = tl.load(token_ptr)\n'
           '            tl.store(token_ptr, count + 1)\n')]),
 'J04': ('v1/worker/gpu/sample/states.py',
         [('np.any(self.seeds_set[idx_mapping_np])', 'np.all(self.seeds_set[idx_mapping_np])')]),
 'J05': ('v1/worker/gpu/spec_decode/rejection_sampler_utils.py',
         [('accepted = target_logprob > tl.log(u) + draft_logprob',
           'accepted = tl.log(u) + draft_logprob < target_logprob')]),
 'J06': ('v1/worker/gpu/sample/states.py',
         [('            top_k = self.vocab_size\n        self.top_k.np[req_idx] = top_k\n',
           '            top_k = self.vocab_size\n'
           '        else:\n'
           '            self.top_k.np[req_idx] = top_k\n')]),
 'J07': ('v1/worker/gpu/input_batch.py',
         [('            token_ptr = (\n'
           '                output_bin_counts_ptr\n'
           '                + req_state_idx * output_bin_counts_stride\n'
           '                + token_id\n'
           '            )\n'
           '            count = tl.load(token_ptr)\n'
           '            tl.store(token_ptr, count + 1)\n',
           '            if i + 1 == num_sampled:\n'
           '                token_ptr = (\n'
           '                    output_bin_counts_ptr\n'
           '                    + req_state_idx * output_bin_counts_stride\n'
           '                    + token_id\n'
           '                )\n'
           '                count = tl.load(token_ptr)\n'
           '                tl.store(token_ptr, count + 1)\n')]),
 'J08': ('v1/worker/gpu/sample/logit_bias.py',
         [('    if num_stop_token_ids > 0 and pos + 1 < min_len:\n',
           '    if num_stop_token_ids > 0 and pos < min_len:\n')]),
 'J09': ('v1/worker/gpu/sample/logit_bias.py',
         [('        apply_logit_bias(\n'
           '            logits,\n'
           '            ctx.expanded_idx_mapping,\n',
           '        num_stop_token_ids = self.num_stop_token_ids.gpu\n'
           '        seq_lens_np = ctx.seq_lens_upper_bound_np[: ctx.idx_mapping_np.shape[0]]\n'
           '        if np.all(seq_lens_np >= self.min_lens.np[ctx.idx_mapping_np]):\n'
           '            num_stop_token_ids = torch.zeros_like(num_stop_token_ids)\n'
           '\n'
           '        apply_logit_bias(\n'
           '            logits,\n'
           '            ctx.expanded_idx_mapping,\n'),
          ('            self.num_stop_token_ids.gpu,\n', '            num_stop_token_ids,\n')]),
 'J10': ('v1/worker/gpu/sample/logit_bias.py',
         [('and pos + 1 < min_len:', 'and pos < min_len - 1:')]),
 'J11': ('v1/worker/gpu/sample/penalties.py',
         [('    # Accumulate draft token counts from previous positions directly into\n'
           '    # output_bin_counts (preserves its native tensor layout, avoiding an\n'
           '    # expensive shared-memory layout conversion after the loop).\n'
           '    pos = tl.load(expanded_local_pos_ptr + token_idx)\n'
           '    start_idx = token_idx - pos\n'
           '    output_bin_counts = base_output_counts\n'
           '    for prev_pos in tl.range(pos):\n'
           '        prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)\n'
           '        token_match = block == prev_token\n'
           '        output_bin_counts = output_bin_counts + token_match.to(tl.int32)\n',
           '    output_bin_counts = base_output_counts\n')]),
 'J12': ('v1/worker/gpu/spec_decode/rejection_sampler_utils.py',
         [('        residual_logits = tl.where(\n'
           '            block != rejected_draft_token,\n'
           '            target_logits,\n'
           '            float("-inf"),\n'
           '        ).to(tl.float32)\n',
           '        residual_logits = target_logits\n')]),
 'J13': ('v1/worker/gpu/sample/sampler.py',
         [('        # Apply temperature in place.\n'
           '        self.sampling_states.apply_temperature(\n'
           '            logits, expanded_idx_mapping, idx_mapping_np\n'
           '        )\n'
           '\n'
           '        # Apply min_p in place.\n'
           '        self.sampling_states.apply_min_p(logits, expanded_idx_mapping, '
           'idx_mapping_np)\n',
           '        # Apply min_p in place.\n'
           '        self.sampling_states.apply_min_p(logits, expanded_idx_mapping, '
           'idx_mapping_np)\n'
           '\n'
           '        # Apply temperature in place.\n'
           '        self.sampling_states.apply_temperature(\n'
           '            logits, expanded_idx_mapping, idx_mapping_np\n'
           '        )\n')]),
 'J14': ('v1/worker/gpu/sample/bad_words.py',
         [('input_ids_ptr + cur_req_first_pos + spec_offset + 1)',
           'input_ids_ptr + cur_req_first_pos + spec_offset)'),
          ('            # input_ids at local position 0 is the last committed token;\n'
           '            # draft tokens start at local position 1.\n',
           '')]),
 'J15': ('v1/worker/gpu/sample/states.py',
         [('do_top_k = np.any(top_k_np != self.vocab_size)',
           'do_top_k = not np.all(top_k_np == self.vocab_size)')]),
 'J16': ('v1/worker/gpu/sample/bad_words.py',
         [('        actual_pos = effective_len - prefix_len + i\n',
           '        actual_pos = effective_len - prefix_len + i - 1\n')])}


def package_root():
    spec = importlib.util.find_spec("vllm")
    assert spec is not None and spec.submodule_search_locations
    return list(spec.submodule_search_locations)[0]


def main():
    assert len(sys.argv) in (2, 3), "usage: plant.py <ID> [root]"
    name = sys.argv[1]
    assert name in EDITS, "unknown ID"
    root = sys.argv[2] if len(sys.argv) == 3 else package_root()
    rel, pairs = EDITS[name]
    path = os.path.join(root, rel)
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    for old, new in pairs:
        assert text.count(old) == 1, "expected exactly one match"
        text = text.replace(old, new)
    compile(text, path, "exec")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    print("PLANTED " + name)


if __name__ == "__main__":
    main()
