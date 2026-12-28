import ast
import importlib.util
import pathlib
import sys

EDITS = {'K01': [('srt/sampling/sampling_params_pool.py',
          '        top_ks = [min(p.top_k, TOP_K_ALL) for p in params]\n',
          '        top_ks = [p.top_k if p.top_k < TOP_K_ALL else TOP_K_ALL for p in params]\n')],
 'K02': [('srt/sampling/sampling_pipeline.py',
          '    rows_per_request = 1 if rows is None else rows.width\n'
          '    apply_logit_bias(logits, sampling_info, rows_per_request=rows_per_request)\n',
          '    apply_logit_bias(\n'
          '        logits, sampling_info, rows_per_request=rows.width if rows is not None else 1\n'
          '    )\n')],
 'K03': [('srt/layers/sampler.py',
          '                    if sampling_info.facts.need_top_p:\n'
          '                        probs = request_top_p_renorm(\n'
          '                            probs,\n'
          '                            sampling_info.top_ps,\n'
          '                            sampling_info,\n'
          '                            top_p_renorm_prob,\n'
          '                        )\n'
          '                    if sampling_info.facts.need_top_k:\n'
          '                        probs = top_k_renorm_prob(probs, sampling_info.top_ks)\n'
          '                    batch_next_token_ids',
          '                    if sampling_info.facts.need_top_k:\n'
          '                        probs = top_k_renorm_prob(probs, sampling_info.top_ks)\n'
          '                    if sampling_info.facts.need_top_p:\n'
          '                        probs = request_top_p_renorm(\n'
          '                            probs,\n'
          '                            sampling_info.top_ps,\n'
          '                            sampling_info,\n'
          '                            top_p_renorm_prob,\n'
          '                        )\n'
          '                    batch_next_token_ids')],
 'K04': [('srt/sampling/sampling_params_pool.py',
          '        if self.penalties is None:\n'
          '            return self\n'
          '        return self._replace(penalties=self.penalties.for_another_launch())\n',
          '        return self\n')],
 'K05': [('srt/layers/sampler.py',
          '            if sampling_info.sampling_seeds is not None:\n'
          '                # Seeded draws must not',
          '            if self.enable_deterministic:\n                # Seeded draws must not')],
 'K06': [('srt/sampling/sampling_batch_info.py',
          '            or self.penalties\n            or self.logit_bias\n',
          '            or self.penalties\n')],
 'K07': [('srt/sampling/sampling_params_pool.py',
          'need_top_p=bool(self.uses_top_p_host[slots].any()),',
          'need_top_p=bool(self.uses_top_p_host[slots].all()),')],
 'K08': [('srt/sampling/penalties.py',
          '            if req.penalty_index is not None:\n                self.pending_init',
          '            if req.penalty_index is not None and len(req.output_ids) > 0:\n'
          '                self.pending_init')],
 'K09': [('srt/sampling/sampling_pipeline.py',
          '            info.penalties.commit(\n'
          '                accept.accept_tokens(), accept_mask=accept.accept_mask()\n'
          '            )\n',
          '            last = (accept.accept_lens - 1).to(torch.int64)[:, None]\n'
          '            info.penalties.commit(accept.accept_tokens().gather(1, last))\n')],
 'K10': [('srt/speculative/eagle_utils.py',
          '    coins = torch.rand_like(candidates, dtype=torch.float32, device=device)\n',
          '    coins = torch.rand(candidates.shape, dtype=torch.float32, device=device)\n')],
 'K11': [('srt/sampling/penalties.py',
          '        (req.sampling_params.stop_token_ids or set())\n'
          '        | (req.eos_token_ids or set())\n',
          '        (req.eos_token_ids or set())\n')],
 'K12': [('srt/sampling/penalties.py',
          '            if req.penalty_index is not None:\n'
          '                self.pending_init[req.penalty_index] = list(req.output_ids)\n',
          '            index = req.penalty_index\n'
          '            if index is not None:\n'
          '                self.pending_init[index] = list(req.output_ids)\n')],
 'K13': [('srt/sampling/sampling_pipeline.py',
          '            penalties.apply_verify(logits, rows)\n',
          '            penalties.apply(logits, rows.width)\n'),
         ('srt/sampling/penalties.py',
          '    def apply(self, logits: torch.Tensor) -> None:\n'
          '        additive, scaling = self.logit_penalties()\n'
          '        if additive is not None:\n'
          '            logits.add_(additive)\n'
          '        if scaling is not None:\n'
          '            apply_scaling_penalties(logits, scaling)\n',
          '    def apply(self, logits: torch.Tensor, rows_per_request: int = 1) -> None:\n'
          '        additive, scaling = self.logit_penalties()\n'
          '        if rows_per_request > 1:\n'
          '            logits = logits.unflatten(0, (-1, rows_per_request))\n'
          '            additive = None if additive is None else additive[:, None, :]\n'
          '            scaling = None if scaling is None else scaling[:, None, :]\n'
          '        if additive is not None:\n'
          '            logits.add_(additive)\n'
          '        if scaling is not None:\n'
          '            apply_scaling_penalties(logits, scaling)\n')],
 'K14': [('srt/speculative/eagle_utils.py',
          '    coins_for_final_sampling = torch.rand(\n'
          '        (candidates.shape[0],), dtype=torch.float32, device=device\n'
          '    )\n'
          '    return coins, coins_for_final_sampling\n',
          '    coins_for_final_sampling = coins[:, 0].contiguous()\n'
          '    return coins, coins_for_final_sampling\n')],
 'K15': [('srt/sampling/sampling_params_pool.py',
          '        seed = 42 if deterministic else (req.filler_seed or 0)\n',
          '        seed = 42\n')],
 'K16': [('srt/speculative/eagle_utils.py',
          '    """Apply top-p to the original distribution before top-k renormalization."""\n'
          '    if sampling_info.facts.need_top_p:\n'
          '        probs = request_top_p_renorm(\n'
          '            probs,\n'
          '            torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),\n'
          '            sampling_info,\n'
          '            top_p_renorm_prob,\n'
          '        )\n'
          '        maybe_detect_nan(probs, "verify: target_probs after top_p_renorm")\n'
          '    if sampling_info.facts.need_top_k:\n'
          '        probs = top_k_renorm_prob(\n'
          '            probs,\n'
          '            torch.repeat_interleave(sampling_info.top_ks, draft_token_num, dim=0),\n'
          '        )\n'
          '        maybe_detect_nan(probs, "verify: target_probs after top_k_renorm")\n'
          '    return probs\n',
          '    """Apply each request\'s top-k and top-p to its verify rows."""\n'
          '    if sampling_info.facts.need_top_k:\n'
          '        probs = top_k_renorm_prob(\n'
          '            probs,\n'
          '            torch.repeat_interleave(sampling_info.top_ks, draft_token_num, dim=0),\n'
          '        )\n'
          '        maybe_detect_nan(probs, "verify: target_probs after top_k_renorm")\n'
          '    if sampling_info.facts.need_top_p:\n'
          '        probs = request_top_p_renorm(\n'
          '            probs,\n'
          '            torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),\n'
          '            sampling_info,\n'
          '            top_p_renorm_prob,\n'
          '        )\n'
          '        maybe_detect_nan(probs, "verify: target_probs after top_p_renorm")\n'
          '    return probs\n')]}


def package_root():
    spec = importlib.util.find_spec("sglang")
    return pathlib.Path(list(spec.submodule_search_locations)[0])


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in EDITS:
        sys.exit("usage: python3 plant.py <ID> [root]")
    root = pathlib.Path(sys.argv[2]) if len(sys.argv) == 3 else package_root()
    texts = {}
    for name, old, new in EDITS[sys.argv[1]]:
        path = root / name
        text = texts[path] if path in texts else path.read_text(encoding="utf-8")
        assert text.count(old) == 1, "source text does not match"
        texts[path] = text.replace(old, new)
    for text in texts.values():
        ast.parse(text)
    for path, text in texts.items():
        path.write_text(text, encoding="utf-8")
    print("PLANTED", sys.argv[1])


if __name__ == "__main__":
    main()
