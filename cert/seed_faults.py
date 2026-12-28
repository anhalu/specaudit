"""Seed one small state fault into the vLLM installed in THIS container (never the cluster or the image), before the server starts.
lag1: penalties read a history that lacks the newest output token. early1 / late1: min_tokens is released one step early / late.
lag1add: like lag1, but only for the additive penalties (frequency, presence); repetition stays correct."""
import os, sys, vllm
F = sys.argv[1]; D = os.path.join(os.path.dirname(vllm.__file__), "v1/worker/gpu/sample")


def sub(name, old, new):
    p = os.path.join(D, name); s = open(p).read(); assert s.count(old) == 1, (name, s.count(old)); open(p, "w").write(s.replace(old, new))


if F == "lag1":
    call = "        apply_penalties(\n            logits,\n            ctx.expanded_idx_mapping,"
    sub("penalties.py", call, """        assert ctx.input_ids.shape[0] == len(ctx.idx_mapping_np), "seeded fault supports non-speculative steps only"
        _r = torch.from_numpy(ctx.idx_mapping_np.astype("int64")).to(logits.device); _t = ctx.input_ids.long()
        _p = torch.from_numpy(self.req_states.prompt_len.np[ctx.idx_mapping_np].astype("int64")).to(logits.device)
        _m = (ctx.pos.long() >= _p).to(self.output_bin_counts.dtype)
        self.output_bin_counts.index_put_((_r, _t), -_m, accumulate=True)
""" + call)
    sub("penalties.py", "            self.output_bin_counts,\n        )\n        return logits", "            self.output_bin_counts,\n        )\n        self.output_bin_counts.index_put_((_r, _t), _m, accumulate=True)\n        return logits")
elif F == "lag1add":
    sub("penalties.py", "    # Apply frequency penalties.\n    logits -= freq_penalty * output_bin_counts\n    # Apply presence penalties.\n    logits -= pres_penalty * output_bin_mask\n",
        "    _new = tl.load(token_ids_ptr + token_idx)  # newest token; a prompt token has count 0, hence the clamp\n    _old = tl.maximum(output_bin_counts - (block == _new).to(tl.int32), 0)\n    logits -= freq_penalty * _old\n    logits -= pres_penalty * (_old > 0)\n")
elif F in ("early1", "late1"):
    sub("logit_bias.py", "min_len = prompt_len + min_tokens\n", f"min_len = prompt_len + min_tokens + ({'-1' if F == 'early1' else '1'} if min_tokens > 0 else 0)\n")
else: raise SystemExit("unknown fault " + F)
print("SEEDED", F, flush=True)
