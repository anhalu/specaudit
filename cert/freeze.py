"""Frozen network, smoke. See frozen-network/method-and-rule.md.
FR_STEP=record: run the real model, keep R score rows (16-bit, as the head gave them) of random steps, write them into a one-layer checkpoint; then run the checks. FR_STEP=check: only the checks, on a checkpoint that exists.
The engine is unmodified. One wrapper around Sampler.forward copies the incoming scores while ST["keep"] is a list, and does nothing else. The filter is replaced only where the real model needs a correct one on a faulty release (stated in the log)."""
import os, sys, json, time, math, gc
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch, numpy as np
from safetensors.torch import save_file, load_file
from vllm.v1.sample import sampler as SM
from vllm.v1.sample.ops import topk_topp_sampler as M
ST = dict(keep=None, exact=False); OLD, FILTER, EXACT = SM.Sampler.forward, M.apply_top_k_top_p, getattr(M, "apply_top_k_top_p_pytorch", M.apply_top_k_top_p)      # 0.16.0 has the exact version only
SET = {"T0.7 p0.9 m0.1": (.7, .9, 0, .1), "T0.6 p0.95 k20 (Qwen3 card)": (.6, .95, 20, 0)}
DIR = os.environ["FR_DIR"]; R, H = 4096, 4096; Q0 = os.environ.get("FR_MODEL", "MODELS/Qwen3-0.6B")


def forward(self, logits, sampling_metadata, *a, **k):
    if ST.get("pick") is not None:                                     # scores of chosen steps while the answers are written, one token at a time
        for i, g in sampling_metadata.generators.items():
            sd = g.initial_seed(); j = ST["n"].get(sd, 0); ST["n"][sd] = j + 1
            if (sd, j) in ST["pick"]: ST["pick"][sd, j] = logits[i].clone().cpu()
    if ST["keep"] is not None: ST["keep"].append(([sampling_metadata.generators[i].initial_seed() for i in range(len(logits))], logits.clone()))
    return OLD(self, logits, sampling_metadata, *a, **k)


def engine(model, B, tokens, mem, **k):
    from vllm import LLM
    return LLM(model=model, dtype="bfloat16", max_num_seqs=B, max_num_batched_tokens=max(tokens, 8192), gpu_memory_utilization=mem, enable_prefix_caching=False, seed=0, **k)


def drop(x):
    from vllm.distributed import cleanup_dist_env_and_memory
    del x; gc.collect(); cleanup_dist_env_and_memory(); torch.cuda.empty_cache()


def one(llm, prompts, seeds, s, B, order):
    """One token for each prompt; the order decides who shares a batch."""
    from vllm import SamplingParams
    T, p, k, m = SET[s]; o = np.array(order); out = np.zeros(len(prompts), np.int64)
    r = llm.generate([{"prompt_token_ids": list(prompts[i])} for i in o], [SamplingParams(temperature=T, top_p=p, top_k=k or -1, min_p=m, seed=int(seeds[i]), max_tokens=1, ignore_eos=True, detokenize=False) for i in o], use_tqdm=False)
    out[o] = [x.outputs[0].token_ids[0] for x in r]; return out


def build(path, S):
    os.makedirs(path, exist_ok=True); V = S.shape[1]; rt = int(math.isqrt(H)); assert rt * rt == H and math.log2(rt).is_integer() and len(S) <= H
    b = torch.bfloat16; n, d = 32, H // 32; p = "model.layers.0."; assert ((S / rt) * rt == S).all()
    E = torch.zeros(V, H, dtype=b); E[torch.arange(V), torch.arange(V) % R] = 1; L = torch.zeros(V, H, dtype=b); L[:, :R] = (S / rt).T
    T = {"model.embed_tokens.weight": E, "lm_head.weight": L, "model.norm.weight": torch.ones(H, dtype=b), p + "input_layernorm.weight": torch.ones(H, dtype=b), p + "post_attention_layernorm.weight": torch.ones(H, dtype=b)}
    qk = torch.zeros(H, H, dtype=b); qk[torch.arange(n) * d] = 1          # the norm of queries and keys has eps 0 too: one constant entry per head; the values are zero, so attention adds zero
    for k in "qk": T[f"{p}self_attn.{k}_proj.weight"] = qk.clone(); T[f"{p}self_attn.{k}_norm.weight"] = torch.ones(d, dtype=b)
    for k in "vo": T[f"{p}self_attn.{k}_proj.weight"] = torch.zeros(H, H, dtype=b)
    T[p + "mlp.gate_proj.weight"] = torch.zeros(64, H, dtype=b); T[p + "mlp.up_proj.weight"] = torch.zeros(64, H, dtype=b); T[p + "mlp.down_proj.weight"] = torch.zeros(H, 64, dtype=b)
    save_file({k: v.contiguous() for k, v in T.items()}, path + "/model.safetensors", metadata={"format": "pt"})
    json.dump(dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", hidden_size=H, head_dim=d, intermediate_size=64, num_hidden_layers=1, num_attention_heads=n, num_key_value_heads=n, vocab_size=V, rms_norm_eps=0.0, max_position_embeddings=4096, rope_theta=10000.0,
      attention_bias=False, use_sliding_window=False, max_window_layers=1, eos_token_id=151645, bos_token_id=151643, tie_word_embeddings=False, torch_dtype="bfloat16", hidden_act="silu"), open(path + "/config.json", "w"))


def required(S, rows, seeds, s, chunk=128):
    """The written rule in float64 and the engine's noise for the seed -> the token that must come. sure = no other token is within 1e-5 of winning, and no token lies within 1e-5 of a filter's edge."""
    T, p, k, m = SET[s]; Y, OK, NEAR = [], [], []
    for a in range(0, len(rows), chunk):
        z = S[rows[a:a + chunk]].cuda().float().double() / T; q = z.softmax(1); edge = torch.zeros(len(z), dtype=torch.bool, device="cuda")
        keep = torch.ones_like(q, dtype=torch.bool)
        if m: c = q.max(1, keepdim=True).values * m; keep &= q >= c; edge |= ((q - c).abs() < 1e-5 * c).any(1)
        srt, ix = torch.where(keep, q, 0.).sort(dim=1, descending=True, stable=True)
        if k: srt = srt.masked_fill(srt < srt[:, k - 1:k], 0.)              # ties with the k-th stay, as in vLLM's sort version
        srt = srt / srt.sum(1, keepdim=True)
        before = srt.cumsum(1) - srt; kk = (before < p) & (srt > 0); edge |= (((before - p).abs() < 1e-5) & (srt > 0)).any(1)
        kept = torch.zeros_like(keep).scatter(1, ix, kk); nk = kk.sum(1); tie = (srt.gather(1, (nk - 1)[:, None]) == srt.gather(1, nk[:, None].clamp(max=srt.shape[1] - 1)))[:, 0] & (nk < srt.shape[1]) & (srt.gather(1, nk[:, None].clamp(max=srt.shape[1] - 1))[:, 0] > 0); edge |= tie
        e = torch.empty(len(z), z.shape[1], dtype=torch.float32, device="cuda")
        for i, sd in enumerate(seeds[a:a + chunk]): g = torch.Generator(device="cuda"); g.manual_seed(int(sd)); e[i].exponential_(generator=g)
        w = torch.where(kept, q, 0.) / e.double(); t = w.topk(2, dim=1); Y.append(t.indices[:, 0].cpu()); OK.append((~edge & (t.values[:, 1] < t.values[:, 0] * (1 - 1e-5))).cpu())
        surv = keep if not k else torch.zeros_like(keep).scatter(1, ix, srt > 0); NEAR.append(surv[:, :8192].any(1).cpu())
    return torch.cat(Y).numpy(), torch.cat(OK).numpy(), torch.cat(NEAR).numpy()


def main():
    from vllm import SamplingParams, __version__ as V; SM.Sampler.forward = forward; OUT = os.environ["OUT"]; F = open(OUT + "/frozen.jsonl", "a"); T0 = time.time(); step = 0
    def say(**r): r = dict(version=V, **r); print("RESULT " + json.dumps(r), flush=True); F.write(json.dumps(r) + "\n"); F.flush()
    def tick(ph, n, of): print("::progress:: " + json.dumps(dict(phase=ph, step=n, of=of, unit="parts", t=round(time.time() - T0))), flush=True)
    RNG = np.random.RandomState(5)
    if os.environ["FR_STEP"] == "noise":            # the real model on a clean build: how much do the scores and the draws move with the company in the batch?
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(Q0); tick("noise", 0, 2); G = [json.loads(l)["q"] for l in open(os.path.dirname(os.path.abspath(__file__)) + "/gsm8k_test512.jsonl")]; s = list(SET)[0]
        P = [t(t.apply_chat_template([{"role": "user", "content": x + "\nPlease reason step by step, and put your final answer within \\boxed{}."}], add_generation_prompt=True, tokenize=False, enable_thinking=False), add_special_tokens=False).input_ids for x in G]
        llm = engine(Q0, 256, 65536, .5, max_model_len=1024); sp = lambda: [SamplingParams(temperature=.7, top_p=.9, min_p=.1, seed=1000 + i, max_tokens=512, detokenize=False) for i in range(len(P))]
        A = [list(x.outputs[0].token_ids) for x in llm.generate([{"prompt_token_ids": x} for x in P], sp(), use_tqdm=False)]; steps = [(i, j) for i, a in enumerate(A) for j in range(len(a))]; pick = [steps[i] for i in RNG.choice(len(steps), R, replace=False)]
        ST["pick"] = {(1000 + i, j): None for i, j in pick}; ST["n"] = {}; A2 = [list(x.outputs[0].token_ids) for x in llm.generate([{"prompt_token_ids": x} for x in P], sp(), use_tqdm=False)]; assert A == A2, "same batches, other answers"
        D = torch.stack([ST["pick"][1000 + i, j] for i, j in pick]); ST["pick"] = None; ctx = [P[i] + A[i][:j] for i, j in pick]; sd = np.arange(R) + 10 ** 6; tick("noise", 1, 2)
        def rows(waves):
            ST["keep"] = []; [one(llm, [ctx[i] for i in w], sd[w], s, 256, np.arange(len(w))) for w in waves]; X = torch.zeros(R, D.shape[1], dtype=D.dtype)
            for q, z in ST["keep"]: X[torch.tensor(q) - 10 ** 6] = z.cpu()
            ST["keep"] = None; return X
        full = rows([np.arange(a, min(R, a + 256)) for a in range(0, R, 256)]); cut = []; a = 0
        while a < R: n = int(RNG.choice([1, 2, 8, 32, 64, 128])); cut.append(np.arange(a, min(R, a + n))); a += n
        mixed = rows(cut); y, ok, _ = required(full, np.arange(R), sd, s)
        for nm, X in (("written one token at a time, against one full prompt", D), ("batches of 1 to 128, against batches of 256", mixed)):
            y2, ok2, _ = required(X, np.arange(R), sd, s); u = ok & ok2; say(what="real model, noise: " + nm, setting=s, contexts=R, rows_equal=round(float((X == full).all(1).float().mean()), 4), largest_change=round(float((X.float() - full.float()).abs().max()), 3), draws_differ=int(((y != y2) & u).sum()), of=int(u.sum()), per_1000=round(1000 * float(((y != y2) & u).sum()) / int(u.sum()), 2))
        tick("noise", 2, 2); return
    if os.environ["FR_STEP"] == "record":
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(Q0); tick("record", 0, 3); G = [json.loads(l)["q"] for l in open(os.path.dirname(os.path.abspath(__file__)) + "/gsm8k_test512.jsonl")]
        P = [t(t.apply_chat_template([{"role": "user", "content": x + "\nPlease reason step by step, and put your final answer within \\boxed{}."}], add_generation_prompt=True, tokenize=False, enable_thinking=False), add_special_tokens=False).input_ids for x in G]
        llm = engine(Q0, 256, 65536, .5, max_model_len=1024); M.apply_top_k_top_p = lambda z, k, p: (EXACT if ST["exact"] else FILTER)(z, k, p); ST["exact"] = True
        o = llm.generate([{"prompt_token_ids": x} for x in P], [SamplingParams(temperature=.7, top_p=.9, min_p=.1, seed=1000 + i, max_tokens=512, detokenize=False) for i in range(len(P))], use_tqdm=False); A = [list(x.outputs[0].token_ids) for x in o]
        steps = [(i, j) for i, a in enumerate(A) for j in range(len(a))]; pick = [steps[i] for i in RNG.choice(len(steps), R, replace=False)]; ctx = [P[i] + A[i][:j] for i, j in pick]; sd = np.arange(R) + 10 ** 6; tick("record", 1, 3)
        rows = []; draws = []; s = list(SET)[0]
        for order in (np.arange(R), np.random.RandomState(9).permutation(R)):
            ST["keep"] = []; draws.append(one(llm, ctx, sd, s, 256, order)); X = None
            for seeds, z in ST["keep"]:
                if X is None: X = torch.zeros(R, z.shape[1], dtype=z.dtype)
                X[torch.tensor(seeds) - 10 ** 6] = z.cpu()
            sizes = [len(z) for _, z in ST["keep"]]; ST["keep"] = None; rows.append(X)
        S = rows[0]; assert (S.bfloat16().float() == S.float()).all(), S.dtype; S = S.bfloat16(); y, ok, _ = required(S, np.arange(R), sd, s)
        say(what="real model, correct filter, two batch orders", setting=s, contexts=R, tokens_of_answers=len(steps), rows_equal=round(float((rows[0] == rows[1]).all(1).float().mean()), 4), largest_change=float((rows[0].float() - rows[1].float()).abs().max()), draws_differ=int((draws[0] != draws[1]).sum()),
            order1_wrong=int((draws[0] != y)[ok].sum()), order2_wrong=int((draws[1] != y)[ok].sum()), sure=int(ok.sum()), batch_sizes=[min(sizes), max(sizes)])
        for s in SET:           # how often the released filter changes a draw, by one call on each real row
            T_, p_, k_, m_ = SET[s]; c = 0.; n = 0
            for a in range(0, R, 256):
                z = S[a:a + 256].cuda().float() / T_; q = z.softmax(1)
                if m_: z = z.masked_fill(q < q.max(1, keepdim=True).values * m_, -torch.inf)
                kt = torch.full((len(z),), k_, dtype=torch.int32, device="cuda") if k_ else None; pt = torch.full((len(z),), p_, dtype=torch.float32, device="cuda"); x, y2 = EXACT(z.clone(), kt, pt), FILTER(z.clone(), kt, pt); pr = z.double().softmax(1); fa, fb = x.isfinite(), y2.isfinite(); d = 1 - (pr * (fa & fb)).sum(1) / (pr * (fa | fb)).sum(1); c += float(d.sum()); n += int((d > 1e-9).sum())
            say(what="released filter called on the recorded rows", setting=s, rows=R, rows_changed=n, per_1000=round(1000 * c / R, 3))
        M.apply_top_k_top_p = FILTER; tick("record", 2, 3); build(DIR, S); save_file({"S": S}, DIR + "/rows.st"); tick("record", 3, 3); return
    S = load_file(DIR + "/rows.st")["S"]; llm = engine(DIR, 256, 8192, .5, max_model_len=64, skip_tokenizer_init=True); N = 4 * R; who = np.tile(np.arange(R), 4); prompts = [[7, int(i)] for i in who]; seeds = np.arange(N) + 2 * 10 ** 6
    ST["keep"] = []; t1 = time.time(); one(llm, prompts[:R], seeds, list(SET)[0], 256, np.random.RandomState(3).permutation(R)); bad = 0
    for sds, z in ST["keep"]: bad += int((z.float() != S[who[np.array(sds) - 2 * 10 ** 6]].cuda().float()).any(1).sum())
    one_batch = [len(z) for _, z in ST["keep"]]; ST["keep"] = None; say(what="rows that reach the sampler", rows=R, not_equal=bad, dtype=str(z.dtype), batch_sizes=[min(one_batch), max(one_batch)])
    for n, s in enumerate(SET):
        tick("check", n, len(SET)); t1 = time.time(); a = one(llm, prompts, seeds, s, 256, np.arange(N)); t2 = time.time(); b = one(llm, prompts, seeds, s, 256, np.random.RandomState(4).permutation(N)); y, ok, near = required(S, who, seeds, s); w = (a != y) & ok
        say(what="frozen network", setting=s, draws=N, sure=int(ok.sum()), wrong=int(w.sum()), per_1000=round(1000 * float(w.sum()) / int(ok.sum()), 3), wrong_unsure=int(((a != y) & ~ok).sum()), orders_differ=int((a != b).sum()), near=[int((w & near).sum()), int((ok & near).sum())], far=[int((w & ~near).sum()), int((ok & ~near).sum())], seconds=round(t2 - t1, 1))
        np.savez_compressed(f"{OUT}/draws_{n}.npz", a=a, b=b, y=y, ok=ok, near=near, seeds=seeds, row=who)
    tick("check", len(SET), len(SET))


if __name__ == "__main__": main()
