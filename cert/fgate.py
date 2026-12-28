"""Frozen-network gate, smoke 2. The engine is unmodified: vllm.LLM on the frozen checkpoint, no wrapper.
Every request has a seed or is greedy, so the written rule gives ONE token for every step. For each faulty rule of a small library we also compute the token that it would give.
wrong = the engine's token is not the required one. witness(f) = steps at which faulty rule f would give another token: what this test would have shown, had the build had fault f. named(f) = wrong steps at which the engine returned exactly the token of f."""
import os, sys, json, time, math, random
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch, numpy as np
from safetensors.torch import load_file
DIR = os.environ["FR_DIR"]; STOPS = [151645, 151643]; R = 4096; INF = float("inf"); SGL = False
FAULTS = ["no freq", "no pres", "no rep", "no mint", "no bias", "no topk", "no topp", "no minp", "no temperature", "mint one too long", "mint one too short", "penalties lag one token", "rep skips the prompt", "top-p before min-p", "least token lost", "top-k one too many"]


def requests(S, seed, n, only=None):
    """Waves: only sampled requests; the same with one greedy request; everything mixed. Tokens that parameters name are likely ones in the first row."""
    r = random.Random(seed); W = []; top = S.float().topk(12, dim=1).indices.tolist(); k = 0
    while k < n:
        kind = r.choice(["sampled", "one greedy", "mixed"]); size = r.choice([16, 256]); w = []
        for i in range(size):
            row = r.randrange(R); c = top[row]; g = (kind == "one greedy" and i == 0) or (kind == "mixed" and r.random() < .4); mx = r.choice([4, 8, 16, 24]); q = dict(kind=kind, size=size, wave=len(W), max=mx, T=0. if g else r.choice([1., .7, .6, .3]), seed=None if g else r.randrange(1, 2 ** 31))
            for f in r.sample(["freq", "pres", "rep", "mint", "bias", "topk", "topp", "minp", "stop"], r.choice([0, 1, 1, 2, 2, 3, 4])) if not only else only:
                if f == "freq": q[f] = r.choice([.4, .9, 1.6, -.5])
                elif f == "pres": q[f] = r.choice([.4, .9, 1.6, -.5])
                elif f == "rep": q[f] = r.choice([1.1, 1.3, 1.7, .8])
                elif f == "mint": q[f] = r.randint(1, mx)
                elif f == "bias": q[f] = {t: r.choice([2.9, 6.1, -1.3, -3.7, -100.]) for t in r.sample(c[:6], r.choice([1, 2, 3]))}
                elif f == "topk": q[f] = r.choice([1, 2, 4, 20, 40])
                elif f == "topp": q[f] = r.choice([.5, .8, .9, .95])
                elif f == "minp": q[f] = r.choice([.05, .1, .2])
                elif f == "stop": q[f] = r.sample(c[:6], 2)
                elif f == "lift": e = r.choice(STOPS); q["bias"] = {e: round(float(S[row].float().max() - S[row][e].float()) + r.choice([-.5, .5, 1.5]), 3)}      # an end token joins the race: the score stays real, the request makes the rare case
                elif f == "badw": a = [int(S[t % R].float().argmax()) for t in c[:4]]; q[f] = r.sample([[c[0]], [c[1]], [c[0], a[0]], [c[1], a[1]], [c[2], a[2]], [a[0], int(S[a[0] % R].float().argmax())], [a[1], int(S[a[1] % R].float().argmax())]], 2)
            if g: [q.pop(f, 0) for f in ("topk", "topp", "minp")]
            q["prompt"] = [r.choice(c) if r.random() < .5 else r.randrange(150000) for _ in range(r.choice([1, 4, 12]))] + [row]; w.append(q)
        W.append(w); k += size
    return W


def bans(Q, outs, V, lag=0):
    """Tokens that would complete a blocked phrase after the answer so far."""
    m = torch.zeros(len(Q), V, dtype=torch.bool)
    for i, (q, o) in enumerate(zip(Q, outs)):
        o = o[:len(o) - lag] if lag else o
        for w in q.get("badw", []):
            if len(o) >= len(w) - 1 and o[len(o) - len(w) + 1:] == w[:-1]: m[i, w[-1]] = True
    return m.cuda()


def noise_kernel():
    from vllm.triton_utils import tl, triton
    @triton.jit
    def kern(out, seeds, pos, V, stride, BLOCK: tl.constexpr):
        i, j = tl.program_id(0), tl.program_id(1); b = j * BLOCK + tl.arange(0, BLOCK); u = tl.rand(tl.randint(tl.load(seeds + i), tl.load(pos + i)), b); u = tl.maximum(u, 1.1754943508222875e-38); tl.store(out + i * stride + b, -tl.log(-tl.log(u)), mask=b < V)
    def f(seeds, pos, V):
        o = torch.empty(len(seeds), V, device="cuda"); kern[(len(seeds), triton.cdiv(V, 1024))](o, seeds, pos, V, o.stride(0), BLOCK=1024); return o
    return f


def hashed(seeds, pos, V, raw=False):
    """vLLM 0.35: murmur3 of (seed, position, token) -> uniform -> -log(-log(1 - u)). Written in torch from the definition."""
    M = 0xFFFFFFFF; rot = lambda v, r: ((v << r) | (v >> (32 - r))) & M; tok = torch.arange(V, device="cuda")[None]
    def mix(h, k): k = (k * 0xCC9E2D51) & M; k = (rot(k, 15) * 0x1B873593) & M; h = rot(h ^ k, 13); return (h * 5 + 0xE6546B64) & M
    h = torch.zeros(len(seeds), 1, dtype=torch.int64, device="cuda")
    for k in (seeds & M, (seeds >> 32) & M, pos & M): h = mix(h, k[:, None])
    h = mix(h, tok) ^ 16; h ^= h >> 16; h = (h * 0x85EBCA6B) & M; h ^= h >> 13; h = (h * 0xC2B2AE35) & M; h ^= h >> 16
    return h if raw else -torch.log(-torch.log1p(-(h.double() + .5) / 2 ** 32))


def rule(x, q, s, cnt, inp, lag, ismint, fault=None):
    """vLLM's written rule in float64: scores -> log of the kept probabilities. Everything per row."""
    F = lambda n: fault == n; T, fr, pr, rp, mt, tk, tp, mp = (q[k] for k in ("T", "freq", "pres", "rep", "mint", "topk", "topp", "minp")); T = torch.where(T > 0, torch.ones_like(T), T) if F("no temperature") else T
    y = x + (0 if F("no bias") else q["bias"]); c = lag if F("penalties lag one token") else q["shift"] if F("penalties shifted by one") else q["first"] if F("penalties replace the first token") else cnt; h = c > 0; m = h if F("rep skips the prompt") or SGL else h | inp
    if SGL:                                                          # SGLang: frequency and presence, then repetition (generated tokens only), then the bias
        y = x if F("no freq") else x - fr * c
        if not F("no pres"): y = y - pr * h
        if not F("no rep"): y = torch.where(m, torch.where(y > 0, y / rp, y * rp), y)
        y = y + (0 if F("no bias") else q["bias"])
    if not SGL:
        if not F("no rep"): y = torch.where(m, torch.where(y > 0, y / rp, y * rp), y)
        if not F("no freq"): y = y - fr * c
        if not F("no pres"): y = y - pr * h
    if not F("no mint"):
        held = q["stop"]                                             # the tokens that a minimum length holds back
        if fault and fault.startswith("mint forgets"): held = held.clone(); own = held.clone(); own[:, STOPS] = False; held = held & own.logical_not() if fault.endswith("own stops") else held; [held.__setitem__((slice(None), t), False) for t, w in zip(STOPS, ("first", "second")) if w in fault]
        y = torch.where(held & (s < mt + (1 if F("mint one too long") else -1 if F("mint one too short") else 0) * ismint), -INF, y)
    if "ban" in q and not F("no blocked phrase"): y = torch.where(q["banlag"] if F("blocked phrase one token late") else q["ban"], -INF, y)
    z = y / torch.where(T > 0, T, 1.); z = z - z.max(1, keepdim=True).values; e = z.exp(); keep = torch.isfinite(z); edge = torch.zeros(len(z), dtype=torch.bool, device=z.device)
    def minp(keep):
        nonlocal edge
        edge |= ((e - mp).abs() < 1e-5 * mp).any(1) & (mp[:, 0] > 0); return keep & (e >= mp)
    def nucleus(keep):
        nonlocal edge
        v, ix = torch.where(keep, e, 0.).sort(dim=1, descending=True, stable=True); K = torch.where(tk < v.shape[1], tk + (1 if F("top-k one too many") else 0), tk); kth = v.gather(1, K - 1)
        if not F("no topk"): v = torch.where(v < kth, 0., v)
        v = v / v.sum(1, keepdim=True); b = v.cumsum(1) - v; p = torch.full_like(tp, 9.) if F("no topp") else torch.where(tp < 1, tp, 9.); k = (b < p) & (v > 0); edge |= (((b - p).abs() < 1e-5) & (v > 0)).any(1); n = k.sum(1, keepdim=True)
        nx = v.gather(1, n.clamp(max=v.shape[1] - 1)); edge |= ((v.gather(1, n - 1) == nx) & (nx > 0) & (n < v.shape[1]))[:, 0]
        if F("least token lost"): lost = (tp < 1) & (n == (v > 0).sum(1, keepdim=True)) & (n > 1) & (v.gather(1, n - 1) < v[:, :1]) & ((ix < 8192) & (v > 0)).any(1, keepdim=True); k &= ~(lost & (v == v.gather(1, n - 1)))
        return torch.zeros_like(k).scatter(1, ix, k)
    def sgl(keep):                                                   # SGLang: top-k and top-p look at the whole distribution, min-p comes last
        nonlocal edge
        v, ix = torch.where(keep, e, 0.).sort(dim=1, descending=True, stable=True); v = v / v.sum(1, keepdim=True); b = v.cumsum(1) - v; r = torch.arange(v.shape[1], device=v.device)[None]; K = tk + (1 if F("top-k one too many") else 0) * (tk < v.shape[1]); k = v > 0
        if not F("no topk"): k &= r < K
        if not F("no topp"): k &= (b <= tp) | (tp >= 1); edge |= (((b - tp).abs() < 3e-5) & (tp < 1) & (v > 0)).any(1)
        if not F("no minp"): k &= v >= v[:, :1] * mp; edge |= (((v - v[:, :1] * mp).abs() < 1e-5 * v[:, :1]) & (mp > 0)).any(1)
        return torch.zeros_like(k).scatter(1, ix, k)
    if SGL: keep = sgl(keep)
    elif F("no minp"): keep = nucleus(keep)
    elif F("top-p before min-p"): keep = nucleus(keep); keep = minp(keep)
    else: keep = nucleus(minp(keep))
    return torch.where(keep, z, -INF), edge


def check(S, rows, kind, gen, chunk=96):
    V = S.shape[1]; out = []; SG = S.cuda(); order = sorted(range(len(rows)), key=lambda j: -len(rows[j]["out"]))
    for a in range(0, len(rows), chunk):
        J = order[a:a + chunk]; Q = [rows[j] for j in J]; n = len(Q); g = lambda f, d, t=torch.float64: torch.tensor([q.get(f, d) for q in Q], dtype=t, device="cuda")[:, None]
        q = dict(T=g("T", 1.), freq=g("freq", 0.), pres=g("pres", 0.), rep=g("rep", 1.), mint=g("mint", 0), topk=g("topk", V, torch.long), topp=g("topp", 1.), minp=g("minp", 0.), bias=torch.zeros(n, V, dtype=torch.float64, device="cuda"), stop=torch.zeros(n, V, dtype=torch.bool, device="cuda")); q["stop"][:, STOPS] = True
        cnt = torch.zeros(n, V, dtype=torch.float64, device="cuda"); lag = cnt.clone(); inp = torch.zeros(n, V, dtype=torch.bool, device="cuda"); last = torch.tensor([z["prompt"][-1] for z in Q], device="cuda"); G = {}
        for i, z in enumerate(Q):
            for t, b in z.get("bias", {}).items(): q["bias"][i, t] = b
            q["stop"][i, z.get("stop", [])] = True; inp[i, z["prompt"]] = True
            if z["seed"] and kind == "torch": G[i] = torch.Generator(device="cuda"); G[i].manual_seed(z["seed"])
        seeds = torch.tensor([z["seed"] or 0 for z in Q], device="cuda"); pl = torch.tensor([len(z["prompt"]) for z in Q], device="cuda"); ism = (q["mint"] > 0); used = {f: any(f in z for z in Q) for f in ("freq", "pres", "rep", "mint", "bias", "topk", "topp", "minp")}; Tn = any(z["T"] not in (0, 1) for z in Q); need = dict(zip(FAULTS, [used["freq"], used["pres"], used["rep"], used["mint"], used["bias"], used["topk"], used["topp"], used["minp"], Tn, used["mint"], used["mint"], used["freq"] or used["pres"] or used["rep"], used["rep"], used["topp"] and used["minp"], used["topp"], used["topk"]]))
        for s in range(max(len(z["out"]) for z in Q)):
            m = sum(len(z["out"]) > s for z in Q); cut = lambda d: {k: v[:m] for k, v in d.items()}; qq = cut(q); x = SG[last[:m] % R].double(); tok = torch.tensor([z["out"][s] for z in Q[:m]], device="cuda"); greedy = qq["T"][:, 0] <= 0
            if kind == "torch":
                e = torch.ones(m, V, device="cuda")
                for i in range(m):
                    if i in G: e[i].exponential_(generator=G[i])
                noise = -e.double().log()
            else: noise = (hashed if kind == "hash" else gen)(seeds[:m], pl[:m] + s - 1, V).double()
            noise[greedy] = 0.
            def token(f=None):
                w, edge = rule(x, qq, s, cnt[:m], inp[:m], lag[:m], ism[:m], f); t = (w + noise).topk(2, dim=1); return t.indices[:, 0], (t.values[:, 0] - t.values[:, 1] > 3e-5) & (~edge | greedy)
            y, sure = token(); bad = sure & (tok != y); T = {f: token(f) for f in FAULTS if need[f]}; wit = {f: (sure & u & (t != y)) for f, (t, u) in T.items()}; near = torch.where(torch.isfinite(rule(x, qq, s, cnt[:m], inp[:m], lag[:m], ism[:m], "no topp")[0][:, :8192]).any(1), 1, 0)
            z = dict(j=J[:m], sure=sure.tolist(), bad=bad.tolist(), y=y.tolist(), near=near.tolist(), wit={f: v.nonzero()[:, 0].tolist() for f, v in wit.items()}, named={f: (bad & (T[f][0] == tok)).nonzero()[:, 0].tolist() for f in T}); out.append((s, z))
            ar = torch.arange(m, device="cuda"); lag[:m] = cnt[:m]; cnt[ar, tok] += 1; last = last.clone(); last[:m] = tok
    return out


def main():
    import shutil, glob; from vllm import LLM, SamplingParams, __version__ as V
    OUT = os.environ["OUT"]; F = open(OUT + "/fgate.jsonl", "a"); T0 = time.time(); D = OUT + "/ckpt"; os.makedirs(D, exist_ok=True)
    def say(**r): r = dict(version=V, **r); print("RESULT " + json.dumps(r), flush=True); F.write(json.dumps(r) + "\n"); F.flush()
    def tick(n): print("::progress:: " + json.dumps(dict(phase="fgate", step=n, of=3, unit="parts", t=round(time.time() - T0))), flush=True)
    for f in ("model.safetensors", "config.json"): os.path.exists(D + "/" + f) or os.symlink(DIR + "/" + f, D + "/" + f)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"): shutil.copy("MODELS/Qwen3-0.6B/" + f, D + "/" + f)
    tick(0); S = load_file(DIR + "/rows.st")["S"]; W = requests(S, int(os.environ.get("FG_SEED", "1")), int(os.environ.get("FG_N", "3000"))); llm = LLM(model=D, dtype="bfloat16", max_num_seqs=256, max_model_len=128, max_num_batched_tokens=16384, gpu_memory_utilization=.35, enable_prefix_caching=False, seed=0)
    sp = lambda q: SamplingParams(temperature=q["T"], seed=q["seed"], max_tokens=q["max"], frequency_penalty=q.get("freq", 0.), presence_penalty=q.get("pres", 0.), repetition_penalty=q.get("rep", 1.), min_tokens=q.get("mint", 0), logit_bias=q.get("bias"), top_k=q.get("topk", -1), top_p=q.get("topp", 1.), min_p=q.get("minp", 0.), stop_token_ids=q.get("stop"), detokenize=False)
    plain = [dict(kind="plain", size=64, wave=-1, max=4, T=1., seed=77 + i, prompt=[9, i * 13]) for i in range(64)]; t1 = time.time()
    for w in [plain] + W:
        for q, o in zip(w, llm.generate([{"prompt_token_ids": q["prompt"]} for q in w], [sp(q) for q in w], use_tqdm=False)): q["out"] = list(o.outputs[0].token_ids)
    sec = time.time() - t1; tick(1); rows = [q for w in W for q in w]; json.dump(rows, open(OUT + "/answers.json", "w")); gen = noise_kernel(); fit = {}
    for kind in ("torch", "position", "hash"):                                    # which noise rule does this build use? read from requests without any parameter
        z = check(S, plain, kind, gen); fit[kind] = [sum(sum(x["sure"]) for _, x in z), sum(sum(x["bad"]) for _, x in z)]
    kind = min(fit, key=lambda k: fit[k][1]); say(what="noise rule", chosen=kind, sure_and_wrong=fit, known=fit[kind][1] <= .02 * fit[kind][0]); assert fit[kind][1] <= .02 * fit[kind][0], "this build draws its noise in a way we do not know: no verdict"; t2 = time.time(); Z = check(S, rows, kind, gen); wit = {f: 0 for f in FAULTS}; named = dict(wit); sure = bad = 0; B = []; steps = 0
    for s, z in Z:
        steps += len(z["j"]); sure += sum(z["sure"]); bad += sum(z["bad"])
        for f in z["wit"]: wit[f] += len(z["wit"][f]); named[f] += len(z["named"][f])
        for i in np.where(z["bad"])[0]: q = rows[z["j"][i]]; B.append(dict(j=z["j"][i], s=s, got=q["out"][s], due=z["y"][i], near=z["near"][i], names=[f for f in z["named"] if i in z["named"][f]], q={k: v for k, v in q.items() if k not in ("out", "prompt")}))
    by = {}; [by.__setitem__(b["q"]["kind"], by.get(b["q"]["kind"], 0) + 1) for b in B]; lone = [b for b in B if not b["names"]]
    say(what="frozen gate", requests=len(rows), draws=steps, sure=sure, wrong=bad, by_company=by, wrong_far=sum(1 - b["near"] for b in B), witness=wit, named=named, unnamed=len(lone), engine_seconds=round(sec, 1), check_seconds=round(time.time() - t2, 1)); json.dump(B, open(OUT + "/wrong.json", "w")); [print("EXAMPLE", json.dumps(b)) for b in B[:4] + lone[:6]]; tick(3)


if __name__ == "__main__": main()
