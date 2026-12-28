"""Computed test, smoke 3. See frozen-network/method-and-rule.md, Proposition 4.
1. answers(): run the written rule alone on the frozen rows; per request the required answer and, for each faulty rule, the first step at which it gives another token, and that token.
2. choose(): the fewest requests such that each faulty rule changes at least NEED of them.
3. the engine answers the chosen requests in three kinds of company; compare."""
import os, sys, json, time, random, shutil
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch, numpy as np
from safetensors.torch import load_file
import fgate as G
FAULTS, STOPS, R, INF = G.FAULTS, G.STOPS, G.R, G.INF; NEED = 10


def answers(S, rows, kind, gen, faults=FAULTS, chunk=96):
    V = S.shape[1]; SG = S.cuda(); Z = [None] * len(rows); order = sorted(range(len(rows)), key=lambda j: -rows[j]["max"])
    for a in range(0, len(rows), chunk):
        J = order[a:a + chunk]; Q = [rows[j] for j in J]; n = len(Q); g = lambda f, d, t=torch.float64: torch.tensor([q.get(f, d) for q in Q], dtype=t, device="cuda")[:, None]
        q = dict(T=g("T", 1.), freq=g("freq", 0.), pres=g("pres", 0.), rep=g("rep", 1.), mint=g("mint", 0), topk=g("topk", V, torch.long), topp=g("topp", 1.), minp=g("minp", 0.), bias=torch.zeros(n, V, dtype=torch.float64, device="cuda"), stop=torch.zeros(n, V, dtype=torch.bool, device="cuda")); q["stop"][:, STOPS] = True
        cnt = torch.zeros(n, V, dtype=torch.float64, device="cuda"); lag = cnt.clone(); inp = torch.zeros(n, V, dtype=torch.bool, device="cuda"); last = torch.tensor([z["prompt"][-1] for z in Q], device="cuda"); E = {}; ar = torch.arange(n, device="cuda")
        for i, z in enumerate(Q):
            for t, b in z.get("bias", {}).items(): q["bias"][i, t] = b
            q["stop"][i, z.get("stop", [])] = True; inp[i, z["prompt"]] = True
            if z["seed"] and kind == "torch": E[i] = torch.Generator(device="cuda"); E[i].manual_seed(z["seed"])
        seeds = torch.tensor([z["seed"] or 0 for z in Q], device="cuda"); pl = torch.tensor([len(z["prompt"]) for z in Q], device="cuda"); ism = q["mint"] > 0; mx = torch.tensor([z["max"] for z in Q], device="cuda"); greedy = q["T"][:, 0] <= 0; plast = torch.zeros(n, V, dtype=torch.float64, device="cuda"); plast[ar, last] = 1; q["shift"] = q["first"] = cnt; live = torch.ones(n, dtype=torch.bool, device="cuda"); ok = live.clone()
        out = [[] for _ in Q]; first = [{} for _ in Q]; alt = [{} for _ in Q]
        for s in range(int(mx.max())):
            if not live.any(): break
            x = SG[last % R].double()
            if any("badw" in z for z in Q): q["ban"] = G.bans(Q, out, V); q["banlag"] = G.bans(Q, out, V, 1)
            if kind == "torch":
                e = torch.ones(n, V, device="cuda")
                for i in range(n):
                    if i in E and live[i]: e[i].exponential_(generator=E[i])
                noise = -e.double().log()
            elif kind == "rank": u = G.hashed(seeds, pl + s - 1, V, raw=True).double() / (2 ** 32 - 1); noise = -torch.log((-torch.log(u)).clamp(min=2. ** -32)); del u
            else: noise = (G.hashed if kind == "hash" else gen)(seeds, pl + s - 1, V).double()
            noise[greedy] = 0.
            def token(f=None):
                w, edge = G.rule(x, q, s, cnt, inp, lag, ism, f)
                if kind == "rank":                                   # SGLang keys the noise by the place in the sorted row, so equal scores leave the winner open
                    t = (w + torch.zeros_like(w).scatter_(1, w.argsort(dim=1, descending=True, stable=True), noise)).topk(4, dim=1); alone = (w == w.gather(1, t.indices[:, :1])).sum(1) == 1; return w, t, (t.values[:, 0] - t.values[:, 1] > 3e-5) & ((~edge & alone) | greedy)
                t = (w + noise).topk(4, dim=1); return w, t, (t.values[:, 0] - t.values[:, 1] > 3e-5) & (~edge | greedy)
            w, t, sure = token(); y = t.indices[:, 0]; ok &= sure | ~live
            # ties at the top-k cut: the other reading keeps only some of the equal tokens
            v = torch.where(torch.isfinite(w), w, -INF); kth = v.sort(dim=1, descending=True).values.gather(1, q["topk"] - 1); over = ((v >= kth) & torch.isfinite(v)).sum(1) > q["topk"][:, 0]; tied = over[:, None] & (v.gather(1, t.indices) == kth) & torch.isfinite(t.values)
            for i in ((tied[:, 0]) & live & ~greedy).nonzero()[:, 0].tolist():
                al = []
                for c in range(1, 4):
                    if not torch.isfinite(t.values[i, c]): break
                    al.append(int(t.indices[i, c]))
                    if not tied[i, c]: break
                alt[i][s] = al
            for f in faults:
                if any(f not in d for d in first):
                    tf = token(f)[1].indices[:, 0]
                    for i in ((tf != y) & live).nonzero()[:, 0].tolist(): first[i].setdefault(f, (s, int(tf[i])))
            for i in live.nonzero()[:, 0].tolist(): out[i].append(int(y[i]))
            lag = cnt.clone(); cnt[ar, y] += 1; last = y; q["shift"] = lag + plast; f0 = f0 if s else torch.zeros_like(cnt).scatter_(1, y[:, None], 1.); q["first"] = cnt - f0 + plast; live = live & ~q["stop"][ar, y] & (s + 1 < mx)
        for i, j in enumerate(J): Z[j] = dict(out=out[i], ok=bool(ok[i]), first=first[i], alt=alt[i])
    return Z


def choose(M, length, need=NEED, cols=None):
    """Greedy cover: M[request, fault] = the fault changes the request."""
    M = M.copy(); cols = range(M.shape[1]) if cols is None else cols; keep = np.zeros(M.shape[1], bool); keep[list(cols)] = True; left = np.where(keep, np.minimum(need, M.sum(0)), 0); got = []; free = np.ones(len(M), bool)
    while left.any():
        gain = (M[:, left > 0].sum(1) - length / 1000.) * free; i = int(gain.argmax()); got.append(i); free[i] = False; left = np.maximum(left - M[i], 0)
    return got


def rate(S, T, p, m, reps=8):
    """Share of draws that the lost token changes, on rows S (vocabulary V), with random noise."""
    S = S.cuda().double(); n, V = S.shape; g = torch.Generator(device="cuda"); g.manual_seed(3); bad = tot = 0
    for a in range(0, n, 256):
        x = S[a:a + 256]; k = len(x); c = lambda v, t=torch.float64: torch.full((k, 1), v, dtype=t, device="cuda"); z = torch.zeros(k, V, dtype=torch.float64, device="cuda"); b = torch.zeros(k, V, dtype=torch.bool, device="cuda")
        q = dict(T=c(T), freq=c(0.), pres=c(0.), rep=c(1.), mint=c(0), topk=c(V, torch.long), topp=c(p), minp=c(m), bias=z, stop=b); w0 = G.rule(x, q, 0, z, b, z, c(0) > 0)[0]; w1 = G.rule(x, q, 0, z, b, z, c(0) > 0, "least token lost")[0]
        for _ in range(reps): e = -torch.empty(k, V, dtype=torch.float64, device="cuda").exponential_(generator=g).log(); bad += int(((w0 + e).argmax(1) != (w1 + e).argmax(1)).sum()); tot += k
    return round(1000 * bad / tot, 2)


def main():
    from vllm import LLM, SamplingParams, __version__ as V
    OUT = os.environ["OUT"]; F = open(OUT + "/wgate.jsonl", "a"); T0 = time.time(); D = OUT + "/ckpt"; os.makedirs(D, exist_ok=True); DIR = os.environ["FR_DIR"]
    def say(**r): r = dict(version=V, **r); print("RESULT " + json.dumps(r), flush=True); F.write(json.dumps(r) + "\n"); F.flush()
    def tick(n): print("::progress:: " + json.dumps(dict(phase="wgate", step=n, of=4, unit="parts", t=round(time.time() - T0))), flush=True)
    for f in ("model.safetensors", "config.json"): os.path.exists(D + "/" + f) or os.symlink(DIR + "/" + f, D + "/" + f)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"): shutil.copy("MODELS/Qwen3-0.6B/" + f, D + "/" + f)
    tick(0); S = load_file(DIR + "/rows.st")["S"]; llm = LLM(model=D, dtype="bfloat16", max_num_seqs=256, max_model_len=128, max_num_batched_tokens=16384, gpu_memory_utilization=.35, enable_prefix_caching=False, seed=0)
    sp = lambda q: SamplingParams(temperature=q["T"], seed=q["seed"], max_tokens=q["max"], frequency_penalty=q.get("freq", 0.), presence_penalty=q.get("pres", 0.), repetition_penalty=q.get("rep", 1.), min_tokens=q.get("mint", 0), logit_bias=q.get("bias"), top_k=q.get("topk", -1), top_p=q.get("topp", 1.), min_p=q.get("minp", 0.), stop_token_ids=q.get("stop"), detokenize=False)
    ask = lambda w: [list(o.outputs[0].token_ids) for o in llm.generate([{"prompt_token_ids": q["prompt"]} for q in w], [sp(q) for q in w], use_tqdm=False)]
    plain = [dict(kind="plain", max=4, T=1., seed=77 + i, prompt=[9, i * 13]) for i in range(64)]; got = ask(plain); gen = G.noise_kernel(); fit = {}
    for k in ("torch", "position", "hash"): z = answers(S, plain, k, gen, faults=[]); fit[k] = sum(a["out"] != b for a, b in zip(z, got) if a["ok"])
    kind = min(fit, key=fit.get); say(what="noise rule", chosen=kind, plain_requests_that_differ=fit); assert fit[kind] <= 1, "unknown noise rule: no verdict"
    if os.environ.get("FG_RATE"):
        from g31_gate import prog as P; W = P.table(1); say(what="rate of the lost token per 1,000 draws, T 0.7 top-p 0.9 min-p 0.1", frozen_rows=rate(S.float(), .7, .9, .1), invented_table=[rate(torch.tensor(P.table(k).T[sorted(P.ROOM_OF)]), .7, .9, .1) for k in (1, 2, 3)])
    try:
        from vllm.v1.sample.ops import topk_topp_sampler as M; row = int((S.float().topk(2, dim=1).values.diff(dim=1)[:, 0] == 0).nonzero()[0]); x = S[row:row + 1].float().cuda() / .6; f = getattr(M, "apply_top_k_top_p"); y = f(x.clone(), torch.tensor([1], device="cuda"), None); y2 = f(x.clone(), torch.tensor([1], device="cuda"), torch.tensor([.8], device="cuda")); say(what="released filter, two equal best scores, top-k 1", scores=x.topk(4).values.tolist(), tokens=x.topk(4).indices.tolist(), kept=torch.isfinite(y)[0].nonzero()[:, 0].tolist()[:20], kept_with_top_p=torch.isfinite(y2)[0].nonzero()[:, 0].tolist()[:20])
    except Exception as e: say(what="filter probe not possible", error=str(e)[:200])
    tick(1); t = time.time(); C = [q for w in G.requests(S, int(os.environ.get("FG_SEED", "12")), int(os.environ.get("FG_N", "4000"))) for q in w]; C += [q for i, o in enumerate((["mint", "stop"], ["topp", "minp"])) for w in G.requests(S, 100 + i, 1500, only=o) for q in w]; Z = answers(S, C, kind, gen); t = time.time() - t
    M = np.array([[f in z["first"] for f in FAULTS] for z in Z]); clean = np.array([z["ok"] and not z["alt"] for z in Z]); idx = np.where(clean)[0]; M = M[idx]; L = np.array([len(Z[j]["out"]) for j in idx], float); sel = choose(M, L); num = lambda v: dict(zip(FAULTS, map(int, v)))
    rnd = np.random.RandomState(0); rs = [M[rnd.choice(len(M), len(sel), replace=False)].sum(0) for _ in range(200)]; loo = {f: int(M[choose(M, L, cols=[c for c in range(len(FAULTS)) if c != i]), i].sum()) for i, f in enumerate(FAULTS)}
    ties = [j for j, z in enumerate(Z) if z["ok"] and z["alt"]][:30]
    say(what="chosen test", candidates=len(C), clear=int(clean.sum()), chosen=len(sel), tokens=int(L[sel].sum()), changed_by_fault=num(M[sel].sum(0)), changed_in_all_candidates=num(M.sum(0)), random_same_number_mean=dict(zip(FAULTS, np.round(np.mean(rs, 0), 1).tolist())), faults_with_10=dict(chosen=int((M[sel].sum(0) >= NEED).sum()), random=round(float(np.mean([(r >= NEED).sum() for r in rs])), 1)), leave_one_out=loo, tie_requests=len(ties), seconds=round(t, 1)); tick(2)
    cs = [int(idx[i]) for i in sel]; smp = [j for j in cs if C[j]["T"] > 0]; gr = [j for j in cs if C[j]["T"] <= 0]; waves = {"only sampled": smp, "one greedy": smp + gr[:1], "mixed": cs, "ties": ties, "chosen, batch filled": cs + [int(j) for j in idx if j not in set(cs) and len(set(C[j]) - {"kind", "size", "wave", "max", "T", "seed", "prompt"}) == 0][:256 - len(cs)], "all candidates": [int(j) for j in idx]}; ALL = []
    for name, w in waves.items():
        t1 = time.time(); A = ask([C[j] for j in w]); t1 = time.time() - t1; bad = {}; reading = 0
        for j, a in zip(w, A):
            z = Z[j]; o = z["out"]
            if a == o: continue
            s = next((i for i in range(min(len(a), len(o))) if a[i] != o[i]), min(len(a), len(o))); tok = a[s] if s < len(a) else None
            if tok in z["alt"].get(s, []): reading += 1; continue
            bad[j] = dict(j=j, s=s, got=tok, due=o[s] if s < len(o) else None, names=[f for f, (u, v) in z["first"].items() if u == s and v == tok], q={k: v for k, v in C[j].items() if k != "prompt"})
        pred = {f: [j for j in w if f in Z[j]["first"]] for f in FAULTS}; hit = {f: [sum(j in bad and f in bad[j]["names"] for j in p), len(p)] for f, p in pred.items()}
        full = [f for f, (h, p) in hit.items() if p and h >= .5 * p]; left = [b for b in bad.values() if not set(b["names"]) & set(full)]
        say(what="wave", company=name, requests=len(w), changed=len(bad), tie_read_differently=reading, verdict="pass" if not bad else "FAIL", as_computed={f: h for f, h in hit.items() if h[0]}, present=full, not_explained=len(left), seconds=round(t1, 2)); ALL.append(dict(company=name, bad=list(bad.values()), left=left)); [print("LEFT", json.dumps(b)) for b in left[:5]]
    json.dump(ALL, open(OUT + "/changed.json", "w")); json.dump([dict(C[j], out=Z[j]["out"], first=Z[j]["first"]) for j in cs], open(OUT + "/test.json", "w")); tick(4)


def sgl():
    """SGLang, greedy requests only: no noise rule is needed."""
    G.SGL = True; FL = ["no freq", "no pres", "no rep", "no mint", "no bias", "mint one too long", "mint one too short", "penalties lag one token", "penalties shifted by one", "penalties replace the first token"]
    import sglang; V = sglang.__version__; OUT = os.environ["OUT"]; D = OUT + "/ckpt"; os.makedirs(D, exist_ok=True); DIR = os.environ["FR_DIR"]; F = open(OUT + "/wgate.jsonl", "a"); T0 = time.time()
    def say(**r): r = dict(version="sglang " + V, **r); print("RESULT " + json.dumps(r), flush=True); F.write(json.dumps(r) + "\n"); F.flush()
    def tick(n): print("::progress:: " + json.dumps(dict(phase="wgate", step=n, of=4, unit="parts", t=round(time.time() - T0))), flush=True)
    for f in ("model.safetensors", "config.json"): os.path.exists(D + "/" + f) or os.symlink(DIR + "/" + f, D + "/" + f)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"): shutil.copy("MODELS/Qwen3-0.6B/" + f, D + "/" + f)
    tick(0); S = load_file(DIR + "/rows.st")["S"]; C = [q for w in G.requests(S, 21, 4000) for q in w]
    for q in C: q.update(T=0., seed=None); [q.pop(f, 0) for f in ("topk", "topp", "minp")]
    Z = answers(S, C, "none", lambda s, p, v: torch.zeros(len(s), v, device="cuda"), faults=FL); idx = [j for j, z in enumerate(Z) if z["ok"]]; M = np.array([[f in Z[j]["first"] for f in FL] for j in idx]); L = np.array([len(Z[j]["out"]) for j in idx], float); sel = choose(M, L); cs = [idx[i] for i in sel]
    say(what="chosen test", candidates=len(C), clear=len(idx), chosen=len(cs), changed_by_fault=dict(zip(FL, map(int, M[sel].sum(0)))), changed_in_all_candidates=dict(zip(FL, map(int, M.sum(0))))); tick(1); torch.cuda.empty_cache()
    e = sglang.Engine(model_path=D, dtype="bfloat16", mem_fraction_static=.3, max_running_requests=256, max_total_tokens=200000, context_length=128, random_seed=0, disable_radix_cache=True); tick(2); ALL = []
    def sp(q):
        d = dict(temperature=0., max_new_tokens=q["max"], frequency_penalty=q.get("freq", 0.), presence_penalty=q.get("pres", 0.), repetition_penalty=q.get("rep", 1.), min_new_tokens=q.get("mint", 0), stop_token_ids=q.get("stop"))
        if q.get("bias"): d["logit_bias"] = {str(k): v for k, v in q["bias"].items()}
        return d
    rest = [j for j in idx if j not in set(cs)]
    for name, w in (("chosen alone", cs), ("chosen, batch filled", cs + rest[:256 - len(cs)]), ("all candidates", idx), ("all candidates, second time", idx)):
        t1 = time.time(); A = [o["output_ids"] for o in e.generate(input_ids=[C[j]["prompt"] for j in w], sampling_params=[sp(C[j]) for j in w])]; t1 = time.time() - t1; bad = {}
        for j, a in zip(w, A):
            z = Z[j]; o = z["out"]
            if a == o: continue
            s = next((i for i in range(min(len(a), len(o))) if a[i] != o[i]), min(len(a), len(o))); tok = a[s] if s < len(a) else None; bad[j] = dict(j=j, s=s, got=tok, due=o[s] if s < len(o) else None, names=[f for f, (u, v) in z["first"].items() if u == s and v == tok], q={k: v for k, v in C[j].items() if k != "prompt"})
        hit = {f: [sum(j in bad and f in bad[j]["names"] for j in w), sum(f in Z[j]["first"] for j in w)] for f in FL}; left = [b for b in bad.values() if not b["names"]]
        say(what="wave", company=name, requests=len(w), changed=len(bad), verdict="pass" if not bad else "FAIL", as_computed={f: h for f, h in hit.items() if h[0]}, not_explained=len(left), seconds=round(t1, 2)); ALL.append(dict(company=name, bad=list(bad.values()))); [print("LEFT", json.dumps(b)) for b in left[:6]]
    json.dump(ALL, open(OUT + "/changed.json", "w")); tick(4); e.shutdown()


if __name__ == "__main__": sgl() if os.environ.get("CERT_ENGINE") == "sglang" else main()
