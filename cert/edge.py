"""Edge pairs (frozen-network/edge-pairs.md): search seeds offline until a tiny error in the rule must change the token; then ask builds with tiny errors."""
import os, sys, json, time, math, random, shutil, subprocess, threading, queue
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); E = os.environ
KIND = E.get("EG_KIND", "hash")      # how the release draws its noise: hash = 0.35.0, flip = 0.25.1
KN = ["T", "rep", "freq", "pres", "bias", "topp", "minp", "topk"]; H = 1e-3; GUARD = 2e-4


def off(q, f, h):
    """The request as an engine with a wrong parameter f reads it (relative error h; top-k: whole step)."""
    q = dict(q); q[f] = {t: b * (1 + h) for t, b in q[f].items()} if f == "bias" else q[f] + (1 if h > 0 else -1) if f == "topk" else q[f] * (1 + h); return q


def flip():
    """vLLM 0.25.1: u = rand(randint(seed, position), token), noise = -log(-log1p(-u)). Two kernels: a few tokens for many seeds, or the whole vocabulary."""
    from vllm.triton_utils import tl, tldevice, triton; import torch
    @triton.jit
    def few(out, seeds, pos, toks, K, BLOCK: tl.constexpr):
        i = tl.program_id(0); j = tl.arange(0, BLOCK); t = tl.load(toks + j, mask=j < K, other=0); u = tl.maximum(tl.rand(tl.randint(tl.load(seeds + i), tl.load(pos + i)), t), 4.6566127342e-10); tl.store(out + i * K + j, -tl.log(-tldevice.log1p(-u)), mask=j < K)
    @triton.jit
    def full(out, seeds, pos, V, stride, BLOCK: tl.constexpr):
        i, j = tl.program_id(0), tl.program_id(1); b = j * BLOCK + tl.arange(0, BLOCK); u = tl.maximum(tl.rand(tl.randint(tl.load(seeds + i), tl.load(pos + i)), b), 4.6566127342e-10); tl.store(out + i * stride + b, -tl.log(-tldevice.log1p(-u)), mask=b < V)
    def a(seeds, pos, toks): K = len(toks); o = torch.empty(len(seeds), K, device="cuda"); few[(len(seeds),)](o, seeds, pos, toks, K, BLOCK=triton.next_power_of_2(K)); return o
    def b(seeds, pos, V): o = torch.empty(len(seeds), V, device="cuda"); full[(len(seeds), triton.cdiv(V, 1024))](o, seeds, pos, V, o.stride(0), BLOCK=1024); return o
    return a, b


def plant_sgl(d, spec):
    d += "/sglang/srt/"; n = 0
    def sub(f, a, b):
        nonlocal n; s = open(d + f).read(); assert s.count(a) == 1, (f, a); open(d + f, "w").write(s.replace(a, b)); n += 1
    if spec in ("fp16", "bf16"): a = "            simple_sampling_case = not sampling_info.facts.truncates\n"; sub("layers/sampler.py", a, a + f"            logits.copy_(logits.div(sampling_info.temperatures).to(torch.{dict(fp16='float16', bf16='bfloat16')[spec]}).to(logits.dtype).mul(sampling_info.temperatures))\n"); return
    f, h = spec.split("*"); P = "sampling/sampling_params_pool.py"
    if f == "T": sub(P, "= [p.temperature for p in params]", f"= [p.temperature * {h} for p in params]")
    if f == "topp": sub(P, "= [p.top_p for p in params]", f"= [p.top_p * {h} if p.top_p != 1.0 else 1.0 for p in params]")
    if f == "minp": sub(P, "= [p.min_p for p in params]", f"= [p.min_p * {h} for p in params]")
    if f == "topk": sub(P, "top_ks = [min(p.top_k, TOP_K_ALL) for p in params]", "top_ks = [min(p.top_k + (p.top_k > 1), TOP_K_ALL) for p in params]")
    if f in ("rep", "freq", "pres"): m = dict(rep="repetition", freq="frequency", pres="presence")[f]; a = f"                {m}=params.{m}_penalty,\n"; sub("sampling/penalties.py", a, a.replace(",\n", f" * {h},\n") if f != "rep" else a.replace(",\n", f" * ({h} if params.repetition_penalty != 1.0 else 1.0),\n"))
    if f == "bias": sub("managers/req.py", "LogitBiasEntries.parse(self.sampling_params.logit_bias)", "LogitBiasEntries.parse({k: v * %s for k, v in self.sampling_params.logit_bias.items()})" % h)
    assert n == 1


def plant(d, spec):
    if KIND == "rank": return plant_sgl(d, spec)
    if spec == "pr48641": shutil.copytree(HERE + "/pr48641/vllm", d + "/vllm", dirs_exist_ok=True); return
    p = d + "/vllm/v1/worker/gpu/sample/sampler.py"; s = open(p).read(); n = len(s)
    if spec in ("fp16", "bf16"):
        a = "        # Apply min_p in place.\n"; assert a in s; s = s.replace(a, f"        logits.copy_(logits.to(torch.{dict(fp16='float16', bf16='bfloat16')[spec]}))\n" + a, 1)
    elif spec == "bias late": a = "            logit_bias_state,\n            self.penalties_state,\n"; assert a in s; s = s.replace(a, "            self.penalties_state,\n            logit_bias_state,\n", 1)
    else:
        f, h = spec.split("*"); nm = dict(T="temperature", rep="repetition_penalty", freq="frequency_penalty", pres="presence_penalty", bias="logit_bias", topp="top_p", minp="min_p", topk="top_k")[f]
        v = "{t: b * %s for t, b in v.items()}" % h if f == "bias" else "v + 1 if v > 0 else v" if f == "topk" else "v * %s" % h; g = "v" if f == "bias" else "v != 1" if f in ("rep", "topp") else "v"
        a = "        needs_processing = self.sampling_states.add_request(req_idx, sampling_params)\n"; assert a in s; s = s.replace(a, f"        import copy; sampling_params = copy.copy(sampling_params); v = sampling_params.{nm}\n        if {g}: sampling_params.{nm} = {v}\n" + a, 1)
    assert len(s) != n or spec == "bias late"; open(p, "w").write(s)


def find(S, f, r, need=4, tries=600, nseed=1 << 17, few=None):
    """Literal edge pairs for parameter f: one row, one set of parameters, two tokens A and B. Request 1: A wins, and B if f is H too large. Request 2: B wins, and A if f is H too small. For a cut the parameter itself is H/2 above and H/2 below the number of one token. All margins are at least GUARD before and after."""
    import torch, fgate as G; V = S.shape[1]; got = []; seeds = torch.arange(1, nseed + 1, device="cuda") * 7919 + r.randrange(1 << 20)
    def noise(pos, tok):
        if few: return few(seeds, torch.full_like(seeds, pos), tok).double()
        M = 0xFFFFFFFF; rot = lambda v, k: ((v << k) | (v >> (32 - k))) & M
        def mix(h, k): k = (k * 0xCC9E2D51) & M; k = (rot(k, 15) * 0x1B873593) & M; h = rot(h ^ k, 13); return (h * 5 + 0xE6546B64) & M
        h = torch.zeros(nseed, 1, dtype=torch.int64, device="cuda")
        for k in (seeds & M, (seeds >> 32) & M, torch.full_like(seeds, pos)): h = mix(h, k[:, None])
        h = mix(h, (torch.arange(len(tok), device="cuda") if G.SGL else tok)[None]) ^ 16; h ^= h >> 16; h = (h * 0x85EBCA6B) & M; h ^= h >> 13; h = (h * 0xC2B2AE35) & M; h ^= h >> 16; return -torch.log((-torch.log(h.double() / (2 ** 32 - 1))).clamp(min=2. ** -32)) if G.SGL else -torch.log(-torch.log1p(-(h.double() + .5) / 2 ** 32))
    def win(w, pos): t = w.topk(24); a = (t.values + noise(pos, t.indices)).topk(2, dim=1); return t.indices[a.indices[:, 0]], a.values[:, 0] - a.values[:, 1]
    def score(q, row, gen):                                         # the rule on one row after the tokens `gen`
        c = lambda v, t=torch.float64: torch.full((1, 1), v, dtype=t, device="cuda"); b = torch.zeros(1, V, dtype=torch.float64, device="cuda"); cnt = b.clone(); inp = torch.zeros(1, V, dtype=torch.bool, device="cuda"); inp[0, q["prompt"]] = True
        for t, x in q.get("bias", {}).items(): b[0, t] = x
        for t in gen: cnt[0, t] += 1
        return G.rule(S[row][None].double(), dict(T=c(q["T"]), freq=c(q.get("freq", 0.)), pres=c(q.get("pres", 0.)), rep=c(q.get("rep", 1.)), mint=c(0.), topk=c(q.get("topk", V), torch.long), topp=c(q.get("topp", 1.)), minp=c(q.get("minp", 0.)), bias=b, stop=inp & False), 0, cnt, inp, cnt, c(0.) > 0)[0][0]
    for _ in range(tries):
        if len(got) == 2 * need: break
        row = r.randrange(G.R); top = S[row].float().topk(6); c = top.indices.tolist(); T = r.choice([1., .8, .7, .6]); cut = None; q = dict(kind="edge " + f, T=T, max=1, seed=0, prompt=[r.randrange(150000), row]); A = c[r.choice([0, 1, 2])]; two = len(got) // 2 % 2 == 1      # every second request: another parameter acts on the same token
        if f == "T": q["T"] = r.choice([.8, .7, .6, .5])
        if G.SGL: q["topk"] = 1000                                  # without any filter in the batch SGLang draws in another way
        if f == "rep" and not G.SGL: q["rep"] = r.choice([1.05, 1.1, 1.3]); q["prompt"][0] = A; two and q.update(bias={A: r.choice([1.7, 2.9])})
        if f == "bias": q["bias"] = {A: r.choice([2.9, -1.3, 1.7])}
        if f in ("topp", "minp", "topk"):
            v = (S[row].double() / T).softmax(0).sort(descending=True, stable=True).values; n = r.choice([1, 2, 3, 4])
            if v[n] == v[n - 1] or v[n] == v[n + 1] or v[n] / v[0] < .02: continue
            if f == "topk": q[f] = n; cut = {1: n, -1: n + 1}
            else:
                stay = v > 0
                if f == "topp" and two:                             # two filters on one row: top-k (SGLang also min-p) cuts just below
                    q["topk"] = n + r.choice([1, 2, 3]); stay[q["topk"]:] = False
                    if G.SGL: q["minp"] = .01
                x = float(v[:n].sum() / (1. if G.SGL else v[stay].sum()) if f == "topp" else v[n] / v[0]); q[f] = x; cut = {1: x * (1 - .5 * H), -1: x * (1 + .5 * H)}
            if f == "topp" and not .05 < q[f] < .995: continue
        steps = [(row, [])]
        if f in ("freq", "pres") or (f == "rep" and G.SGL):                                   # the token must be generated first: a bias keeps it in both races
            A = r.randrange(150000); x1 = S[A % G.R].float(); q[f] = r.choice([.4, .9, 1.6]) if f != "rep" else r.choice([1.05, 1.1, 1.3]); two and f != "rep" and q.update(rep=r.choice([1.1, 1.3])); two and f == "rep" and q.update(freq=.6); rp = q.get("rep", 1.); sub = q.get("freq", 0.) + q.get("pres", 0.); y = float(x1[A]); d = r.choice([-.7, 0., .7]); b = round(float(x1.max()) + d - ((y - sub) / rp if y > sub else (y - sub) * rp), 2) if G.SGL else round(rp * (float(x1.max()) + sub + d) - y, 2)
            if not 0 < b < 90: continue
            rows = torch.randint(0, G.R, (256,)); d = S[rows].float(); d = d[:, A] - d.max(1).values; row = int(rows[d.argmax()]); q.update(bias={A: b}, prompt=[q["prompt"][0], row], max=2); steps = [(row, []), (A % G.R, [A])]
        side = {}
        for sg in (1, -1):
            b = dict(q, **({f: cut[sg]} if cut else {})); P = off(b, f, sg * H); ok = torch.ones(nseed, dtype=torch.bool, device="cuda")
            for s, (rw, gen) in enumerate(steps):
                pos = len(q["prompt"]) + s - 1; (ta, m1), (tb, m2) = win(score(b, rw, gen), pos), win(score(P, rw, gen), pos); same = ta == tb
                if s < len(steps) - 1: ok &= (ta == gen_next(steps, s)) & same & (m1 > .01)
                else: ok &= ~same & (m1 > GUARD) & (m2 > GUARD)
            side[sg] = (b, ok, ta, tb, m1, m2)
        up, dn = side[1], side[-1]; best = None
        for A_, B_ in {(int(a), int(b)) for a, b in zip(up[2][up[1]][:400], up[3][up[1]][:400])}:
            o1 = up[1] & (up[2] == A_) & (up[3] == B_); o2 = dn[1] & (dn[2] == B_) & (dn[3] == A_)
            if not o2.any(): continue
            w = [(o.nonzero()[:, 0], torch.minimum(x[4], x[5])) for o, x in ((o1, up), (o2, dn))]; w = [(h[m[h].argmax()], len(h), float(m[h].max())) for h, m in w]; k = min(x[2] for x in w)
            if best is None or k > best[0]: best = (k, A_, B_, w)
        if best:
            for sg, (i, hits, _), x in zip((1, -1), best[3], (up, dn)): got.append(dict(x[0], seed=int(seeds[i]), side=sg, pair=len(got) // 2, tokens=[best[1], best[2]], found_among=nseed, hits=hits, margin=float(x[4][i])))
    return got


def gen_next(steps, s): return steps[s + 1][1][-1]


LTOL = 2e-4                           # a returned log-probability may differ by this much from the 64-bit rule


def lp_check(S, q, toks, lps):
    """Largest error of the returned log-probabilities, number of steps whose filtered tokens differ, steps compared. The history is what the engine returned, so no seed and no noise rule is needed."""
    import torch, fgate as G; V = S.shape[1]; c = lambda v, t=torch.float64: torch.full((1, 1), v, dtype=t, device="cuda"); b = torch.zeros(1, V, dtype=torch.float64, device="cuda"); cnt = b.clone(); inp = torch.zeros(1, V, dtype=torch.bool, device="cuda"); inp[0, q["prompt"]] = True; worst = 0.; mism = n = 0; last = q["prompt"][-1]
    for t, x in (q.get("bias") or {}).items(): b[0, int(t)] = x
    f = (lambda k, d: d) if G.SGL else q.get                           # SGLang takes them before the filters
    for t, d in zip(toks, lps):
        w, edge = G.rule(S[last % G.R][None].cuda().double(), dict(T=c(q["T"]), freq=c(q.get("freq", 0.)), pres=c(q.get("pres", 0.)), rep=c(q.get("rep", 1.)), mint=c(0.), topk=c(f("topk", V), torch.long), topp=c(f("topp", 1.)), minp=c(f("minp", 0.)), bias=b, stop=inp & False), 0, cnt, inp, cnt, c(0.) > 0); w = w[0].log_softmax(0)
        if not bool(edge) and int(torch.isfinite(w).sum()) <= f("topk", V):    # not a tie at a cut
            n += 1; ids = torch.tensor([int(x[0]) for x in d], device="cuda"); got = torch.tensor([x[1] if x[1] is not None else -math.inf for x in d], dtype=torch.float64, device="cuda"); due = w[ids]; fg, fd = got > -1e30, torch.isfinite(due); mism += bool((fg != fd).any()); m = fg & fd & (due > -20); worst = max(worst, float((got - due)[m].abs().max()) if m.any() else 0.)
        cnt[0, t] += 1; last = t
    return worst, mism, n


def main():
    import torch, fgate as G, wgate as W, recall; from safetensors.torch import load_file
    OUT = E["OUT"]; DIR = E["FR_DIR"]; D = OUT + "/ckpt"; os.makedirs(D, exist_ok=True); T0 = time.time(); F = open(OUT + "/edge.jsonl", "a"); lk = threading.Lock()
    def say(**r):
        with lk: print("RESULT " + json.dumps(r), flush=True); F.write(json.dumps(r) + "\n"); F.flush()
    tick = lambda ph, n, of: print("::progress:: " + json.dumps(dict(phase=ph, step=n, of=of, unit="parts", t=round(time.time() - T0))), flush=True)
    for f in ("model.safetensors", "config.json"): os.path.exists(D + "/" + f) or os.symlink(DIR + "/" + f, D + "/" + f)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"): shutil.copy("MODELS/Qwen3-0.6B/" + f, D + "/" + f)
    tick("compute", 0, 1); G.SGL = KIND == "rank"; ENG = "sglang" if G.SGL else "vllm"; S = load_file(DIR + "/rows.st")["S"].cuda(); r = random.Random(8); torch.manual_seed(8); few, full = flip() if KIND == "flip" else (None, None); C = []; t = time.time()
    for f in KN: x = find(S, f, r, few=few); C += [dict(q, knob=f) for q in x]; say(what="edge pairs", knob=f, pairs=len(x) // 2, share_of_seeds=[round(q["hits"] / q["found_among"], 6) for q in x], margins=[round(q["margin"], 5) for q in x])
    ne = len(C); sec = time.time() - t; C += [dict(q, knob=p, max=2 if p in ("freq", "pres") else 1) for i, p in enumerate(KN[1:]) for q in [q for w in G.requests(S, 500 + i, 40, only=[p]) for q in w if q["T"] > 0][:8]]; C += [dict(q, knob="T", max=1) for q in [q for w in G.requests(S, 520, 900) for q in w if q["T"] not in (0, 1) and not any(k in q for k in KN[1:] + ["mint", "stop"])][:8]]
    for q in C[ne:]:                                                # ordinary: penalties need a generated or a prompt token in the race; give them the same help as the edge set, but usual values and random seeds
        if q["knob"] in ("freq", "pres"): q["max"] = 24
        if q["knob"] == "rep": row = q["prompt"][-1]; q["prompt"] = [int(S[row].float().argmax()), row]
    no = len(C) - ne; C += [q for w in G.requests(S, 31, 0 if E.get("EG_ALTS") == "1" else 3000) for q in w]
    if G.SGL: [q.update(topp=.95) for q in C[ne:] if q["T"] > 0 and not any(k in q for k in ("topk", "topp", "minp"))]      # SGLang keys the noise in another way when no request of the batch has a filter
    Z = W.answers(S, C, KIND, full, faults=[] if KIND == "rank" else ["least token lost"]); good = [j for j, z in enumerate(Z) if z["ok"] and not z["alt"]]; gs = set(good); edge = [j for j in range(ne) if j in gs]; ordi = [j for j in range(ne, ne + no) if j in gs]; big = [j for j in good if j >= ne + no]
    SPEC = E["EG_SPEC"].split(",") if E.get("EG_SPEC") else ["clean", "clean2"] + [f"{f}*{v}" for f in KN[:-1] for v in (1.01, .999)] + ["topk*1", "fp16", "bf16"] + ["bias late"] * (not G.SGL); pred = {}
    for sp in [x for x in SPEC if "*" in x]:
        f, h = sp.split("*"); h = float(h) - 1 if f != "topk" else 1; idx = [j for j in range(len(C)) if f in C[j] and C[j][f] and not (f == "T" and C[j]["T"] <= 0)]; X = W.answers(S, [off(C[j], f, h) for j in idx], KIND, full, faults=[]); pred[sp] = {j: x["out"] for j, x in zip(idx, X)}
    n_pred = {sp: [sum(j in p and p[j] != Z[j]["out"] for j in w) for w in (edge, ordi, big)] for sp, p in pred.items()}; full_pairs = {(C[j]["knob"], C[j]["pair"]) for j in edge if (C[j]["knob"], C[j]["pair"], -C[j]["side"]) in {(C[i]["knob"], C[i]["pair"], C[i]["side"]) for i in edge}}; say(what="computed", whole_pairs=len(full_pairs), edge=len(edge), edge_lost=ne - len(edge), ordinary=len(ordi), large=len(big), search_seconds=round(sec, 1), requests_that_should_change={"spec": ["edge", "ordinary", "large"], **n_pred})
    AL = E.get("EG_ALTS") == "1"; lpw = []; alt_waves = []
    if AL:                                                          # sixth smoke: log-probabilities instead of seeds; long ordinary answers with one parameter each
        for nm, w in (("log-probabilities, ordinary parameters", ordi), ("log-probabilities, edge parameters", edge)):
            k0 = len(C); C += [dict(C[j], seed=None, lp=1, max=min(C[j]["max"], 8)) for j in w]; alt_waves.append([nm, list(range(k0, len(C)))])
        k0 = len(C); L = [dict(q, knob=p) for i, p in enumerate(KN[1:]) for q in [q for w in G.requests(S, 600 + i, 900, only=[p]) for q in w if q["T"] > 0][:256]] + [dict(q, knob="T") for q in [q for w in G.requests(S, 620, 900, only=["none"]) for q in w if q["T"] not in (0, 1)][:256]]
        for q in L: q["max"] = 100; q["prompt"] = q["prompt"][-2:]; G.SGL and not any(k in q for k in ("topk", "topp", "minp")) and q.update(topp=.95)
        t = time.time(); C += L; ZL = W.answers(S, L, KIND, full, faults=[] if KIND == "rank" else ["least token lost"]); Z += [None] * (k0 - len(Z)) + ZL; lg = [k0 + j for j, z in enumerate(ZL) if z["ok"] and not z["alt"]]; alt_waves.append(["long ordinary", lg]); say(what="long ordinary", requests=len(lg), of=len(L), draws=sum(len(Z[j]["out"]) for j in lg), seconds_to_compute=round(time.time() - t, 1)); big = []
    U = [dict(q, seed=None) for w in G.requests(S, 77, 500) for q in w if q["T"] > 0][:256 - len(edge)]; [q.update(topp=.95) for q in U if G.SGL and not any(k in q for k in ("topk", "topp", "minp"))]; u = list(range(len(C), len(C) + len(U))); C += U; waves = [["edge", edge], ["edge in a full batch", edge + u], ["ordinary", ordi], *([["large", big]] if big else []), *alt_waves]; job = OUT + "/job.json"; json.dump(dict(ckpt=D, requests=C, waves=waves), open(job, "w")); SC = S.cpu(); del S; torch.cuda.empty_cache(); tick("compute", 1, 1); q = queue.Queue(); [q.put(x) for x in enumerate(SPEC)]; done = [0]
    def worker(k):
        time.sleep(12 * k)
        while True:
            try: i, sp = q.get_nowait()
            except queue.Empty: return
            o = f"{OUT}/b{i}.json"; ov = ""
            if not sp.startswith("clean"): import importlib.util; src = os.path.dirname(importlib.util.find_spec(ENG).origin); ov = f"/tmp/ov/b{i}"; shutil.copytree(src, ov + "/" + ENG, symlinks=True, ignore=shutil.ignore_patterns("__pycache__")); plant(ov, sp)
            p = subprocess.Popen([sys.executable, HERE + "/recall.py", job, o, "default", str(31000 + 400 * k + 20 * (i % 18))], env=dict(E, CERT_ENGINE=ENG, RC_ROLE="ask", RC_FLAGS=json.dumps(dict(logprobs_mode="processed_logprobs", max_logprobs=20) if AL and not G.SGL else {"clean@eager": dict(enforce_eager=True), "clean@triton": dict(attention_backend="TRITON_ATTN")}.get(sp, {})), PYTHONPATH=":".join(x for x in (ov, E.get("PYTHONPATH", "")) if x), PYTHONDONTWRITEBYTECODE="1"), stdout=open(f"{OUT}/b{i}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd="/tmp")
            try: p.wait(500)
            except subprocess.TimeoutExpired: pass
            try: os.killpg(p.pid, 9)
            except Exception: pass
            with lk: done[0] += 1
            tick("builds", done[0], len(SPEC)); ov and shutil.rmtree(ov, ignore_errors=True)
            if not os.path.exists(o): say(what="build", build=sp, error="died: " + open(f"{OUT}/b{i}.log", errors="ignore").read()[-400:]); continue
            A = json.load(open(o))
            if A["error"]: say(what="build", build=sp, error=A["error"][-400:]); continue
            res = {}; ex = None
            for (nm, w), a in zip(waves, A["answers"]):
                if nm.startswith("log-prob"):
                    v = [lp_check(SC, C[j], *x) for j, x in zip(w, a)]; bad = [j for j, (d, m, _) in zip(w, v) if d > LTOL or m]
                    res[nm] = dict(wrong=len(bad), of=len(w), only_the_filter=sum(m > 0 and d <= LTOL for d, m, _ in v), steps=sum(k for *_, k in v), largest_error=round(max(d for d, *_ in v), 6), by_knob={f: sum(C[j]["knob"] == f for j in bad) for f in KN if any(C[j]["knob"] == f for j in bad)}); continue
                ch = [(j, y) for j, y in zip(w, a) if j < len(C) - len(U) and y != Z[j]["out"]]; lost = sum((x := Z[j]["first"].get("least token lost")) is not None and list(y[:x[0] + 1]) == Z[j]["out"][:x[0]] + [x[1]] for j, y in ch); res[nm] = dict(changed=len(ch), is_the_known_lost_token=lost, of=sum(j < len(C) - len(U) for j in w), as_computed=sum(pred.get(sp, {}).get(j) == y for j, y in ch))
                if nm == "long ordinary": res[nm]["by_knob"] = {f: n for f in KN if (n := sum(C[j]["knob"] == f for j, _ in ch))}
                if nm == "edge": res[nm]["by_knob"] = {f: sum(C[j]["knob"] == f for j, _ in ch) for f in KN if any(C[j]["knob"] == f for j, _ in ch)}; ex = ex or next(({**{k: v for k, v in C[j].items() if k in ("T", "seed", "prompt", "side", "pair", "tokens", "margin", *KN)}, "due": Z[j]["out"], "got": y} for j, y in ch), None)
            say(what="build", build=sp, waves=res, example=ex, seconds=dict(zip([w[0] for w in waves], A["seconds"])))
    T = [threading.Thread(target=worker, args=(k,)) for k in range(3)]; [t.start() for t in T]; [t.join() for t in T]; say(what="end", minutes=round((time.time() - T0) / 60, 1))


if __name__ == "__main__": main()
