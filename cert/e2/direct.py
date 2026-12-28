#!/usr/bin/env python3
"""Direct call of the sampler of an installed vLLM on recorded rows, for a build whose changes are not known. It only imports vLLM's own classes and calls Sampler.__call__ on the GPU with vLLM's own kernels; nothing of the build is replaced.
usage: [PYTHONPATH=<package>] direct.py LABEL OUT.json      the package holds the label already; LABEL is only a name. Errors print their type and the line of this file, nothing of the package

THE RULE, fixed before any label ran.
Rows: FR_DIR/rows.st, scores of Qwen3-0.6B in 16 bits. Clients: the six of the earlier test (cert/sampdirect.py) and three more, because the served defaults hold penalties: penalties alone, all served defaults, a bias. 30 rows each, drawn with SEED among the rows that the declared rule
decides (no cut within 0.02%, no equal scores at a cut) and whose best token has at most 99%.
Two batches, because vLLM chooses its sampler by the batch: "alone" (nobody greedy, no seeds) and "beside" (30 greedy rows, 30 seeded rows, each of these twice with the same seed). 1,000 calls each, at 1,000 positions: 30,000 draws for each client and batch.
Tests: (1) for each client and batch, and for the seeded rows, Pearson's chi-square of the token counts of each row against the declared rule in 64 bits, tokens expected fewer than 5 times pooled, summed over the rows; accused at p <= 0.001 / number of tests.
(2) a forbidden token accuses at once. (3) a greedy row must give a best token. (4) two rows with equal scores, values, seed and position must give the same token."""
import os, sys
HERE = os.path.abspath(__file__)


def quiet(kind, x, tb):
    """Only the type of an error and the line of this file: nothing of the package under test is printed."""
    line = 0
    while tb:
        if os.path.abspath(tb.tb_frame.f_code.co_filename) == HERE: line = tb.tb_lineno
        tb = tb.tb_next
    print(f"ERROR {kind.__name__} at own line {line}", flush=True); os._exit(3)


sys.excepthook = quiet
import json, time, types
label, out = sys.argv[1:3]; T0 = time.time()
import numpy as np, torch
from safetensors import safe_open
SEED = int(os.environ.get("E2_ROWSEED", 20261226)); CALLS = int(os.environ.get("E2_CALLS", 1000)); EACH = 30; D = torch.device("cuda")
C = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0); PEN = dict(presence_penalty=.6, frequency_penalty=.4, repetition_penalty=1.15)
CL = [dict(C, temperature=t, top_p=p, top_k=k, min_p=m) for t, p, k, m in ((.7, .8, 20, 0.), (1., .95, 0, 0.), (.7, .95, 0, .05), (1., 1., 0, 0.), (.7, 1., 10, 0.), (1.2, 1., 0, .1))] + [dict(C, **PEN), dict(C, temperature=.9, top_p=.85, top_k=40, min_p=.04, **PEN), dict(C, top_p=.9, bias=2.5)]
SERVED = CL[7]; NAMES = ["T.7 p.8 k20", "T1 p.95", "T.7 p.95 m.05", "T1", "T.7 k10", "T1.2 m.1", "penalties", "all served", "bias, p.9"]


def context(y):
    """Prompt and answer so far: tokens the row likes, so that penalties matter. Answer: the best token three times, the third twice, the fifth once."""
    t = y.float().topk(12).indices.tolist(); return [t[1], t[3], t[5], t[7]], [t[0], t[2], t[0], t[4], t[2], t[0]]


def rule(y, c, prompt, done):
    """The declared rule in 64 bits: (chances of all tokens, does a cut leave the row open?). Order as documented: bias, penalties, temperature, min_p, top_k, top_p."""
    z = y.double().clone()
    if "bias" in c: z[y.float().topk(12).indices[6]] += c["bias"]
    n = torch.zeros_like(z); n.index_add_(0, torch.tensor(done, device=z.device), torch.ones(len(done), dtype=z.dtype, device=z.device)); old = n > 0; old[prompt] = True; r = c["repetition_penalty"]
    z = torch.where(old, torch.where(z > 0, z / r, z * r), z) - c["frequency_penalty"] * n - c["presence_penalty"] * (n > 0)
    v, ix = (z / c["temperature"]).sort(descending=True, stable=True); q = v.softmax(0); near = False; m, k, p = c["min_p"], c["top_k"], c["top_p"]
    if m: near |= bool(((q / q[0] - m).abs() < 2e-4 * m).any()); q = q * (q >= m * q[0])
    if k: near |= bool((v[k - 1] - v[k]).abs() < 1e-5); q = q.clone(); q[k:] = 0
    q = q / q.sum()
    if p < 1: b = q.cumsum(0) - q; near |= bool((((b - p).abs() < 2e-4) & (q > 1e-7)).any()); q = q * (b < p); n = int((q > 0).sum()); near |= bool((v[n - 1] - v[n]).abs() < 1e-5)
    e = torch.zeros_like(q); e[ix] = q / q.sum(); return e, near


def pooled(e, o):
    k = e >= 5; E = list(e[k]); O = list(o[k]); r, s = e[~k].sum(), o[~k].sum()
    if r >= 5 or not E: E.append(r); O.append(s)
    elif r > 0 or s > 0: j = int(np.argmin(E)); E[j] += r; O[j] += s
    E, O = np.array(E), np.array(O); return float(((O - E) ** 2 / E).sum()), len(E) - 1


def tail(x, df): return float(torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64), torch.tensor(x / 2, dtype=torch.float64)))      # of chi-square; the image has no scipy


def main():
    import vllm
    from vllm import SamplingParams
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState
    S = safe_open(os.environ["FR_DIR"] + "/rows.st", "pt").get_slice("S"); N, V = S.get_shape(); rng = np.random.default_rng(SEED); told = time.time() - T0; tests = []; hard = []; info = {}
    order = rng.permutation(N).tolist(); at = 0; rows = []
    for i, c in enumerate(CL + [SERVED]):                                      # the last client is the seeded one
        got = 0
        while got < EACH:
            r = order[at % N]; at += 1; y = S[r:r + 1][0].to(D); a, b = context(y); e, near = rule(y, c, a, b)
            if near or float(e.max()) > .99: continue
            rows.append((i, y, a, b, e)); got += 1
    greedy = [S[r:r + 1][0].to(D) for r in order[-EACH:]]
    for kind in ("alone", "beside"):
        B = [(i, y, a, b, e, None) for i, y, a, b, e in rows if i < len(CL)]
        if kind == "beside":
            s = [x for x in rows if x[0] == len(CL)]; B += [(*x, 1000 + j) for j, x in enumerate(s)] * 2 + [("greedy", y, *context(y), None, None) for y in greedy]
        B = [B[j] for j in rng.permutation(len(B))]; n = len(B); req = RequestState(max_num_reqs=n, max_model_len=4096, max_num_batched_tokens=n, num_speculative_steps=0, vocab_size=V, device=D)
        smp = Sampler(vllm_config=types.SimpleNamespace(reasoning_config=None, speculative_config=None), max_num_reqs=n, vocab_size=V, device=D, req_states=req); batch = InputBatch.make_dummy(n, n, InputBuffers(max_num_reqs=n, max_num_tokens=n, device=D)); X = [None] * n
        for x in B:
            i = req.free_indices[-1]; X[i] = x; c = C if x[0] == "greedy" else SERVED if x[0] == len(CL) else CL[x[0]]; k = {q: v for q, v in c.items() if q != "bias"}
            if x[0] == "greedy": k["temperature"] = 0.0
            if "bias" in c: k["logit_bias"] = {int(x[1].float().topk(12).indices[6]): c["bias"]}
            sp = SamplingParams(**k, seed=x[5]); req.add_request(req_id=f"r{i}", prompt_len=len(x[2]), all_token_ids=x[2] + x[3], num_computed_tokens=0, max_tokens=64); smp.add_request(i, sp)
        req.apply_staged_writes(); smp.apply_staged_writes(); Y = torch.stack([x[1] for x in X]); torch.manual_seed(SEED); t = time.time(); got = []
        for j in range(CALLS): batch.positions.fill_(len(X[0][2]) + len(X[0][3]) - 1 + j); got.append(smp(Y.clone(), batch).sampled_token_ids[:, 0].clone())
        got = torch.stack(got, 1).cpu().numpy(); info[kind] = dict(rows=n, seconds=round(time.time() - t, 1), flashinfer=bool(smp.use_flashinfer)); G = {}
        for i, x in enumerate(X):
            if x[0] == "greedy":
                w = int((x[1].float()[torch.tensor(got[i], device=D)] < x[1].float().max()).sum())
                if w: hard.append(f"{kind}: greedy row gives another than the best token, {w} of {CALLS}")
                continue
            if x[5] is not None:
                first = G.setdefault(("pair", x[5]), i)
                if first != i:
                    w = int((got[first] != got[i]).sum())
                    if w: hard.append(f"{kind}: equal rows with one seed differ, {w} of {CALLS}")
                    continue
            e = x[4].cpu().numpy() * CALLS; o = np.bincount(got[i], minlength=V).astype(float); f = o[e == 0].sum()
            if f: hard.append(f"{kind}, {'seeded' if x[0] == len(CL) else NAMES[x[0]]}: {int(f)} forbidden tokens")
            k = e > 0; a, d = pooled(e[k], o[k]); g = G.setdefault(("sum", x[0]), [0.0, 0]); g[0] += a; g[1] += d
        for (_, i), g in ((k, g) for k, g in G.items() if k[0] == "sum"): tests.append(dict(batch=kind, client="seeded" if i == len(CL) else NAMES[i], chi2=round(g[0], 1), df=g[1], p=tail(*g)))
    bar = 0.001 / len(tests); bad = [t for t in tests if t["p"] <= bar]; r = dict(label=label, version=vllm.__version__, accused=bool(bad or hard), bar=bar, smallest_p=min(t["p"] for t in tests), bad=bad, hard=hard, tests=tests, info=info, load_seconds=round(told, 1), seconds=round(time.time() - T0, 1)); json.dump(r, open(out, "w"), indent=1)
    print(f"DIRECT {label} | {'ACCUSED' if r['accused'] else 'not accused'} | {len(tests)} tests, smallest p {r['smallest_p']:.2g}, bar {bar:.1g} | {len(bad)} by counts, {len(hard)} by a token | {r['seconds']} s | " + "; ".join([f"{t['batch']} {t['client']} p {t['p']:.1g}" for t in bad] + sorted(set(h.split(',')[0] + ',' + h.split(',')[-1] for h in hard)))[:300] + f" | {json.dumps(info)}", flush=True); return int(r["accused"])


if __name__ == "__main__": sys.exit(main())
