"""The bound on random rows: a server that applies exactly the declared values must not be ruled out (at most 1 in 1,000); planted errors must be. Rows pass through the same reader as real answers, with the returned token listed first, as vLLM does.
Arguments: processes, part, parts."""
import json, os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, applied as A
SET = {"card": dict(T=.7, topp=.8, topk=20, minp=0.), "min-p": dict(T=.7, topp=.95, topk=0, minp=.05), "min-p, top-k 40": dict(T=.7, topp=.95, topk=40, minp=.05), "warm": dict(T=1., topp=.95, topk=0, minp=0.)}


def server(rng, n, eng, q, f=None, e=0., coarse=None):
    V = 200; z = rng.gumbel(size=(n, V)) * rng.uniform(1, 4, (n, 1)) + rng.uniform(0, 4, (n, 1)) * (np.arange(V) < 3); z = np.round(z * coarse) / coarse if coarse else z; z = -np.sort(-z, 1); lp = z - np.logaddexp.reduce(z, 1)[:, None]; P = dict(q)
    if f and f != "lost": P[f] = P[f] + e if f == "topk" else P[f] * (1 + e)
    y = lp / P["T"]; y -= np.logaddexp.reduce(y, 1)[:, None]; shown = lp if eng == "vllm" else y; pr = np.exp(y); keep = pr >= P["minp"] * pr[:, :1]
    if P["topk"]: keep[:, P["topk"]:] = False
    b = pr * keep if eng == "vllm" else pr.copy(); b = b / b.sum(1, keepdims=True) if eng == "vllm" else b; was = keep.sum(1); keep &= (np.cumsum(b, 1) - b) < P["topp"]
    if f == "lost": h = np.flatnonzero((keep.sum(1) == was) & (was > 1) & (rng.uniform(size=n) < e)); keep[h, was[h] - 1] = False
    p = pr * keep; p /= p.sum(1, keepdims=True); tok = (p.cumsum(1) < rng.uniform(size=(n, 1))).sum(1); name = np.array([rng.permutation(V) for _ in range(n)]); X = []
    for i in range(n): t = int(tok[i]); m = name[i].tolist(); X.append((m[t], {m[t]: float(shown[i, t]), **{m[j]: float(shown[i, j]) for j in range(20) if j != t}}))
    return A.rows(X, eng)


def run(x):
    seed, eng, kind, f, e, n, coarse = x; q = SET[kind]; R = server(np.random.default_rng(seed), n, eng, q, f, e, coarse); c = lambda v: np.full(n, float(v))
    return A.measure(R, dict({k: c(v) for k, v in q.items()}, **({} if eng == "vllm" else dict(T=c(1)))), ["topp"] + ["minp"] * (q["minp"] > 0) + ["topk"] * (q["topk"] == 20) + ["T"] * (eng == "vllm"), eng)


if __name__ == "__main__":
    from multiprocessing import Pool
    J = [("vllm", k, None, 0, 1500, 200, c) for k in SET for c in (None, 2)] + [("sglang", "card", None, 0, 1500, 200, c) for c in (None, 2)] + [("vllm", "card", f, e, n, 8, 8) for f, e, n in (("topp", .01, 10000), ("topp", -.01, 10000), ("topp", .002, 30000), ("topp", -.002, 30000), ("topk", -1, 10000), ("T", .05, 10000), ("T", -.05, 10000))] + [("vllm", "min-p", "lost", .5, 3000, 8, 8), ("vllm", "min-p", "minp", .05, 10000, 8, 8), ("vllm", "min-p", "minp", -.05, 10000, 8, 8)]; J = J[int(sys.argv[2])::int(sys.argv[3])]
    with Pool(int(sys.argv[1])) as p:
        for eng, kind, f, e, n, k, c in J: m = p.map(run, [(1000 + i, eng, kind, f, e, n, c) for i in range(k)], 1); print("SELFTEST " + json.dumps(dict(engine=eng, kind=kind, planted=f, error=e, tokens=n, coarse=c, runs=k, declared_ruled_out=sum(x["declared"] != "fits" for x in m), example=dict(m[0]["still_possible_percent"], **{"lost": m[0].get("other explanations left", "")}))), flush=True)
