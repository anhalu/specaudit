"""Right servers: how often do the lists reach 1,000 : 1? Rows of answers without a filter; draws by a plain rule in 64 bits. Six kinds of clients, new rows each time."""
import sys, json, glob; sys.path[:0] = ["/tmp/lost", "/tmp/lost/clean/cert"]
import numpy as np, applied as A, places as S
from multiprocessing import Pool
C = [(.7, .8, 20, 0), (1, .95, 0, 0), (.7, .95, 0, .05), (1, 1, 0, 0), (.7, 1, 10, 0), (1.2, 1, 0, .1)]
f = "DATA/raw/endpoints/values-not-sent/1-default.json"
def draw(R, q, r):
    """token index per row by the plain rule; the unseen part is one more token, which is never cut (rows where that matters are left open by the test)"""
    lp = R[0]; w = np.exp((lp - lp[:, :1]) / q[0]); rest = np.maximum(0, 1 - np.exp(lp).sum(1)) * np.exp(-lp[:, 0] / q[0]) * np.exp(lp[:, -1] * (1 / q[0] - 1)); on = np.ones(w.shape, bool); tail = np.ones(len(w), bool)
    if q[3]: on &= w >= q[3]; tail &= w[:, -1] >= q[3]
    if q[2]: on &= np.arange(20) < q[2]; tail[:] = False
    v = w * on; Z = v.sum(1) + rest * tail
    if q[1] < 1: on &= np.cumsum(v, 1) - v < (q[1] * Z)[:, None]; tail &= v.sum(1) < q[1] * Z; v = w * on
    p = np.concatenate([v, (rest * tail)[:, None]], 1); c = np.cumsum(p, 1); return (r.random((len(p), 1)) * c[:, -1:] > c).sum(1)
def go(a):
    seed, n, m = a; r = np.random.default_rng(seed); X = list(json.load(open(f)).values())[0]; R0 = A.rows([(t, dict(l)) for t, l in X], "vllm"); out = []
    for ci, c in enumerate(C):
        for _ in range(m):
            i = r.choice(len(X), n, False); R = tuple(x[i] for x in R0); j = draw(R, c, r); own = np.where(j < 20, R[0][np.arange(n), np.minimum(j, 19)], R[0][:, -1] - .5); R = (R[0], own, j, R[3], R[4]); q = {k: np.full(n, float(x)) for k, x in zip(("T", "topp", "topk", "minp"), c)}
            Lp, names, forb, st = S.table(R, q); Lv, _ = S.values(R, q); e = S.both(Lv, Lp); out.append((ci, float(e.max()), float(S.evidence(Lp)[0].max()), float(S.evidence(Lv)[0].max()), int(forb.sum()), float(np.mean(np.exp(Lp.sum(1))) if n <= 20 else 0)))
    return out
if __name__ == "__main__":
    n, m, jobs = map(int, sys.argv[1:]); t = [x for o in Pool(20).map(go, [(1000 + s, n, m) for s in range(jobs)]) for x in o]
    for ci, c in enumerate(C): z = [x for x in t if x[0] == ci]; print(c, len(z), "servers; ever 1000:1 together", sum(x[1] >= 3 for x in z), "places", sum(x[2] >= 3 for x in z), "values", sum(x[3] >= 3 for x in z), "| ever 10:1 (at most 10%)", f"{np.mean([x[1] >= 1 for x in z]):.1%} {np.mean([x[2] >= 1 for x in z]):.1%} {np.mean([x[3] >= 1 for x in z]):.1%}", "| forbidden", sum(x[4] for x in z))
