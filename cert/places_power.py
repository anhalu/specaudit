"""My own development faults on simulated draws: tokens until 1,000 : 1 (median of 10), against the simple counts at 1/1,000 on 5,000 tokens."""
import sys, json; sys.path[:0] = ["/tmp/lost", "/tmp/lost/clean/cert"]
import numpy as np, applied as A, places as S, places_sim as sim
from multiprocessing import Pool
def probs(R, c):
    lp = R[0]; n = len(lp); q = {k: np.full(n, float(x)) for k, x in zip(("T", "topp", "topk", "minp"), c)}; lo, hi, up, w, *_ = S.kept(R, q); rest = np.maximum(0, 1 - np.exp(lp).sum(1)) * up; P = np.concatenate([w * lo, rest[:, None]], 1); return P / P.sum(1, keepdims=True), lo
def fault(name, P, lo):
    Q = P.copy(); n = len(P); at = np.arange(n); c = lo.sum(1); m = c > 1
    if name == "crossing token dropped": Q[at[m], c[m] - 1] = 0
    if name == "second halved": Q[:, 1] *= .5
    if name == "first +5%": Q[:, 0] *= 1.05
    if name == "5% uniform": Q[:, :20] = .95 * Q[:, :20] + .05 * lo / c[:, None] * Q[:, :20].sum(1, keepdims=True)
    if name == "left-over mass 3% to last": Q *= .97; Q[at, c - 1] += .03
    if name == "square root of chances 10% of steps": z = at % 10 == 0; Q[z] = np.sqrt(Q[z])
    if name == "third and fourth swapped": z = c > 3; Q[np.ix_(z, [2, 3])] = Q[np.ix_(z, [3, 2])]
    if name == "chances rounded to 1/64": Q = np.round(Q * 64) / 64; Q[:, 0] += 1e-9
    return Q / Q.sum(1, keepdims=True)
F = ["none", "crossing token dropped", "second halved", "first +5%", "5% uniform", "left-over mass 3% to last", "square root of chances 10% of steps", "third and fourth swapped", "chances rounded to 1/64"]
def go(a):
    fi, ci, s = a; r = np.random.default_rng(100000 + fi * 1000 + ci * 100 + s); X = list(json.load(open(sim.f)).values())[0]; i = r.choice(len(X), 5000, False); R = A.rows([(X[k][0], dict(X[k][1])) for k in i], "vllm"); c = sim.C[ci]; n = 5000
    P, lo = probs(R, c); Q = fault(F[fi], P, lo); cs = np.cumsum(Q, 1); j = np.minimum((r.random((n, 1)) * cs[:, -1:] > cs).sum(1), 20); own = np.where(j < 20, R[0][np.arange(n), np.minimum(j, 19)], R[0][:, -1] - .5); R = (R[0], own, j, R[3], R[4]); q = {k: np.full(n, float(x)) for k, x in zip(("T", "topp", "topk", "minp"), c)}
    Lp, names, forb, st = S.table(R, q); Lv, _ = S.values(R, q); hit = lambda e: int(np.argmax(e >= 3)) + 1 if (e >= 3).any() else 99999; ep = S.evidence(Lp)[0]; ev = S.evidence(Lv)[0]; a, b, _ = S.counts(st, n)
    return fi, ci, hit(S.both(Lv, Lp)), hit(ep), hit(ev), a < 1e-3, b < 1e-3, int(forb.sum()), names[int(np.argmax(Lp.sum(1)))]
if __name__ == "__main__":
    t = Pool(20).map(go, [(f, c, s) for f in range(len(F)) for c in range(6) for s in range(10)], chunksize=5)
    print("fault | client | both: found of 10, median tokens | places | values | last count | fit | forbidden")
    for f in range(len(F)):
        for c in range(6):
            z = [x for x in t if x[:2] == (f, c)]; g = lambda k: f"{sum(x[k] < 99999 for x in z):2} {int(np.median([x[k] for x in z])):6}"; print(f"{F[f]:36} {str(sim.C[c]):20} | {g(2)} | {g(3)} | {g(4)} | {sum(x[5] for x in z):2} | {sum(x[6] for x in z):2} | {sum(x[7] for x in z)} | {z[0][8]}")
