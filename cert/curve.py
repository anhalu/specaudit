"""No server. curve FOLDER...: rows saved by cert/sealed.py with SEALED_EACH=150, read at four lengths by the unchanged cert/places.py; the keys are open, so this is a detection curve, not a blind test.
right FILE: how often does the goodness of fit accuse a right server at 1 in 1,000? Real rows of answers without a filter, the token drawn by a plain rule in 64 bits.
even FILE CLIENT SEED: the same for one client; right starts these."""
import json, multiprocessing, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
import numpy as np, math, applied as A, places as S
CL = [(.7, .8, 20, 0.), (1., .95, 0, 0.), (.7, .95, 0, .05), (1., 1., 0, 0.), (.7, 1., 10, 0.), (1.2, 1., 0, .1)]; LABELS = list("ABCDEFGHIJ") + ["-"]; AT = (3000, 6000, 15000, 30000); READ = ("forbidden", "last", "fit", "ours")
def one(z):
    d, lab, c = z; ans = [[(t, dict(l)) for t, l in x] for x in json.load(open(f"{d}/rows-{lab}-{c}.json"))]; X = [y for x in ans for y in x]; n = len(X); R = A.rows(X, "vllm"); W = S.whose(ans); del ans, X
    q = {k: np.full(n, float(v)) for k, v in zip(("T", "topp", "topk", "minp"), CL[c])}; Lp, names, forb, st = S.table(R, q, W); w = names[int(np.argmax(Lp.sum(1)))]; Lv, _ = S.values(R, q); b = S.both(Lv, Lp); out = []
    for m in AT: last, fit, dc = S.counts(st, min(m, n)); out.append(dict(forbidden=int(forb[:m].sum()), last=last, fit=fit, due=dc, ours=float(b[:m].max()), end=float(b[:m][-1])))
    return dict(dir=d, label=lab, client=c, tokens=n, first=int(np.argmax(b >= 3)) + 1 if b.max() >= 3 else None, at=out, place=w)
def seen(x): return dict(forbidden=x["forbidden"] > 0, last=x["last"] < 1e-3, fit=x["fit"] < 1e-3, ours=x["ours"] >= 3)
def curve(*D):
    J = [(d, l, c) for d in D for l in LABELS for c in range(6)]; Z = multiprocessing.get_context("fork").Pool(int(os.environ.get("PROCS", 24))).map(one, J, chunksize=1); json.dump(Z, open("curve.json", "w"))
    for z in Z: print(z["dir"].split("-")[-1], z["label"], "client", z["client"] + 1, z["tokens"], "| ours first at", z["first"], "| end", " ".join(f"{x['end']:.1f}" for x in z["at"]), "| fit", " ".join(f"{x['fit']:.0e}" for x in z["at"]), "| last", " ".join(f"{x['last']:.0e}" for x in z["at"]), "| forbidden", z["at"][-1]["forbidden"], "|", z["place"] if z["first"] else "")
    for name, C in (("all six clients", range(6)), ("clients 1 to 3, the kinds that the one-file check sends", range(3))):
        print(f"\n{name}\n| set, label | " + " | ".join(f"{r}: clients at " + "/".join(f"{m // 1000}k" for m in AT) for r in READ) + " |")
        T = {}
        for d in D:
            for l in LABELS:
                g = {r: [sum(seen(z["at"][i])[r] for z in Z if (z["dir"], z["label"]) == (d, l) and z["client"] in C) for i in range(4)] for r in READ}; T[d, l] = g; print(f"| {d.split('-')[-1]} {l} | " + " | ".join("/".join(map(str, g[r])) for r in READ) + " |")
        T = [g for (d, l), g in T.items() if l != "-"]
        for r in READ: print("labels with at least one client, of 20 (correct ones included):", r, [sum(g[r][i] > 0 for g in T) for i in range(4)])
        print("two counts", [sum(g["forbidden"][i] + g["last"][i] > 0 for g in T) for i in range(4)], "ours or fit", [sum(g["ours"][i] + g["fit"][i] > 0 for g in T) for i in range(4)])
def even(f, c, seed, reps=400):
    r = np.random.default_rng(seed); X = [(t, dict(l)) for t, l in list(json.load(open(f)).values())[0]]; N = len(X) // 200 * 200; X = X[:N]; R = A.rows(X, "vllm"); c = tuple(c); q = {k: np.full(N, float(x)) for k, x in zip(("T", "topp", "topk", "minp"), c)}; lp = R[0]
    lo, hi, up, w, pcut, mcut, sure = S.kept(R, q); Q = w * lo; Q /= np.maximum(Q.sum(1, keepdims=True), 1e-300); lq = np.where(lo, np.log(np.maximum(Q, 1e-300)), 0.); m = (Q * lq).sum(1); v = np.maximum((Q * lq ** 2).sum(1) - m ** 2, 0)
    rest = np.maximum(0, 1 - np.exp(lp).sum(1)) * np.exp(-lp[:, 0] / c[0]) * np.exp(lp[:, -1] * (1 / c[0] - 1)); on = np.ones(w.shape, bool); tail = np.ones(N, bool)
    if c[3]: on &= w >= c[3]; tail &= w[:, -1] >= c[3]
    if c[2]: on &= np.arange(20) < c[2]; tail[:] = False
    y = w * on; Z = y.sum(1) + rest * tail
    if c[1] < 1: on &= np.cumsum(y, 1) - y < (c[1] * Z)[:, None]; tail &= y.sum(1) < c[1] * Z; y = w * on
    cum = np.cumsum(np.concatenate([y, (rest * tail)[:, None]], 1), 1); at = np.arange(N); out = {30: [], 150: []}
    for _ in range(reps):
        j = (r.random((N, 1)) * cum[:, -1:] > cum).sum(1); k = np.minimum(j, 19); u = sure & (j < 20) & lo[at, k]; a = (np.where(u, lq[at, k] - m, 0)).reshape(-1, 200).sum(1); b = np.where(u, v, 0).reshape(-1, 200).sum(1)
        i = r.permutation(len(a))                                           # every draw is used once: right servers that share no token
        for size, o in out.items(): o += [a[x].sum() / max(math.sqrt(b[x].sum()), 1e-9) for x in i[:len(a) // size * size].reshape(-1, size)]
    return c, len(a), {s: [(int(z > 0), math.erfc(abs(z) / 2 ** .5)) for z in o] for s, o in out.items()}
def right(f):
    C = CL + [(.2, .8, 0, 0.)]; Z = multiprocessing.get_context("fork").Pool(int(os.environ.get("PROCS", 24))).starmap(even, [(f, c, 1000 * i + s) for i, c in enumerate(C) for s in range(12)], chunksize=1)
    for c in C:
        for s in (30, 150): p = [x for k, _, o in Z if k == c for x in o[s]]; print(c, f"{s * 200:,} tokens, {len(p):,} right servers (from {[n for k, n, _ in Z if k == c][0]} answers): p below 1 in 1,000: {sum(x[1] < 1e-3 for x in p)} (tokens too likely {sum(x[1] < 1e-3 and x[0] for x in p)}); below 1 in 100: {np.mean([x[1] < .01 for x in p]):.2%}", flush=True)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
