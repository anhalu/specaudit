"""False alarms of the fit test at 1 in 10,000, with and without a minimum total variance. Needs cert/ of branch path/saved on sys.path. python3 fit.py prep | sim | finds"""
import os, sys, json, glob, math, time; sys.path.insert(0, os.environ["CERT"])
import numpy as np, saved as M
P = M.PROCS; O = M.OUT; LEN = (200, 1000, 6000, 30000); GRID = (0, 5, 10, 20, 30, 50, 100, 200, 500); NEED = int(os.environ.get("NEED", 200000)); JOBS = int(os.environ.get("JOBS", 16)); KINDS = ["T .7 top_p .8 top_k 20", "T 1 top_p .95", "T .7 min_p .05 top_p .95", "T 1", "T .7 top_k 10", "T 1.2 min_p .1", "T .2 top_p .8", "T .2, no filter"]
ZP = 3.2905                                                                  # p below 1e-3 is kept


def sim(z):
    c, kind, half, job = z; M.length(20); r = np.random.default_rng([c, kind == "peaked", 7000 + half, job]); R, q, W = M.clean(c); ok, Q, g, v = M.parts(R, q)
    if kind == "peaked": s = np.flatnonzero(ok.any(1) & (Q[:, 0] >= .9)); r.shuffle(s); s = s[:len(s) // 200 * 200]; R = tuple(x[s] for x in R); q = {k: x[s] for k, x in q.items()}; ok, g, v = ok[s], g[s], v[s]
    cum, _ = M.drawer(R, q); n = len(cum); B = n // 200; tell = np.flatnonzero((v > 1e-12) & ok.any(1)); cum, ok, g, v = cum[tell], ok[tell], g[tell], v[tell]; block = tell // 200; at = np.arange(len(tell)); cum = cum / cum[:, -1:]
    G = np.where(ok, g, 0.); G = np.concatenate([G, np.zeros((len(G), 1))], 1); U = np.concatenate([ok, np.zeros((len(ok), 1), bool)], 1); total = {m: 0 for m in LEN}; passed = {m: np.zeros(len(GRID), int) for m in LEN}; keep = {m: [] for m in LEN}
    for _ in range(math.ceil(NEED / (n // 30000) / JOBS)):
        j = (r.random((len(tell), 1)) >= cum).sum(1); a = np.bincount(block, G[at, j], B); b = np.bincount(block, np.where(U[at, j], v, 0.), B); i = r.permutation(B)
        for m in LEN:
            h = m // 200; x = i[:B // h * h].reshape(-1, h); va = b[x].sum(1); zz = a[x].sum(1) / np.sqrt(np.maximum(va, 1e-18)); total[m] += len(x); passed[m] += (va[:, None] >= np.array(GRID)).sum(0); f = np.abs(zz) > ZP; keep[m] += list(zip(zz[f].tolist(), va[f].tolist()))
    return c, kind, half, n, len(tell) / n, float(v.sum() / n), total, passed, keep


def prep():
    os.makedirs(M.C, exist_ok=True); J = [("lon", s, l) for s in "12" for l in "ABCDEFGHIJ-"] + [("mix", "raw/mixed-traffic/build-19-dec", r) for r in (30, 150)]
    for z in M.pool(M.load, J): pass
    print("prepared", len(os.listdir(M.C)))


def run_sim():
    t = time.time(); Z = {}
    for c, kind, half, n, tell, var, total, passed, keep in M.pool(sim, [(c, k, h, j) for j in range(JOBS) for c in range(8) for k in ("all", "peaked") for h in (0, 1)]):
        for m in LEN:
            x = Z.setdefault(f"{c}|{kind}|{'AB'[half]}|{m}", dict(kind=KINDS[c], rows=kind, half="AB"[half], tokens=m, pool=n, tell=tell, var_per_token=var, streams=0, passed=[0] * len(GRID), out=[])); x["streams"] += total[m]; x["passed"] = [a + int(b) for a, b in zip(x["passed"], passed[m])]; x["out"] += keep[m]
    json.dump(Z, open(O + "/sim.json", "w")); print("sim", round(time.time() - t), "s")


def finds(name):
    """(kind of rows, tokens): [(z, variance)] of the pieces, in order"""
    M.length(20); _, R, q, W = M.get(name, 20); ok, Q, g, v = M.parts(R, q); n = len(ok); at = np.arange(n); k = np.minimum(R[2], 19); u = (R[2] < 20) & ok[at, k]; a = np.where(u, g[at, k], 0); b = np.where(u, v, 0); pk = np.flatnonzero(ok.any(1) & (Q[:, 0] >= .9)); out = {}
    for w, s in (("all", at), ("peaked", pk)):
        for m in LEN:
            if m == 30000 and w == "peaked": h = [s]                          # all that there are
            else: h = s[:len(s) // m * m].reshape(-1, m)
            out[f"{w}|{m}"] = [(float(a[x].sum() / max(b[x].sum(), 1e-18) ** .5), float(b[x].sum()), len(x)) for x in h]
    return name, out


if __name__ == "__main__":
    if sys.argv[1] == "prep": prep()
    if sys.argv[1] == "sim": run_sim()
    if sys.argv[1] == "finds": json.dump(dict(M.pool(finds, M.streams("s"))), open(O + "/finds.json", "w")); print("finds")
