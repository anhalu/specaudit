"""Development data: saved clients of streams with known defects and of repaired builds."""
import sys, gzip, json, glob; sys.path[:0] = ["/tmp/lost", "/tmp/lost/clean/cert"]
import numpy as np, applied as A, places as S
from multiprocessing import Pool
def one(d):
    res = json.load(open(d + "/mixed.json")); Y = []
    for f in sorted(glob.glob(d + "/raw-*.gz")):
        if "raw-30-" in f: continue
        Y += json.load(gzip.open(f))
    Y.sort(key=lambda y: y[3]); out = []
    for c, (_, p) in res["clients"].items():
        if not p["temperature"]: continue
        X = [(t, dict(l)) for y in Y if y[0] == c and not isinstance(y[5], str) for t, l in y[5]][:20000]; n = len(X); R = A.rows(X, "vllm"); v = lambda x: np.full(n, float(x)); q = dict(T=v(p["temperature"]), topp=v(p["top_p"]), topk=v(p["top_k"] if p["top_k"] > 0 else 0), minp=v(p["min_p"]))
        L, names, forb, st = S.table(R, q); e, C = S.evidence(L); hit = np.argmax(e >= 3) + 1 if (e >= 3).any() else None; top = np.argsort(-C[:, -1])[:2]; cp, gp, dc = S.counts(st, n)
        out.append(f"  {c:42} {n:6} tokens, usable {st['use'].mean():.0%}, forbidden {int(forb.sum())} first {int(np.argmax(forb)) + 1 if forb.any() else None} | places: 1000:1 at {hit}, end {e[-1]:.2f}, max {e.max():.2f}, best {[(names[i][0], round(names[i][1], 2), round(C[i, -1] / 2.3026, 1)) for i in top]} | last due/came {dc[0]:.0f}/{dc[1]} p {cp:.1e} | fit p {gp:.1e}")
    return "/".join(d.split("/")[-2:]) + " " + res["version"], out
D = "DATA/"
if __name__ == "__main__":
    F = [x for p in ("*sh35/share-0.1", "*shcl/share-0.1", "*gm35/share-0.1?", "*gmcl/share-0.1?", "*clmx", "*mx35") for x in sorted(glob.glob(D + "20261225*" + p[1:]))]
    with Pool(12) as P:
        for h, o in P.imap(one, F): print("==", h); print("\n".join(o), flush=True)
