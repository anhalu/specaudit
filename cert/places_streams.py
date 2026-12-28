"""Saved streams with the list that knows no defect. Rows of a client in the order in which its requests STARTED; a row counts when its answer and all earlier ones of this client have ended. A forbidden token counts when its answer has ended."""
import sys, gzip, json, glob; sys.path[:0] = ["/tmp/lost/clean/cert", "/tmp/lost/clean/kit"]
import numpy as np, applied as A, places as S, answercheck as a, multiprocessing
def one(z):
    d, c, rows = z; res = json.load(open(d + "/mixed.json")); p = res["clients"][c][1]; Y = []; ALL = json.load(gzip.open(f"{d}/sums-{rows}.json.gz")); t0 = min(y["start"] for y in ALL); eng = res["engine"]
    for f in sorted(glob.glob(f"{d}/raw-{rows}-*.gz")): Y += [y for y in json.load(gzip.open(f)) if y[0] == c and not isinstance(y[5], str)]
    Y.sort(key=lambda y: y[3]); X = [(t, dict(l)) for y in Y for t, l in y[5]]; n = len(X); own = np.concatenate([np.full(len(y[5]), i) for i, y in enumerate(Y)]); ready = np.maximum.accumulate([y[4] for y in Y]); R = A.rows(X, "vllm"); v = lambda x: np.full(n, float(x)); q = dict(T=v(p["temperature"]), topp=v(p["top_p"]), topk=v(max(0, p["top_k"])), minp=v(p["min_p"]))
    Lp, names, forb, st = S.table(R, q); Lv, _ = S.values(R, q); e = S.both(Lv, Lp); w = int(np.argmax(Lp.sum(1))); out = dict(client=c, tokens=n, forbidden=int(forb.sum()), end=round(float(e[-1]), 1), top=round(float(e.max()), 1), place=names[w])
    def at(i, t): return (i + 1, sum(y["tokens"] for y in ALL if y["end"] <= t), round(t - t0, 1))
    if (e >= 3).any(): i = int(np.argmax(e >= 3)); out["ruled"] = at(i, ready[own[i]])
    if forb.any(): i = min(np.flatnonzero(forb), key=lambda i: Y[own[i]][4]); out["token"] = at(int(i), Y[own[i]][4])
    return d, rows, res["version"], out
D = "DATA/"
if __name__ == "__main__":
    W = []
    for g, rows in ((x, r) for p in ("*sh35/share-*", "*shcl/share-*", "*gm35/share-*", "*gmcl/share-*", "*clmx", "*mx35", "*mx26") for x in sorted(glob.glob(D + "20261225" + p)) for r in ((150,) if "share" in p else (30, 150))):
        if glob.glob(g + "/mixed.json"): W += [(g, c, rows) for c, (_, p) in json.load(open(g + "/mixed.json"))["clients"].items() if p["temperature"]]
    Z = {}
    for d, rows, ver, o in multiprocessing.get_context("fork").Pool(20).imap(one, W, chunksize=1): Z.setdefault((d, rows, ver), []).append(o)
    for (d, rows, ver), L in Z.items():
        f = sorted((x[k][2], k, x["client"], x[k][1]) for x in L for k in ("ruled", "token") if k in x); r = sorted((x["ruled"][2], x["client"]) for x in L if "ruled" in x); print(f"\n== {'/'.join(d.split('/')[-2:])} {rows} rows {ver}: " + (f"ACCUSED after {f[0][0]} s, {f[0][3]:,} tokens served, by {f[0][1]} of '{f[0][2]}'" if f else "nobody accused"))
        for x in L: print("  ", {k: v for k, v in x.items() if k not in ("place",) or "ruled" in x})
