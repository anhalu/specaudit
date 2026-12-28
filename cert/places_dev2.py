"""Second list on development data: rows of the first sealed set, saved streams, right servers."""
import sys, json, gzip, glob, os; sys.path[:0] = ["/tmp/lost", "/tmp/lost/clean/cert", "/tmp/lost/clean/kit"]; os.environ["OUT"] = "x"
import numpy as np, applied as A, places as S, sealed, multiprocessing
D = "DATA/"
def judge(ans, T, p, k, m):
    X = [y for x in ans for y in x]; n = len(X); R = A.rows(X, "vllm"); q = {a: np.full(n, float(v)) for a, v in zip(("T", "topp", "topk", "minp"), (T, p, max(0, k), m))}; L, names, forb, st = S.table(R, q, S.whose(ans)); Lv, _ = S.values(R, q); e = S.both(Lv, L); w = int(np.argmax(L.sum(1))); return n, int(forb.sum()), int(np.argmax(e >= 3)) + 1 if (e >= 3).any() else None, round(float(e.max()), 1), names[w] if e.max() >= 3 else ""
def one(z):
    if z[0] == "set": return f"set 1 {z[1]} client {z[2] + 1}", judge([[(t, dict(l)) for t, l in x] for x in json.load(open(f"{D}raw/sealed-faults/round-1/rows-{z[1]}.json"))[z[2]]], *sealed.CL[z[2]])
    d, c, p = z[1:]; Y = [y for f in sorted(glob.glob(d + "/raw-150-*.gz")) for y in json.load(gzip.open(f)) if y[0] == c and not isinstance(y[5], str)]; Y.sort(key=lambda y: y[3]); return "/".join(d.split("/")[-2:]) + " " + c, judge([[(t, dict(l)) for t, l in y[5]] for y in Y][:150], p["temperature"], p["top_p"], p["top_k"], p["min_p"])
if __name__ == "__main__":
    W = [("set", l, c) for l in sealed.LABELS for c in range(6)]
    for d in [x for p in ("*sh35/share-0.1", "*shcl/share-0.1", "*gm35/share-0.1?", "*gmcl/share-0.1?", "*clmx") for x in sorted(glob.glob(D + "20261225" + p))]: W += [("s", d, c, p) for c, (_, p) in json.load(open(d + "/mixed.json"))["clients"].items() if p["temperature"]]
    for h, o in multiprocessing.get_context("fork").Pool(22).imap(one, W, chunksize=1): print(h, "|", *o, flush=True)
