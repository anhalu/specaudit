"""Evidence against each assumed error of top-p, for the figure of the paper. Needs the saved answers and cert/applied.py (branch applied-parameters-measured, commit 360f19cd).
Run in the folder that holds applied.py: python3 evidence_data.py <folder with the runs>  -> evidence.json. Values are log10; null: the value forbids a returned token."""
import sys, json, gzip, glob, inspect, numpy as np, applied as A
from multiprocessing import Pool
src = inspect.getsource(A.measure); i = src.index("    for f in knobs:\n        x = "); ns = dict(vars(A)); exec(src[:i].replace("def measure", "def curve") + "    return H, ev, no\n", ns); D = sys.argv[1]
G = {"release": "*tr35/release.alone.card.gz", "topp*0.99": "*tr35/topp_0.99.alone.card.gz", "topp*1.001": "*tr35/topp_1.001.alone.card.gz", "topp*0.999": "*tr9/topp_0.999.alone.card.gz", "0.26.0": "*213416Z-hrd/release.ordinary.gz"}
C = {"release": "*ht35/release.json", "topp*0.999": "*hpv/topp_0.999.json", "topp*1.01": "*hpv/topp_1.01.json"}
def one(a):
    part, name, pat = a; f, = glob.glob(D + "/" + pat)
    if part == "traffic":
        X = [(int(t), {int(k): v for k, v in it}) for w in json.load(gzip.open(f)) for t, it in w]; q = dict(T=.7, topp=.8, topk=20, minp=0); q = {k: np.full(len(X), float(v)) for k, v in q.items()}
    else:
        d = json.load(open(f)); X = []; Q = []
        for s, ans in zip(d["S"], d["A"]):
            if s["knob"] == "topp": X += [(t, {int(k): v for k, v in r.items()}) for ((t, r),) in ans]; Q += [s["q"]] * len(ans)
        q = {k: np.array([float(x[k]) or (1. if k == "topp" else 0.) for x in Q]) for k in ("T", "topp", "topk", "minp")}
    knobs = ["topp", "topk", "T"] if part == "traffic" else ["topp", "T"]
    H, ev, no = ns["curve"](A.rows(X, "vllm"), q, knobs, "vllm")
    return dict(part=part, server=name, file="/".join(f.split("/")[-2:]), tokens=len(X), curve=sorted([round(e * 100, 3), None if n else round(float(v) / np.log(10), 2)] for (k, e), v, n in zip(H, ev, no) if k in ("declared", "topp")))
if __name__ == "__main__":
    with Pool(5) as p: R = p.map(one, [("traffic", k, v) for k, v in G.items()] + [("cut", k, v) for k, v in C.items()], 1)
    json.dump(R, open("evidence.json", "w")); [print(r["part"], r["server"], r["tokens"], r["curve"]) for r in R]
