"""Saved streams judged again: the frozen program with and without the named line 'last allowed token lost'. Same order of answers as cert/mixed.py. No GPU."""
import gzip, json, math, os, sys, glob
sys.path.insert(0, "/tmp/lost/clean/kit"); import answercheck as a
from operator import add
from multiprocessing import Pool
def ev(whole, own0, never0, M, use):                      # evidence against the sent values with the alternatives in `use`
    if never0: return math.inf
    w = [M[j][0] for j in use]; size = len(M); norm = math.log(sum(math.exp(M[j][0]) for j in use) if min(w) < 0 else sum(w)); L = [whole[j] + M[j][0] - norm for j in use if whole[size + j] < .5]; t = max(L); return (t + math.log(sum(math.exp(y - t) for y in L)) - own0) / math.log(10)
def one(f):
    d = os.path.dirname(f); res = json.load(open(d + "/mixed.json")); cl = res["clients"]; eng = res["engine"]; Y = json.load(gzip.open(f)); t0 = min(y["start"] for y in Y); out = []
    for c, (_, p) in cl.items():
        if not p["temperature"]: continue
        T = a.tries(p, eng); M = a.mixtures(T); jl = [j for j, m in enumerate(M) if T[m[2]][0] == "lost"]; jp = [j for j in range(len(M)) if j not in jl]; w = [0.] * (2 * len(M)); own = never = own_n = every = forb = 0; hit = {}
        for y in Y:
            every += y["tokens"]
            if y["client"] != c or "sums" not in y: continue
            S = y["sums"]; own_n += y["tokens"]; forb += len(y["forbidden"]); w = list(map(add, w, S["all"])); own += S["own"][0]; never += S["never"][0]
            for who, line in S["doubt"]:
                if 0 in who: w = [x - z for x, z in zip(w, line)]
            for n, use in (("with", jl + jp), ("without", jp)):
                e = ev(w, own, 0, M, use); hit[n + " last"] = round(e, 2)
                if e >= 3 and n not in hit: hit[n] = (own_n, every, round(y["end"] - t0, 1))
            if forb and "forbidden" not in hit: hit["forbidden"] = (own_n, every, round(y["end"] - t0, 1))
        out.append((c, own_n, forb, hit))
    return "/".join(f.split("/")[-3:]), res["version"], out
if __name__ == "__main__":
    D = "DATA/"; F = sorted(set(glob.glob(D + "20261225*/share-*/sums-*.gz") + glob.glob(D + "20261225*sa-m*/sums-*.gz") + glob.glob(D + "20261225*cl*/sums-*.gz")))
    with Pool(12) as P:
        for f, v, out in P.imap(one, F):
            print(f"\n== {f} | {v}")
            for c, n, forb, h in out: print(f"  {c:42} own {n:8,} forbidden {forb:4} | first forbidden {h.get('forbidden')} | 1000:1 with {h.get('with')} (end {h.get('with last')}) | WITHOUT the line {h.get('without')} (end {h.get('without last')})")
