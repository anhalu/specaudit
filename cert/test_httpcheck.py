"""The rule of httpcheck.py against the exact law on full rows of 400 tokens, for both engines' order of the filters."""
import math, random, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import httpcheck as h
from collections import Counter
for sgl in (False, True):
    h.SGL = sgl; r = random.Random(1); bad = 0; C = Counter()
    for _ in range(6000):
        q = dict(h.PLAIN, T=r.choice([1, .7, .3]), topp=r.choice([0, .5, .8, .95]), minp=r.choice([0, .05, .2]), topk=r.choice([0, 3, 20])); s = [r.gauss(0, 3) for _ in range(400)]
        if sgl: s = [x / q["T"] for x in s]
        z = math.log(sum(map(math.exp, s))); lp = [x - z for x in s]; o = sorted(range(400), key=lambda t: -lp[t]); p = [math.exp(lp[t] / (1 if sgl else q["T"])) for t in o]
        k = sum(x >= q["minp"] * p[0] for x in p) if q["minp"] else 400; k = min(k, q["topk"] or 400); Z = sum(p) if sgl else sum(p[:k])
        if q["topp"]:
            a = 0.; n = 0
            for x in p:
                if a > q["topp"] * Z or n == 400: break
                a += x; n += 1
            k = min(k, n)
        for j in list(range(min(k + 2, 40)))[-4:] + r.sample(range(40), 3): row = {t: lp[t] for t in o[:20]}; row[o[j]] = lp[o[j]]; v = h.allowed(row, o[j], q); C[v] += 1; bad += v != "open" and (v == "in") != (j < k)
    print("sglang" if sgl else "vllm", "disagreements", bad, dict(C)); assert not bad
r = random.Random(2)                       # placement: every setting must be decided by its own row
for sgl in (False, True):
    h.SGL = sgl; rows = []; full = []
    for _ in range(448): s = [r.gauss(0, 3) + (8 if t < 4 else 0) for t in range(400)]; z = math.log(sum(map(math.exp, s))); o = sorted(range(400), key=lambda t: -s[t]); full.append(s); rows.append({t: s[t] - z for t in o[:20]})
    S = h.place(rows); C = Counter()
    for s in S:
        row = rows[s["ctx"]]
        if sgl: T = s["q"]["T"]; f = full[s["ctx"]]; z = math.log(sum(math.exp(x / T) for x in f)); row = {t: f[t] / T - z for t in row}
        C[s["knob"], s["side"], h.allowed(row, s["tok"], s["q"])] += 1
    print(dict(C)); assert all(v == {"inside": "in", "outside": "out"}[a] for _, a, v in C)

for sgl in (False, True):                  # coarse scores with many ties: no verdict may contradict an engine that keeps all ties at rank k, nor one that cuts them
    h.SGL = sgl; r = random.Random(4); bad = 0; C = Counter()
    for _ in range(6000):
        q = dict(h.PLAIN, T=r.choice([1, .7]), topp=r.choice([.5, .8, .95]), minp=r.choice([0, 0, .05]), topk=r.choice([3, 20, 20])); g = r.choice([.125, .5]); s = [round(r.gauss(0, 2.5) / g) * g for _ in range(300)]
        if sgl: s = [x / q["T"] for x in s]
        z = math.log(sum(map(math.exp, s))); lp = [x - z for x in s]; o = sorted(range(300), key=lambda t: -lp[t]); w = {t: math.exp(lp[t] / (1 if sgl else q["T"])) for t in o}; kth = lp[o[q["topk"] - 1]]; m = {t for t in o if w[t] >= q["minp"] * w[o[0]]}
        for keep in (True, False):
            K = [t for i, t in enumerate(o) if t in m and (lp[t] >= kth - 1e-9 if keep else i < q["topk"])]; Z = sum(w.values()) if sgl else sum(w[t] for t in K); ok = {t for t in K if sum(w[u] for u in o if lp[u] > lp[t] + 1e-9 and (sgl or u in m)) <= q["topp"] * Z}
            for t in o[:24]:
                row = {u: lp[u] for u in o[:20]}; row[t] = lp[t]; v = h.allowed(row, t, q); C[v] += 1; bad += v == "out" and t in ok
    print("ties", "sglang" if sgl else "vllm", "contradictions", bad, dict(C)); assert not bad
