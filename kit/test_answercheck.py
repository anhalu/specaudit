"""judge() of answercheck.py against the rule of cert/httpcheck.py: on random rows, and on every saved row of ordinary traffic (files as arguments, sglang or vllm before each)."""
import gzip, json, math, os, random, sys
from collections import Counter
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../cert"]; import answercheck as a, httpcheck as h
bad = 0; C = Counter()


def same(lp, tok, q, eng):
    global bad
    h.SGL = eng == "sglang"; p = dict(a.OFF, temperature=q["T"], top_p=q["topp"] or 1.0, top_k=q["topk"], min_p=q["minp"]); x = a.judge(a.Row(lp, q["T"] if eng == "vllm" else 1.0), tok, p, eng)[0]; y = {"in": "allowed", "out": "forbidden", "open": "open"}[h.allowed(lp, tok, q)]; C[eng, x] += 1; bad += x != y


r = random.Random(1)
for eng in ("vllm", "sglang"):
    for _ in range(8000):
        g = r.choice([0, .125, .5]); q = dict(h.PLAIN, T=r.choice([1, .7, .3]), topp=r.choice([0, .5, .8, .95]), minp=r.choice([0, .05, .2]), topk=r.choice([0, 3, 20])); s = [r.gauss(0, 3) for _ in range(300)]; s = [round(x / g) * g for x in s] if g else s; s = [x / q["T"] for x in s] if eng == "sglang" else s; z = math.log(sum(map(math.exp, s))); o = sorted(range(300), key=lambda t: -s[t])
        for t in r.sample(o[:26], 6): row = {u: s[u] - z for u in o[:20]}; row[t] = s[t] - z; same(row, t, q, eng)
for eng in ("vllm", "sglang"):               # top_k above the 20 shown tokens, against the exact law on full rows
    wrong = 0; D = Counter()
    for _ in range(3000):
        T = r.choice([1, .7]); p = dict(a.OFF, temperature=T, top_k=r.choice([21, 30, 50]), top_p=r.choice([1.0, .95, .99]), min_p=r.choice([0, 0, .01])); s = [r.gauss(0, 1.5) / (T if eng == "sglang" else 1) for _ in range(300)]; z = math.log(sum(map(math.exp, s))); o = sorted(range(300), key=lambda t: -s[t]); w = [math.exp((s[t] - s[o[0]]) / (T if eng == "vllm" else 1)) for t in o]
        n = min(p["top_k"], sum(x >= p["min_p"] for x in w)); Z = sum(w) if eng == "sglang" else sum(w[:n]); ok = [i < n and (p["top_p"] == 1 or sum(w[:i]) < p["top_p"] * Z) for i in range(300)]
        for i in r.sample(range(70), 8): row = {t: s[t] - z for t in o[:20]}; row[o[i]] = s[o[i]] - z; v = a.judge(a.Row(row, T if eng == "vllm" else 1.0), o[i], p, eng)[0]; D[v] += 1; wrong += v != "open" and (v == "allowed") != ok[i]
    print("top_k above 20", eng, "contradictions to the exact law", wrong, dict(D)); bad += wrong
print("random rows: verdicts that differ", bad, dict(C)); n = 0
for eng, f in zip(sys.argv[1::2], sys.argv[2::2]):
    for w in json.load(gzip.open(f)):
        for tok, row in w: same({int(k): v for k, v in row}, int(tok), dict(h.PLAIN, T=.7, topp=.8, topk=20), eng); n += 1
print("saved rows:", n, "tokens, verdicts that differ in all", bad, dict(C)); sys.exit(bool(bad))
