"""Compares an answer file of a mutant with those of the stock server (same seeds): cmp.judge(file, [stock files]) -> what differs, by kind of request."""
import collections, gzip, json, math
load = lambda f: json.load(gzip.open(f, "rt"))["res"]
def ptail(k, lam):   # P(Poisson(lam) >= k)
    if k <= 0: return 1.0
    if k <= lam: return 1.0
    t = math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1)) if lam > 0 else 0.0; s = t; j = k
    while t > s * 1e-12 and j < k + 1000: j += 1; t *= lam / j; s += t
    return min(1.0, s)
def pair(a, b):   # two answers to one request: tokens compared, first difference or not, fields that differ although the tokens are the same
    n = d = 0; F = set()
    if "choices" not in a or "choices" not in b: return 0, 0, set() if a.get("code") == b.get("code") else {"status"}
    if len(a["choices"]) != len(b["choices"]): return 0, 0, {"number of choices"}
    if a["pids"] != b["pids"]: return 0, 0, {"prompt tokens"}
    for x, y in zip(a["choices"], b["choices"]):
        i = next((k for k, (u, v) in enumerate(zip(x["ids"], y["ids"])) if u != v), None); m = min(len(x["ids"]), len(y["ids"]))
        if i is None and len(x["ids"]) != len(y["ids"]): i = m; F.add("length with the same tokens")
        n += m if i is None else i + 1; d += i is not None
        if i is None:
            for k in ("t", "f", "sr", "i"):
                if x[k] != y[k]: F.add({"t": "text", "f": "finish_reason", "sr": "stop_reason", "i": "index"}[k])
            if (x["toks"] or []) != (y["toks"] or []): F.add("token texts")
        q = len(x["ids"]) if i is None else i
        if (x["lp"] is None) != (y["lp"] is None): F.add("log-probabilities missing")
        elif x["lp"]:
            if any(abs((u or 0) - (v or 0)) > .25 for u, v in zip(x["lp"][:q], y["lp"][:q])): F.add("log-probabilities")
            if x["top"] and y["top"] and any(u and v and (len(u) != len(v) or len(set(u) & set(v)) < .6 * len(v)) for u, v in zip(x["top"][:q], y["top"][:q])): F.add("top log-probabilities")
        if json.dumps(x["pl"])[:40] != json.dumps(y["pl"])[:40]: F.add("prompt log-probabilities")
    if d == 0 and a["usage"] != b["usage"]: F.add("usage")
    return n, d, F
def seeded(res, refs, k):   # hazard of the first difference for each token compared, for this file and for stock against stock
    def rate(A, Bs):
        n = d = r = 0; F = collections.Counter()
        for B in Bs:
            for i, a in A.get(k, {}).items():
                b = B.get(k, {}).get(i)
                if b is None: continue
                x, y, f = pair(a, b); n += x; d += y; r += 1; F.update(f)
        z = len(Bs); return n / z, d / z, {f: c / r for f, c in F.items()} if r else {}
    q = len(res.get(k, {}))   # requests of this kind: a field must differ clearly more often than between two stock servers
    n, d, F = rate(res, refs); S = [rate(refs[i], refs[:i] + refs[i + 1:]) for i in range(len(refs))]; n0 = sum(s[0] for s in S); d0 = sum(s[1] for s in S); h0 = (d0 + .5) / max(n0, 1); F0 = collections.Counter()
    for s in S: [F0.update({f: c / len(S)}) for f, c in s[2].items()]
    return dict(n=round(n), d=round(d, 1), h=d / n if n else 0, h0=h0, p=ptail(int(d), n * h0 * 1.5), fields={f: [round(c, 4), round(F0[f], 4)] for f, c in F.items() if c - F0[f] >= .01 and ptail(round(c * q), q * F0[f] * 1.5 + .5) < 1e-3})
def rows(res, k, kpar, ppar, T, mp):   # drawn tokens against the documented law, computed from the raw log-probabilities the server returns
    S = collections.defaultdict(lambda: [0.0, 0.0]); n = 0
    for r in res.get(k, {}).values():
        for c in r.get("choices", []):
            if not c["top"]: continue
            seen = set()
            for x, row in zip(c["ids"], c["top"]):
                try: L = sorted(((v, int(t.split(":")[-1])) for t, v in row.items()), reverse=True)[:20]
                except ValueError: break
                w = [math.exp(v / T) for v, _ in L]; tail = 0.0 if T != 1 else max(0.0, 1 - sum(math.exp(v) for v, _ in L)); keep = list(range(len(L))); known = True
                if kpar: keep = keep[:kpar]; tail = 0.0
                if ppar:
                    a = 0.0; m = 0
                    while m < len(L) and a < ppar: a += w[m]; m += 1
                    known = a >= ppar; keep = keep[:m]; tail = 0.0
                if mp: keep = [i for i in keep if w[i] >= mp * w[0] * 1.0000001]; tail = 0.0; known = known and w[-1] < mp * w[0]
                if known:
                    s = sum(w[i] for i in keep) + tail; q = {L[i][1]: w[i] / s for i in keep}; top = L[0][1]; n += 1
                    for nm, hit, pr in (("rank 1", x == top, q[top]), ("rank 2 and 3", x in [L[i][1] for i in keep[1:3]], sum(q[L[i][1]] for i in keep[1:3])), ("outside", x not in q, tail / s), ("seen before", x in seen, sum(v for t, v in q.items() if t in seen))): S[nm][0] += hit - pr; S[nm][1] += pr * (1 - pr)
                seen.add(x)
    return {a: dict(shift=round(v[0] / n, 4), z=round(v[0] / math.sqrt(v[1] + 1), 1)) for a, v in S.items()} if n else {}, n
def draws(res, refs, k):   # first tokens drawn without a seed, by prompt
    A = collections.defaultdict(collections.Counter); B = collections.defaultdict(collections.Counter)
    for D, X in [(A, res)] + [(B, r) for r in refs]:
        for i, r in X.get(k, {}).items(): D[int(i.split(".")[0]) % 3].update(str(x) for x in r.get("draws", []))
    for j in B: B[j] = collections.Counter({t: v / len(refs) for t, v in B[j].items()})   # stock servers draw nearly the same tokens for the same requests: all their files count as one
    x2 = df = 0; T = []
    for j in A:
        na, nb = sum(A[j].values()), sum(B[j].values())
        if not na or not nb: continue
        big = {t for t in B[j] | A[j] if (A[j][t] + B[j][t]) * min(na, nb) / (na + nb) >= 5}; cells = [(A[j][t], B[j][t]) for t in big]; cells.append((na - sum(c[0] for c in cells), nb - sum(c[1] for c in cells))); e = 0
        for a, b in cells:
            if a + b == 0: continue
            p = (a + b) / (na + nb); x2 += (a - na * p) ** 2 / (na * p) + (b - nb * p) ** 2 / (nb * p); e += math.sqrt(2 / math.pi * p * (1 - p) * (1 / na + 1 / nb)) / 2
        df += len(cells) - 1; T.append(sum(abs(a / na - b / nb) for a, b in cells) / 2 - e)
    z = ((x2 / df) ** (1 / 3) - 1 + 2 / (9 * df)) / math.sqrt(2 / (9 * df)) if df else 0; return dict(z=round(z, 2), T=round(sum(T) / len(T), 4) if T else 0)
W = dict(w_t1=(0, 0, 1, 0), w_topk5=(5, 0, 1, 0), w_topp8=(0, .8, 1, 0), w_t07=(0, 0, .7, .05))
def judge(f, reffiles):
    R = load(f); refs = [load(x) for x in reffiles]; out = {}; t = [r for v in R.values() for r in v.values()]; bad5 = sum(r.get("code", 200) >= 500 for r in t); gone = sum(r.get("code") == 0 for r in t)
    for k in R:
        o = {}
        if k.startswith("d_"):
            x = draws(R, refs, k); o.update(x if x["z"] > 3.7 else {})
        elif k in W:
            x, n = rows(R, k, *W[k]); y = [rows(r, k, *W[k])[0] for r in refs]; x = {a: v for a, v in x.items() if abs(v["z"]) > 4 and abs(v["shift"] - sum(b[a]["shift"] for b in y) / len(y)) > .008 and abs(v["z"]) > 2 + max(abs(b[a]["z"]) for b in y)}; o.update(dict(law=x) if x else {})
        else:
            s = seeded(R, refs, k)
            if s["p"] < 1e-4 and s["h"] - s["h0"] > .004: o.update(hazard=round(s["h"], 4), hazard0=round(s["h0"], 4), p=s["p"], n=s["n"], d=s["d"])
            if s["fields"]: o["fields"] = s["fields"]
        c = collections.Counter(b for r in R[k].values() for b in r.get("bad", [])); m = len(R[k]); c0 = collections.Counter(b for x in refs for r in x.get(k, {}).values() for b in r.get("bad", [])); m0 = sum(len(x.get(k, {})) for x in refs) or 1
        b = {a: [round(v / m, 4), round(c0[a] / m0, 4)] for a, v in c.items() if v / m - c0[a] / m0 >= .01 and ptail(v, m * (c0[a] + .1) / m0) < 1e-3}
        if b: o["broken"] = b
        if k in ("again", "againz"):
            same = lambda X: [json.dumps([c["ids"] for c in X[k][f"{i}.0"].get("choices", [])]) != json.dumps([c["ids"] for c in X[k][f"{i}.1"].get("choices", [])]) for i in range(m // 2)]
            a = same(R); a0 = [x for r in refs for x in same(r)]; v = sum(a)
            if ptail(v, len(a) * (sum(a0) + .5) / len(a0)) < 1e-4: o["repeat"] = [v, len(a), round(sum(a0) / len(a0), 4)]
        if o: out[k] = o
    return dict(server_errors=bad5, no_answer=gone, requests=len(t), kinds=out)
if __name__ == "__main__":
    import sys; print(json.dumps(judge(sys.argv[1], sys.argv[2:]), indent=1))
