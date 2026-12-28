"""Tests of the judgement and of --old. Needs numpy, cert/applied.py and cert/places.py; answercheck.py itself does not.
    agree ENGINE FILE PARAMETERS ...   saved answers: the same evidence, goodness of fit and evidence against every other value as cert/places.py and cert/applied.py (PARAMETERS: temperature,top_p,top_k,min_p)
    sealed PROCESSES FOLDER ...        the rows of cert/sealed.py: the same evidence and goodness of fit as cert/places.py, as it is
    right PROCESSES PART PARTS         2,000 right servers by the rule of vLLM and 500 by that of SGLang, six kinds of clients, real rows: at most 2 in 1,000 are accused
    honest | planted | cold PROCESSES PART PARTS   simulated servers, many equal scores, the returned token listed first
    old                                made-up pairs of results
    real result.json ...               saved results of real servers: the report and both lists, each against each
    starts PROCESSES PART PARTS        simulated servers that lose the token in a share of the answers: how many settings are named
    zeros PROCESSES PART PARTS         random rows with many equal scores: chance 0 only for tokens that judge() forbids
    accused PROCESSES                  exact chance that a right server is accused, old rule and new rule
    time FILE PROCESSES                seconds for one file
    counts [result.json ...]           the numbers in the table and in the sections of a report agree; made-up results, and saved ones
    whole 0 | 1 | 2 | 3 | 4            the program against a made-up vLLM server, with and without --old
    sglang                             the same with a made-up SGLang server"""
import gzip, json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../cert"]; import answercheck as a


class Here:                                                                 # instead of other processes
    def map(self, f, *x, chunksize=1): return map(f, *x)


def read(f): return [[(t, {int(k): v for k, v in it}) for t, it in w] for w in json.load(gzip.open(f))]


def applied():
    """cert/applied.py with the repair of equal scores at the end of the shown list; the file itself is as it was for the runs before."""
    import types
    s = open(H + "/../cert/applied.py").read(); old = "up &= ~f | (W <= p * Zh * (1 + MARGIN)); lo &= hi"; assert s.count(old) == 1
    s = s.replace(old, "cut = p * Zh * (1 + MARGIN); worse = up & (~f | (W <= cut)); up &= ~f | (strict[:, -1] <= cut); lo &= hi").replace("h = np.where(out, up, hi[r, j])", "h = np.where(out, np.where(own >= lp[:, -1] - 1e-6, up, worse), hi[r, j])")
    m = types.ModuleType("applied"); exec(compile(s, "applied.py", "exec"), m.__dict__); return m


def places(A, eng):
    """cert/places.py on top of A. It is written for vLLM; for SGLang top-p is a share of the whole row and the temperature is not tried."""
    import types
    s = open(H + "/../cert/places.py").read()
    if eng == "sglang":
        for old, new in (("whole = (minp <= 0) & (k <= 0)", "whole = np.ones(n, bool)"), ('for f in ("T", "topp", "minp", "topk"):', 'for f in ("topp", "minp", "topk"):'), ('"vllm")', '"sglang")')): assert old in s; s = s.replace(old, new)
    keep = sys.modules.get("applied"); sys.modules["applied"] = A; m = types.ModuleType("places"); exec(compile(s, "places.py", "exec"), m.__dict__); sys.modules["applied"] = keep or A; return m


def reference(X, p, eng, A=None):
    """(evidence against the sent values, p of the fit) by cert/places.py; and the arrays it read."""
    import numpy as np
    A = A or applied(); S = places(A, eng); R = A.rows([x for w in X for x in w], eng); c = lambda v: np.full(sum(map(len, X)), float(v)); q = dict(T=c(p["temperature"] if eng == "vllm" else 1), topp=c(p["top_p"]), topk=c(p["top_k"]), minp=c(p["min_p"]))
    L, _, _, st = S.table(R, q, S.whose(X)); return float(S.both(S.values(R, q)[0], L)[-1]), S.counts(st, len(R[1]))[1], R, A


def both(X, p, eng):
    """This tool and cert/ on the same tokens; the differences. X: answers."""
    import numpy as np
    a.VOCABULARY = 151936; T = a.tries(p, eng); parts = [a.examine(w, p, eng, T)[2] for w in X]; E = a.rule_out(parts, T); chance = a.fit(a.reduce(a.plus, parts))[0]; ref, fit, R, A = reference(X, p, eng); c = lambda v: np.full(len(R[1]), float(v)); near = lambda x, y: abs(x - y) <= .05 + 1e-3 * abs(y); bad = []
    if min(ref, E[0][1]) < 299 and not near(E[0][1], ref) and not p["top_k"] > 20: bad.append(("evidence", E[0][1], ref))      # top_k above 20: cert/places.py also tries top_k 20, twelve times
    if abs(chance - fit) > 1e-9 + 1e-3 * fit: bad.append(("fit", chance, fit))
    U = []; O = []
    for _, _, v in T:                                                       # every value against all others
        up, b, plain = A.law(R, c(v["temperature"]), c(v["top_p"]), c(v["top_k"]), c(v["min_p"]), eng); O.append(up)
        with np.errstate(divide="ignore"): U += [np.maximum(np.log((1 - k) * b + k * plain), -1e9) for k in a.LEAK]
    U = np.array(U)
    for i in range(1, len(T)):
        use = np.isfinite(O[i]) & (O[i] > 0); never = int((O[i] == 0).sum()); z = np.delete(U[:, use].sum(1), [2 * i, 2 * i + 1]); e = (np.logaddexp.reduce(z) - np.log(len(z)) - np.log(2) - np.log(O[i][use]).sum()) / np.log(10)
        if never != E[i][0] or not never and not near(E[i][1], e): bad.append((T[i][:2], E[i], never, float(e)))
    return bad, dict(evidence=round(E[0][1], 2), reference=round(ref, 2), fit=f"{chance:.2g}", skipped=sum(x["skipped"] for x in parts))


def agree(x):
    (eng, f, P), part = x; t, tp, k, mp = map(float, P.split(",")); X = read(f)[part::4]; p = dict(a.OFF, temperature=t, top_p=tp, top_k=int(k), min_p=mp); out = []
    for n in (len(X),):
        bad, mine = both(X[:n], p, eng); m = a.measure(X[:n], p, eng, Here())
        out.append(f"{'DIFFERENT ' + str(bad[:3]) if bad else 'same'} | {'/'.join(f.split('/')[-2:])} | {n * len(X[0])} tokens | {mine} | {a.in_words(m, p, eng)[0]} | " + "; ".join(a.in_words(m, p, eng)[1]))
    return bool(bad), out


def sealed(x):
    f, c = x; import places as S, applied as A; os.environ.setdefault("OUT", "/tmp"); import sealed as L
    X = [[(t, dict(l)) for t, l in w] for w in json.load(open(f))[c]]; T, tp, k, mp = L.CL[c]; p = dict(a.OFF, temperature=T, top_p=tp, top_k=k, min_p=mp); V = a.tries(p, "vllm"); t = time.process_time(); parts = [a.examine(w, p, "vllm", V) for w in X]; t = time.process_time() - t; m = a.measure(None, p, "vllm", None, [y[2] for y in parts]); e = a.evidence(a.reduce(a.plus, [y[2] for y in parts]))
    frozen, fit, _, _ = reference(X, p, "vllm", A); repaired = reference(X, p, "vllm")[0]; n = sum(map(len, X))      # repaired: equal scores at the end of the shown list, see applied()
    return f"{f.split('/')[-2][-7:]}/{f[-6]} client {c + 1}", n, e, frozen, repaired, m["fit"], fit, a.in_words(m, p, "vllm", sum(y[0]["forbidden"] for y in parts))[0], t / n


def sealed_sets(processes, folders):
    import glob
    from multiprocessing import Pool
    with Pool(processes) as pool: Z = pool.map(sealed, [(f, c) for d in folders for f in sorted(glob.glob(d + "/rows-*.json")) for c in range(6)], 1)
    cap = lambda x: max(-300, min(299, x)); off = lambda z, i: abs(cap(z[2]) - cap(z[i])); bad = [z for z in Z if off(z, 4) > .05 or abs(z[5] - z[6]) > 1e-9 + 1e-6 * z[6]]
    for z in Z: print(f"{z[0]} | {z[1]} tokens | evidence {z[2]:.3f}, cert/places.py {z[3]:.3f}, with the repair {z[4]:.3f} | fit {z[5]:.2g}, {z[6]:.2g} | {z[7]}")
    print(len(Z), "clients; largest difference to cert/places.py as it is", max(off(z, 3) for z in Z), "in", sum(off(z, 3) > .05 for z in Z), "clients above 0.05; with the repair of equal scores", max(off(z, 4) for z in Z), "; fit", max(abs(z[5] - z[6]) for z in Z), f"; {1e3 * sum(z[8] for z in Z) / len(Z):.2f} ms a token"); return len(bad)


ROWS = os.environ.get("ROWS", "DATA/raw/endpoints/values-not-sent/1-default.json"); CLIENTS = [(.7, .8, 20, 0), (1, .95, 0, 0), (.7, .95, 0, .05), (1, 1, 0, 0), (.7, 1, 10, 0), (1.2, 1, 0, .1)]      # those of cert/sealed.py


def draw(lp, c, eng, g):
    """The place of the returned token in each row, by the plain rule of the engine in 64 bits; 20: one that is not shown. As in cert/places_sim.py, which has the rule of vLLM only."""
    import numpy as np
    T, tp, k, mp = c; T = T if eng == "vllm" else 1; w = np.exp((lp - lp[:, :1]) / T); rest = np.maximum(0, 1 - np.exp(lp).sum(1)) * np.exp(-lp[:, 0] / T) * np.exp(lp[:, -1] * (1 / T - 1)); on = w >= mp; tail = w[:, -1] >= mp
    if k: on &= np.arange(20) < k; tail &= False
    v = w * on if eng == "vllm" else w; Z = v.sum(1) + rest * (tail if eng == "vllm" else 1)
    if tp < 1: on &= np.cumsum(v, 1) - v < (tp * Z)[:, None]; tail &= v.sum(1) < tp * Z
    z = np.cumsum(np.concatenate([w * on, (rest * tail)[:, None]], 1), 1); return (g.random((len(z), 1)) * z[:, -1:] > z).sum(1)


def right(x):
    import numpy as np
    seed, eng, c, n = x; g = np.random.default_rng(seed); T, tp, k, mp = CLIENTS[c]; p = dict(a.OFF, temperature=T, top_p=tp, top_k=k, min_p=mp); i = g.choice(len(X_), n, False); j = draw(LP[i], CLIENTS[c], eng, g); X = []
    for r, u in zip(i, j): o = X_[r]; X.append((o[u][0], dict(o)) if u < 20 else (-1, {**dict(o), -1: o[-1][1] - 1e-5}))
    V = a.tries(p, eng); parts = [a.examine(X[u:u + 200], p, eng, V) for u in range(0, n, 200)]; m = a.measure(None, p, eng, None, [y[2] for y in parts]); return eng, c, not m["fits"] and not m["only_fit"], m["fit"] < 1e-3, m["fit"] < .1, sum(y[0]["forbidden"] for y in parts), a.unmeasured(m)


def right_servers(processes, part, parts, tokens=1200):
    global X_, LP
    import numpy as np
    from multiprocessing import get_context
    X_ = [sorted(((t, l) for t, l in dict(l).items()), key=lambda y: (-y[1], y[0]))[:20] for _, l in list(json.load(open(ROWS)).values())[0]]; LP = np.array([[l for _, l in o] for o in X_]); J = [(7000 + i, eng, i % 6, tokens) for eng, n in (("vllm", 2000), ("sglang", 500)) for i in range(n)][part::parts]
    with get_context("fork").Pool(processes) as pool: Z = pool.map(right, J, 4)
    bad = 0
    for eng in ("vllm", "sglang"):
        for c in range(6): z = [y for y in Z if y[:2] == (eng, c)]; print(eng, CLIENTS[c], len(z), "servers | ruled out by the alternatives", sum(y[2] for y in z), "| by the fit", sum(y[3] for y in z), "| p of the fit below 0.1", sum(y[4] for y in z), "| forbidden", sum(y[5] for y in z), "| not measured", sum(y[6] for y in z)); bad += sum(y[5] > 0 or y[6] for y in z)
        n = sum(y[0] == eng for y in Z); w = sum(y[0] == eng and (y[2] or y[3]) for y in Z); print(eng, "accused", w, "of", n, "| at most", .002 * n, "on average"); bad += too_many(w, n)
    return bad


def too_many(accused, n):
    """More right servers accused than 2 in 1,000 allow, but for a chance of 1 in 1,000."""
    m = .002 * n; return 1 - sum(a.math.exp(k * a.math.log(m) - m - a.math.lgamma(k + 1)) for k in range(accused)) < 1e-3 if accused else False


def simulated(x):
    import numpy as np, applied_selftest as S, applied as A
    seed, eng, kind, f, e, n, coarse = x; S.SET.update({"only top-k": dict(T=.7, topp=1., topk=15, minp=0.), "top-k 20, no top-p": dict(T=.7, topp=1., topk=20, minp=0.), "only min-p": dict(T=.7, topp=1., topk=0, minp=.05), "cold": dict(T=.2, topp=.8, topk=0, minp=0.)}); q = S.SET[kind]; keep = A.rows; A.rows = lambda X, eng: X; g = np.random.default_rng(seed); X = S.server(g, n, eng, q, f if f != "skip" else None, e, coarse)
    if f == "skip": X = [y if g.uniform() < e else x for x, y in zip(X, S.server(g, n, eng, dict(q, topp=1.), None, 0, coarse))]      # top-p is skipped in this share of the steps
    A.rows = keep
    p = dict(a.OFF, temperature=q["T"], top_p=q["topp"], top_k=q["topk"], min_p=q["minp"]); m = a.measure([X], p, eng, Here()); differ = both([X], p, eng)[0] if seed % 10 == 0 else []
    forbidden = [dict(why=w["why"], p=p, where="alone") for w in a.examine(X, p, eng, a.tries(p, eng))[1]] if f else []
    now = result(); now["counts"]["ordinary"] = [dict(p=p, where="alone", tokens=len(X), forbidden=len(forbidden), applied=m, n=1, batch=None)]; now["findings"]["ordinary"] = forbidden; c = a.symptoms(now)
    if f == "skip": assert ("top_p", "forbidden", "alone", a.values(p)) in c and "top_p lets forbidden tokens through" in a.explain(c, eng)[0]
    if f: assert {k[1] for k in c} == ({"forbidden"} if forbidden else set() if m["fits"] else {"ruled out"}), c
    place = m["place"] or ""; named = {(k[0], k[1]) for k in c if k[1] == "forbidden"} | {(n, "lost" if (v["allowed"][1] < v["sent"]) != (n == "min_p") else "forbidden") for n, v in m["values"].items() if v["allowed"] and not m["fits"]} | {(n, "lost") for n, x in (("last token", "min_p"), ("top_p", "top_p"), ("top_k", "top_k")) if place.startswith("the last allowed token comes about 0.") and f"where {x} made" in place}
    if kind == "top-k 20, no top-p": assert not a.unmeasured(m) and any("cannot be told apart" in l for l in a.in_words(m, p, eng)[1]) or not m["fits"]
    return m["fits"], bool(differ), a.in_words(m, p, eng)[0], named, a.explain(c, eng)


def simulate(what, processes, part, parts):
    from multiprocessing import Pool
    import applied_selftest as S
    if what == "honest": J = [("vllm", k, None, 0, 1500, 200, c) for k in S.SET for c in (None, 2)] + [("sglang", k, None, 0, 1500, 200, c) for k in ("card", "min-p, top-k 40") for c in (None, 2)] + [("vllm", "top-k 20, no top-p", None, 0, 1500, 20, None)]
    elif what == "cold": J = [(e, "cold", None, 0, 1500, 500, c) for e in ("vllm", "sglang") for c in (None, 2)] + [(e, "cold", "skip", .015, 30000, 12, 8) for e in ("vllm", "sglang")] + [(e, "cold", "topp", x, 30000, 6, 8) for e in ("vllm", "sglang") for x in (.05, -.05)]
    else: J = [("vllm", "card", "topp", .01, 15000, 6, 8), ("vllm", "card", "topp", -.01, 15000, 6, 8), ("vllm", "card", "topp", .035, 15000, 6, 8), ("vllm", "card", "topp", -.15, 15000, 6, 8), ("vllm", "only top-k", "topk", -1, 15000, 6, None), ("vllm", "only top-k", "topk", 1, 15000, 6, None), ("vllm", "card", "T", .05, 15000, 6, 8), ("vllm", "card", "T", -.05, 15000, 6, 8), ("vllm", "only min-p", "minp", .1, 15000, 6, None), ("vllm", "only min-p", "minp", -.1, 15000, 6, None), ("vllm", "min-p", "minp", -.1, 15000, 6, 8), ("vllm", "min-p", "lost", .5, 5000, 6, 8), ("vllm", "min-p, top-k 40", "lost", 1, 5000, 6, 8), ("sglang", "card", "topp", .01, 15000, 6, 8), ("sglang", "card", "topp", -.01, 15000, 6, 8)]
    wrong = right_ = accused_ = 0; W = [(i, (1000 + s, eng, kind, f, e, n, c)) for i, (eng, kind, f, e, n, k, c) in enumerate(J) for s in range(k)][part::parts]
    with Pool(processes) as pool: out = list(zip([i for i, _ in W], pool.map(simulated, [x for _, x in W], 1)))
    for i, (eng, kind, f, e, n, _, c) in enumerate(J):
        m = [x for j, x in out if j == i]; differ = sum(x[1] for x in m); ruled = sum(not x[0] for x in m); right_, accused_ = (right_ + len(m), accused_ + ruled) if f is None else (right_, accused_)
        if not m: continue
        key = {"topp": "top_p", "minp": "min_p", "topk": "top_k", "T": "temperature", "lost": "last token", "skip": "top_p"}.get(f); side = "lost" if f == "lost" or (e < 0) != (f == "minp") else "forbidden"; named = sum((key, side) in x[3] for x in m)
        wrong += differ + (0 if f is None else len(m) - named); print(f"{what} {eng} {kind} {f or ''} {e or ''}: servers {len(m)}, ruled out {ruled}, named {named if f else '-'}, different from cert/ {differ}" + (f" | {m[0][2]} | {m[0][4]}" if f else ""), flush=True)
    print("right servers accused:", accused_, "of", right_, "| at most", .002 * right_, "on average"); return wrong + too_many(accused_, right_)


def zero(x):
    """Random rows with many equal scores. For every tried value: a token has chance 0 only if judge() forbids it; and under the sent values a token that a right server may return, whatever the order of equal scores, is neither."""
    import random
    from collections import Counter
    seed, rows = x; r = random.Random(seed); C = Counter(); shown = []; exp = a.math.exp
    for _ in range(rows):
        eng = r.choice(("vllm", "sglang")); V = r.choice((25, 60, 300)); g = r.choice((1 / 32, 1 / 8, 1 / 2)); T = r.choice((1, 1, .7, .2)); spread = r.choice((.1, 1, 3)); s = [round(r.gauss(0, spread) / g) * g for _ in range(V)]
        if r.random() < .3:                                                 # one or two likely tokens
            for t in r.sample(range(V), r.choice((1, 2))): s[t] += r.choice((4, 8))
        if eng == "sglang": s = [y / T for y in s]
        m = max(s); z = m + a.math.log(sum(exp(y - m) for y in s)); lp = [y - z for y in s]; t = T if eng == "vllm" else 1; o = sorted(range(V), key=lambda u: (-lp[u], r.random())); w = [exp((lp[u] - lp[o[0]]) / t) for u in o]; upto = [0.]
        for y in w: upto.append(upto[-1] + y)
        k = r.choice((0, 0, 1, 2, 5, 18, 19, 20, 21, 40)); mp = r.choice((0, 0, .05, w[r.choice((1, 2, 17, 18, 19, 20))] * r.choice((1, 1.001, .999)))); mp = min(mp, 1.0); tp = 1.0; n = min(k or V, sum(y >= mp for y in w)); total = upto[n] if eng == "vllm" else upto[V]
        if r.random() < .75: i = r.choice((1, 2, 3, 17, 18, 19, 20, 21)); tp = min(r.choice((.5, .8, .95, (upto[min(i, V)] - r.random() * w[min(i, V) - 1]) / total, upto[min(i, V)] / total * r.choice((1, 1.0005, .9995)))), 1.0)
        p = dict(a.OFF, temperature=T, top_p=tp, top_k=k, min_p=mp); i = r.choice((0, 1, 2, 17, 18, 19, 20, 21, 22, r.randrange(V))); token = o[i]; row = {u: lp[u] for u in o[:20]}; row[token] = lp[token]; row = dict(r.sample(list(row.items()), len(row)))
        plain = a.tries(p, eng); c = a.chances(row, token, plain, eng); C["rows with 21 entries" if len(row) == 21 else "rows with 20 entries"] += 1; end = "tied with the last shown" if len(row) == 21 and abs(lp[token] - lp[o[19]]) < 1e-6 else "outside the 20, lower" if len(row) == 21 else "at the end" if i > 16 else "at the start"
        first = min(j for j in range(V) if abs(lp[o[j]] - lp[token]) < 1e-9); may = first < n and (tp == 1 or upto[first] < tp * total); C["right server may return it"] += may
        if may and (c[0][0] == 0 or a.judge(a.Row(row, t), token, p, eng)[0] == "forbidden"): C["WRONG: a right server is accused", eng, end] += 1
        for (name, e, q), (high, _, _) in zip(plain, c):
            v = a.judge(a.Row(row, q["temperature"]), token, q, eng) if q["min_p"] <= 1 else ("forbidden", "min_p above 1"); C["pairs"] += 1; C["chance 0"] += high == 0
            if high == 0 and v[0] != "forbidden":
                C["WRONG: chance 0, judge says " + v[0], eng, end] += 1
                if len(shown) < 2: shown.append(f"{eng} {name} {e} {q} token {token} row {row}")
            if high != 0 and v[0] == "forbidden": C["other direction: judge forbids by " + v[1].split()[0] + ", chance " + ("in doubt" if high is None else "above 0") + (", tried temperature above 1" if q["temperature"] > 1 else ", sent values" if name == "sent" else ", tried values"), end] += 1
    return C, shown


def zeros(processes, part, parts):
    from multiprocessing import Pool
    from collections import Counter
    row = {t: a.math.log(.9485 / 19) - t * 1e-3 for t in range(19)}; x = a.math.log(.02); row.update({30: x, 40: x}); bad = 0      # 19 tokens hold 0.9485, then two equal ones: either may be the last one that top_p keeps
    for eng in ("vllm", "sglang"):
        p = dict(a.OFF, top_p=.95)
        for token in (30, 40): _, _, S, none = a.examine([(token, row)], p, eng, a.tries(p, eng)); c = a.chances(row, token, a.tries(p, eng), eng)[0][0]; ok = c is None and S["never"] == 0 and not none; bad += not ok; print("ok " if ok else "BAD", eng, "two equal scores at places 20 and 21, returned", token, "chance", c)
    with Pool(processes) as pool: out = pool.map(zero, [(seed, 1200) for seed in range(100000 + part, 100000 + 160, parts)], 1)
    C = sum((c for c, _ in out), Counter())
    for k, n in sorted(C.items(), key=str): print(f"{n:>9,} ", k if isinstance(k, str) else " | ".join(k)); bad += n * ("WRONG" in str(k))
    print("\n".join([y for _, x in out for y in x][:3])); return bad


LOST = "the last allowed token comes about 0.02 times as often as it should where min_p made the cut"


def result(bad=(), cut=(), penalties=0, refused=(), version="1", reached=(), **more):
    """A made-up result.json. bad: (kind of traffic, surroundings, what is said about it: forbidden={filter: tokens}, values={parameter: (allowed, beside)}, lost=True, evidence);
    cut: (surroundings, setting, "lost" or the filter that is broken, number of settings). reached: (surroundings, False or None) if the wave did not reach its batch size, or this is not known."""
    size = lambda where: None if where == "alone" else dict(reached=dict(reached)[where]) if dict(reached).get(where, 1) is None else dict(reached=dict(reached).get(where, True), steps=200, above=190, tokens=30000)
    P = [dict(a.OFF, temperature=.7, top_p=.8, top_k=20), dict(a.OFF, temperature=1.0, top_p=.95), dict(a.OFF, temperature=.7, min_p=.05, top_p=.95, top_k=40), dict(a.OFF, temperature=.2, top_p=.8)]; O = []; row = {i: -1. - i for i in range(20)}; F = dict(ordinary=[], alone=[], small=[], large=[], penalties=[])
    for i, where in ((0, "alone"), (1, "alone"), (2, "alone"), (3, "alone"), (2, "large"), (3, "large")):
        names = [n for n in ("top_p", "min_p", "top_k", "temperature") if n != "top_k" or i == 0 if P[i][n] != a.OFF[n] or n == "temperature"]; m = dict(fits=True, evidence=-5, impossible=0, skipped=0, open=0, tokens=30000, fit=.5, only_fit=False, unlikely=False, place=None, best=None, values={n: dict(sent=P[i][n], allowed=[P[i][n]] * 2, beside=[P[i][n] - (.01 if n != "top_k" else 1), P[i][n] + .01 if n != "top_k" else None]) for n in names}); wrong = 0
        for j, w, x in bad:
            if (j, w) != (i, where): continue
            if "evidence" in x: m["evidence"] = x["evidence"]; continue
            v = x.get("values", {}); m.update(fits=False, place=LOST if x.get("lost") else None, values={n: dict(sent=P[i][n], allowed=v[n][0] if n in v else None, beside=v[n][1] if n in v else None) for n in names})
            for name, n in x.get("forbidden", {}).items(): wrong += n; F["ordinary"] += [dict(p=P[i], where=where, prompt=1, step=s, token=19, why=name + " = 0.9, but", row=row, n=1) for s in range(n)]
        O.append(dict(p=P[i], where=where, tokens=30000, answers=150, wrong_answers=wrong, allowed=30000 - wrong, forbidden=wrong, open=0, applied=m, n=1, batch=size(where)))
    S = [dict(name=n, side=side, prompt=i, token=1, p=dict(a.OFF, **{k: dict(top_p=.9, min_p=.05, top_k=40 if "+" in n else 2)[k] for k in n.split(" + ")})) for n in a.NAMES for i in range(8) for side in (("inside",) if "+" in n else ("inside", "outside"))]
    for part, name, what, n in cut: F[part] += [dict(s, n=a.COPIES[part], returned=2, times=3, why=what + " = 0.9, but", row=row, **(dict(lost=60, came=1, due=20.) if what == "lost" else {})) for s in [s for s in S if s["name"] == name and s["side"] == ("inside" if what == "lost" else "outside")][:n]]
    F["penalties"] = [dict(prompt=i, step=3, token=1, p=dict(P[0], presence_penalty=.9), row=row, why="after the penalties token 2 scores 0.3 more than the returned one") for i in range(penalties)]
    R = dict(ordinary=O, settings=S, penalties=dict(checked=64, wrong=penalties, unit="answers"), **{w: dict(settings=len(S), wrong=len(F[w]), unclear=0, placed={}, copies=a.COPIES[w], batch=size(w)) for w in a.PLACES})
    now = dict(format=a.FORMAT, engine="vllm", version=version, model="/m/Q", prompts="x", traffic=P, seconds=1, counts=R, findings=F, refused={k: "no" for k in refused}); now.update(more); now["wrong"] = bool(a.symptoms(now)); return now


SERVER = type("S", (), dict(engine="vllm", version="2", model="/m/Q", url="http://x"))()


def pairs():
    N, K = "min_p + top_p", "min_p + top_p + top_k"; lost = lambda *x: [(where, name, "lost", 8) for where, name in x]; tokens = lambda n, i=0, where="alone", f="top_p": [(i, where, dict(forbidden={f: n}))]
    share = [(2, "large", dict(lost=True))]; wide = lambda x, y: [(0, "alone", dict(values=dict(top_p=([x, y], [x - .002, y + .002]))))]; every = [("alone", "top_p", "top_p", 8)]; bad = 0
    C = [("nothing in both", {}, {}, 0, 0), ("lost, only now", {}, dict(bad=share, cut=lost(("large", K))), 2, 0), ("lost, only before", dict(bad=share, cut=lost(("large", K))), {}, 0, 2), ("lost in both, another number", dict(bad=share, cut=[("large", K, "lost", 1)]), dict(bad=share, cut=lost(("large", K))), 0, 0),
         ("small batches only now", dict(cut=lost(("large", N))), dict(cut=lost(("small", N), ("large", N))), 1, 0), ("forbidden tokens, other traffic", dict(bad=tokens(33, 3, "large")), dict(bad=tokens(22)), 1, 1), ("another kind of defect", dict(cut=every), dict(cut=lost(("alone", "top_p"))), 1, 1), ("penalties", {}, dict(penalties=2), 1, 0),
         ("values ruled out in both, another value", dict(bad=wide(.801, .801)), dict(bad=wide(.84, .84)), 0, 0), ("refused is new", {}, dict(refused=["min-p"]), 1, 0), ("refused before", dict(refused=["min-p"]), {}, 0, 1), ("two filters in one traffic, one is new", dict(bad=tokens(20, 2, "large", "min_p")), dict(bad=[(2, "large", dict(forbidden=dict(top_p=22, min_p=20)))]), 1, 0)]
    def check(name, ok, *say): nonlocal bad; bad += not ok; print("ok " if ok else "BAD", name, *say)
    say = lambda x={}, **y: a.report(SERVER, result(version="2", **y), None if x is None else json.loads(json.dumps(result(**x))))
    for name, x, y, *n in C:
        r = result(version="2", **y); text = say(x, **y); alone = say(None, **y); got = [t.split("\n\n**")[0].split("\n\nNot seen")[0].count("\n- ") for t in (text.split("**Seen now, not")[1], text.split("**Seen in the old")[1])]
        check(name, got == n and text.split("\n")[0] == alone.split("\n")[0] and len(set(text.split("\n- "))) == text.count("\n- ") + 1 and text.startswith("# WRONG" if r["wrong"] else "# NOTHING WRONG FOUND") and "Not seen is not a proof" in text and "Seen now" not in alone, got)
    fitted = lambda x: a.in_words(result(bad=[(0, "alone", x)])["counts"]["ordinary"][0]["applied"], result()["traffic"][0], "vllm", sum(x.get("forbidden", {}).values()))[0]
    lines = lambda **y: a.explain(a.symptoms(result(**y)), "vllm"); L = lines(cut=lost(("small", K), ("large", N), ("large", K))); one = lines(cut=lost(("large", N), ("large", K))); hot = lines(bad=tokens(22))[0]; no = lines(cut=every)[0]; t1 = "ordinary traffic with temperature 1, top_p 0.95"
    doubtful = result(cut=every); doubtful["counts"]["ordinary"] = [dict(o, applied=dict(o["applied"], skipped=29000)) for o in doubtful["counts"]["ordinary"]]
    few = [("large", False)]; dark = [("large", None), ("small", None)]
    check("clients: without top_k in large batches, with top_k in all", len(L) == 2 and any("requests with min_p and top_p, without top_k, in a batch of more than 64 rows in which any request has a seed" in x for x in L) and any("requests with min_p and top_p and top_k, in a batch in which any" in x for x in L)); check("clients: with or without top_k, one line", len(one) == 1 and "requests with min_p and top_p, with or without top_k, in a batch of more than 64 rows" in one[0])
    check("counter-evidence: other traffic with top_p that fits", f"Not seen in {t1}; " in hot and "top_k 20" not in hot.split("Not seen")[1]); check("counter-evidence: not for surroundings without ordinary traffic", "Not seen" not in lines(cut=[("small", "top_p", "top_p", 8)])[0]); check("counter-evidence: seen only beside a cut", no.count("ordinary traffic") == 4); check("counter-evidence: not from traffic that measured nothing", "Not seen" not in a.explain(a.symptoms(doubtful), "vllm")[0])
    wide_words = fitted(dict(forbidden=dict(top_p=5), values=dict(top_p=([.81, .82], [.8, .83])))); check("forbidden tokens: ruled out, not a fit", wide_words.startswith("**the values you sent are ruled out**; what explains the tokens best: top_p ") and "or the filter itself is wrong" in wide_words); check("no value fits is said only then", "no value fits" in fitted({}) and LOST in fitted(dict(lost=True))); check("penalties: named", lines(penalties=2)[0].startswith("- presence or frequency penalty is applied wrongly") and "2 answers of 64" in lines(penalties=2)[0])
    x = say(None, reached=few); check("batch size not reached: not tested instead of 0 wrong", x.startswith("# NOTHING WRONG FOUND, some parts not tested:") and x.count("| **not tested**: not the batch size we wanted, see below |") == 3 and x.count("| 0 settings |") == 2 and x.count("too few steps surely had") == 3)
    x = say(None, reached=few, cut=lost(("large", N))); check("not reached, but wrong: still said", x.startswith("# WRONG, some parts not tested:") and "8 settings; not the batch size we wanted |" in x)
    hot = [(3, "large", dict(forbidden=dict(top_p=22)))]; check("counter-evidence: not from traffic that was not tested", "Not seen in" in say(None, bad=hot, cut=[("large", "top_p", "top_p", 8)]) and "Not seen in" not in say(None, bad=hot, reached=few))
    x = say(None, reached=dark); check("no counters", x.startswith("# NOTHING WRONG FOUND:") and x.count("; batch size not known |") == 4 and "does not show its counters" in x)
    x = say(dict(cut=lost(("large", N))), reached=few); check("seen before, now not tested: said", x.count("(the other run did not test this)") == 1); check("seen before, tested now", "did not test" not in say(dict(cut=lost(("large", N)))))

    class Fake:                                                             # what the counters say about a wave
        def __init__(self, *now): self.now = now
        def steps(self): return self.now
    for name, now, wave, want in (("real traffic, many small steps", (1066, 202, 30000), ("large", 150, 30000, 200), True), ("traffic, never above 64 rows", (560, 130, 30000), ("large", 150, 30000, 200), False), ("traffic, 25 real steps of 1,000", (1000, 175, 30000), ("large", 150, 30000, 200), True), ("traffic, few steps of very many", (9000, 180, 30000), ("large", 150, 30000, 200), False),
            ("one token: 64 requests in two steps each", (128, 80, 64 * 160), ("large", 64, 64 * 160, 1), True), ("one token: only 64 rows fit, long prompts", (192, 192, 64 * 160), ("large", 64, 64 * 160, 1), False), ("small: only our answers", (128, 80, 64 * 56), ("small", 64, 64 * 56, 1), True), ("small: somebody else is there", (300, 200, 64 * 56 + 900), ("small", 64, 64 * 56, 1), False), ("the counter does not move", (0, 0, 0), ("small", 64, 64 * 56, 1), None)):
        x = a.batch(Fake(*(10 + v for v in now)), (10, 10, 10), *wave); check("batch: " + name, x["reached"] is want, x)
    check("batch: no counters", a.batch(Fake(), None, "large", 1, 1, 1) == dict(reached=None)); return bad


def load(f):
    now = json.load(open(f)); R = now["counts"]
    for xs in now["findings"].values():
        for x in xs: x["row"] = {int(k): v for k, v in x["row"].items()}; x.setdefault("n", 1 if "step" in x else 64)
        for x in xs:
            if "share" in x: x.update(came=0, due=x["lost"] * x["share"])   # older results: only tokens that never came
    if "beside" in R: R["alone"] = R.pop("beside")
    for w in a.PLACES:
        if w in R: R[w].setdefault("copies", 64); R[w].setdefault("batch", None)
    for o in R["ordinary"]:
        o.setdefault("n", 1); o.setdefault("batch", None); m = o["applied"]
        for k, v in dict(open=0, fit=.5, only_fit=False, unlikely=False, place=LOST if m.pop("lost", None) else None, best=None).items(): m.setdefault(k, v)      # older results
    return now


def real(files):
    bad = 0; R = {"/".join(f.split("/")[-3:-1]): load(f) for f in files}
    for x, X in R.items():
        for y, Y in R.items():
            if X["engine"] != Y["engine"]: continue
            s = type("S", (), dict(engine=Y["engine"], version=Y["version"], model=Y["model"]))(); text = a.report(s, Y, X); now, old = a.only_in(Y, X), a.only_in(X, Y); ok = text.startswith("# WRONG" if a.symptoms(Y) else "# NOTHING") and all(l in text for l in now + old) and (x != y or not now + old); bad += not ok; print("ok " if ok else "BAD", x, "->", y, "| now:", now, "| before:", old)
            if x == y: print(text if os.environ.get("FULL") else text.split("\nEvery token")[0])
    return bad


def counts(files):
    """For each surroundings the wrong settings in the table and the sum over its sections."""
    import re
    bad = 0; b = lambda part, name, i, lost: dict(part=part, name=name, i=i, lost=lost)
    C = [("6 of 8 again", [b("small", "min_p + top_p", i, True) for i in range(6)] + [b("large", "min_p + top_p", i, True) for i in range(8)]), ("all again", [b(x, "top_p", i, False) for x in ("alone", "small") for i in range(3)]), ("1 again", [b("alone", "top_k", 1, False)] + [b("large", "top_k", i, False) for i in range(2)]),
         ("the same setting, another defect", [b("alone", "top_p", 1, False), b("small", "top_p", 1, True)]), ("two filters", [b("large", n, i, False) for n in ("top_p", "min_p") for i in range(4)])]
    made = []
    for name, xs in C:
        now = result(); F = now["findings"]
        for x in xs: F[x["part"]].append(dict(n=64, name=x["name"], side="inside", prompt=x["i"], token=1, returned=2, times=3, why=x["name"].split()[0] + " = 0.9, but", row={i: -1. - i for i in range(20)}, p=now["traffic"][2], **(dict(lost=60, came=x["i"], due=20.) if x["lost"] else {})))
        for part in a.PLACES: now["counts"][part].update(settings=56, wrong=len(F[part]))
        now["wrong"] = True; made.append((name, now))
    for f in files: made.append(("/".join(f.split("/")[-3:]), load(f)))
    for name, now in made:
        s = object.__new__(a.Server); s.url, s.engine, s.version, s.model = "http://x", now["engine"], now["version"], now["model"]; text = a.report(s, now); got = []
        for part, title in a.PLACES.items():
            if part not in now["counts"]: continue
            row = "| Requests beside a cut" + ("" if part == "alone" else ", " + title) + " |"
            line = next(l for l in text.split("\n") if l.startswith(row)); got.append((int(re.search(r"(\d+) settings? \|$", line)[1]), sum(int(re.search(r"\n\n(\d+) of \d+ settings", "\n" + x)[1]) for x in text.split("\n## ")[1:] if f"({title}): " in x.split("\n")[0])))
        ok = all(x == y for x, y in got); bad += not ok; print("ok " if ok else "BAD", name, "| table and sections:", got, "|", "; ".join(re.findall(r"\d+ of \d+ settings[^.]*", text)))
    return bad


class Start:
    """One start of a made-up server that answers requests beside a cut. In `share` of the copies it loses the last allowed token of min-p with top-p."""
    engine = "vllm"; row = a.Server.row

    def __init__(self, seed, start, share):
        import numpy as np
        self.g = np.random.default_rng([seed, start]); self.share = share; g = np.random.default_rng(seed); n, V = 448, 200
        z = g.gumbel(size=(n, V)) * g.uniform(1, 4, (n, 1)) + g.uniform(0, 4, (n, 1)) * (np.arange(V) < 3); z = -np.sort(-z, 1); self.lp = z - np.logaddexp.reduce(z, 1)[:, None]
        self.rows = [{t: float(x) for t, x in enumerate(r[:20])} for r in self.lp]

    def answers(self, s, n, share):
        import numpy as np
        p = s["p"]; x = self.lp[s["prompt"]]; w = np.exp((x - x[0]) / p["temperature"]); keep = w >= p["min_p"]
        if p["top_k"]: keep[p["top_k"]:] = False
        b = w * keep / (w * keep).sum(); m = min(int(keep.sum()), int((np.cumsum(b) - b < p["top_p"]).sum())); lose = share and "+" in s["name"] and m == keep.sum() > 1; out = []
        for k in np.where(self.g.random(n) < share, m - 1, m) if lose else [m] * n: q = b[:k] / b[:k].sum(); out.append([(int(self.g.choice(k, p=q)), self.rows[s["prompt"]])])
        return out

    def result(self):
        """Its result.json; the ordinary traffic is right."""
        S = a.beside_cuts(self, None, self.rows); r = result(version=str(self.share)); r["counts"]["settings"] = S
        for where in a.PLACES: x, r["findings"][where], _ = a.judge_beside(self, S, [self.answers(s, a.COPIES[where], 0 if where == "alone" else self.share) for s in S]); r["counts"][where].update(x)
        r["wrong"] = bool(a.symptoms(r)); return r


SHARES = (0, .1, .3, .6, .9, 1)


def start(seed):
    R = [Start(seed, i, f).result() for i, f in enumerate(SHARES)]; N = "min_p + top_p"
    named = [[sum(x["name"] == N for x in r["findings"][w]) for w in ("small", "large")] for r in R]; others = [sum(not x["name"].startswith(N) for w in a.PLACES for x in r["findings"][w]) + len(r["findings"]["alone"]) for r in R]
    return named, others


def starts(processes, part, parts):
    from multiprocessing import Pool
    from collections import Counter
    with Pool(processes) as pool: out = pool.map(start, range(5000 + part, 5000 + 112, parts), 1)
    bad = 0; print(f"{len(out)} servers, 8 settings in small and in large batches")
    for i, f in enumerate(SHARES):
        x = [n for o in out for n in o[0][i]]; wrong = sum(o[1][i] for o in out) + (sum(x) if f == 0 else 0); bad += wrong; print(f"share {f}: settings named, mean {sum(x) / len(x):.2f} of 8, at least one in {sum(n > 0 for n in x) / len(x):.0%}; wrongly accused {wrong}"); bad += f >= .9 and sum(n > 0 for n in x) < .99 * len(x)
    return bad


def accuse(seed):
    """The exact chance that a right server is accused in one check: (old rule, new rule)."""
    s = Start(seed, 0, 0); old = new = 0.0
    for x in a.beside_cuts(s, None, s.rows):
        if x["side"] == "outside": continue
        q = a.chance_of(s, x, s.row(s.rows[x["prompt"]], x["p"]))
        for n in a.COPIES.values():
            c = -1
            while a.at_most(c + 1, [q] * n) <= a.RARE: c += 1
            old += (1 - q) ** n if q >= .24 else 0; new += a.at_most(c, [q] * n) if c >= 0 else 0
    return old, new


def accused(processes):
    import numpy as np
    from multiprocessing import Pool
    g = np.random.default_rng(1); bad = 0
    for n in (1, 7, 56, 512):                                               # at_most against repeated convolution
        q = g.random(n) * .6; d = np.ones(1)
        for x in q: d = np.convolve(d, [1 - x, x])
        for c in {0, n // 8, n // 4, n}: bad += abs(a.at_most(c, list(q)) - d[:c + 1].sum()) > 1e-12 + 1e-9 * d[:c + 1].sum()
    with Pool(processes) as pool: out = np.array(pool.map(accuse, range(9000, 9400), 4))
    bad += out[:, 1].max() > 120 * a.RARE; print(f"a right server is accused in one check: old rule mean {out[:, 0].mean():.2g}, largest {out[:, 0].max():.2g}, bound {120 * .76 ** 48:.2g}; new rule mean {out[:, 1].mean():.2g}, largest {out[:, 1].max():.2g}, bound {120 * a.RARE:.2g}")
    return bad


def whole(part):
    """The program itself against a made-up vLLM server; `defect` says what is wrong with it. Five parts, about a minute each. Its batch: one request with n answers, or all of the ordinary traffic; at most 256 rows (narrow: 64).
    lost: min-p with top-p loses the last allowed token beside a seed; without top-k only in more than 64 rows. both: without top-k also in fewer. hidden: only when a request comes for the first time, so that no command shows it. rare: a few answers with penalties are wrong.
    cold: at a low temperature, without top-k, top-p is skipped in some answers with a seed in more than 64 rows. wide: top-p is 2% too large. refuse: min_p is refused. noseed: seed is refused. dark: no /metrics. busy: another client sends requests too."""
    import http.server, random, re, subprocess, tempfile, threading, math
    state = dict(defect="", steps=0., above=0., tokens=0, old=set()); lock = threading.Lock(); V = 60

    class Web(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *x): pass
        def send(self, x, code=200): b = json.dumps(x).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            if self.path == "/metrics" and "dark" not in state["defect"]:
                with lock: b = f'# HELP x\nvllm:iteration_tokens_total_bucket{{engine="0",le="32.0"}} 0.0\nvllm:iteration_tokens_total_bucket{{engine="0",le="64.0"}} {state["steps"] - state["above"]}\nvllm:iteration_tokens_total_count{{engine="0"}} {state["steps"]}\nvllm:iteration_tokens_total_sum{{engine="0"}} 1e6\nvllm:generation_tokens_total{{engine="0"}} {state["tokens"]}\nvllm:generation_tokens_created{{engine="0"}} 1.7e9\n'.encode()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); return self.wfile.write(b)
            if self.path not in ("/v1/models", "/version", "/health"): return self.send(dict(error="not found"), 404)
            self.send({"/v1/models": dict(data=[dict(id="made-up", owned_by="vllm")]), "/version": dict(version="made-up " + (state["defect"] or "right"))}.get(self.path, {}))
        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); D = state["defect"]
            if D == "refuse" and q["min_p"]: return self.send(dict(error="min_p is not supported"), 400)
            if D == "noseed" and "seed" in q: return self.send(dict(error="seed is not supported"), 400)
            cap = 64 if D == "narrow" else 256; many = min(150, cap) if q["max_tokens"] == 200 else 1; k = -(-q["n"] // cap); seeded = "seed" in q; large = seeded and cap > 64 and (q["n"] > 64 or many > 64); plus = q["min_p"] and q["top_p"] < 1
            with lock: state["steps"] += k + (q["max_tokens"] - 1) / many; state["above"] += k + (q["max_tokens"] - 1) / many * (many > 64); state["tokens"] += q["n"] * q["max_tokens"] + 3 * (D == "busy"); first = json.dumps(q) not in state["old"]; state["old"].add(json.dumps(q))
            self.cold = large; self.loses = plus and dict(lost=large or seeded and q["top_k"] > 0, both=seeded, hidden=seeded and first).get(D, False)
            out = [self.one(q, D) for _ in range(q["n"])]
            self.send(dict(choices=[dict(logprobs=x) for x in out]))
        def one(self, q, D):
            seen = {}; prev = 0; x = dict(tokens=[], token_logprobs=[], top_logprobs=[]); r = random.Random()
            for step in range(q["max_tokens"]):
                g = random.Random(f"{q['prompt']}|{step}|{prev}"); s = [g.gauss(0, 1.6) for _ in range(V)]; z = math.log(sum(map(math.exp, s))); lp = [y - z for y in s]; o = sorted(range(V), key=lambda t: -lp[t])
                if q["temperature"] == 0: t = max((u for u in range(V) if not (D == "rare" and step == 7 and len(q["prompt"]) % 16 == 1 and u == o[0])), key=lambda t: lp[t] - (q["presence_penalty"] + q["frequency_penalty"] * seen[t] if t in seen else 0))
                else:
                    w = [math.exp((lp[t] - lp[o[0]]) / q["temperature"]) for t in o]; k = q["top_k"] if q["top_k"] > 0 else V; n = min(k, sum(y >= q["min_p"] for y in w)); Z = sum(w[:n]); top_p = q["top_p"] * (1.02 if "wide" in D else 1) if q["top_p"] < 1 and not ("cold" in D and self.cold and q["temperature"] < .5 and q["top_k"] <= 0 and r.random() < .05) else 1; m = 0; acc = 0.
                    while m < n and (top_p >= 1 or acc < top_p * Z): acc += w[m]; m += 1
                    if self.loses and m == n > 1: m -= 1
                    t = r.choices(o[:m], w[:m])[0]
                x["tokens"].append(f"token_id:{t}"); x["token_logprobs"].append(lp[t]); x["top_logprobs"].append({f"token_id:{u}": lp[u] for u in dict.fromkeys([t] + o[:20])}); prev = t; seen[t] = seen.get(t, 0) + 1
            return x
    class Srv(http.server.ThreadingHTTPServer): request_queue_size = 512; daemon_threads = True
    srv = Srv(("127.0.0.1", 0), Web); threading.Thread(target=srv.serve_forever, daemon=True).start(); d = tempfile.mkdtemp(); bad = 0
    few = d + "/few.txt"; open(few, "w").write("\n".join(open(H + "/prompts.txt").read().split("\n")[:int(os.environ.get("PROMPTS", 200))]))
    fine = "# NOTHING WRONG FOUND"
    for name, defect, old, code, word in ([("right", "", None, 0, fine), ("lost", "lost", "right", 1, "# WRONG"), ("lost again", "lost", "lost", 1, "# WRONG")], [("wide", "wide", None, 1, "# WRONG"), ("refuse", "refuse", "wide", 0, fine), ("narrow", "narrow", "wide", 0, fine + ", some parts not tested")], [("both", "both", None, 1, "# WRONG"), ("lost", "lost", "both", 1, "# WRONG"), ("dark", "dark", "both", 0, fine)],
            [("hidden", "hidden", None, 1, "# WRONG"), ("rare", "rare", None, 1, "# WRONG"), ("noseed", "noseed", "hidden", 0, fine)], [("cold", "cold", None, 1, "# WRONG"), ("cold and wide", "cold, wide", "cold", 1, "# WRONG"), ("busy", "busy", "cold", 0, fine + ", some parts not tested")])[part]:
        state["defect"] = defect; t = time.time(); c = subprocess.run([sys.executable, H + "/answercheck.py", "--url", f"http://127.0.0.1:{srv.server_port}", "--out", f"{d}/{name}", "--prompts", few, "--parallel", "64"] + (["--old", f"{d}/{old}/result.json"] if old else []), capture_output=True, text=True); text = open(f"{d}/{name}/report.md").read() if os.path.exists(f"{d}/{name}/report.md") else ""
        clients = [x for x in text.split("\n") if "Affected" in x]; parts = {x.split("\n")[0]: x for x in text.split("\n## ")[1:]}; ok = c.returncode == code and text.startswith(word + ":"); print(name, "exit", c.returncode, f"{time.time() - t:.0f} s")
        if defect == "lost": ok &= any("without top_k, in a batch of more than 64 rows" in x for x in clients) and any("min_p and top_p and top_k, in a batch in" in x for x in clients)
        if defect == "cold": ok &= len(clients) == 1 and clients[0].startswith("- top_p lets forbidden tokens through. Affected: requests with top_p, in a batch of more than 64 rows in which any request has a seed") and "answer " in text.split("Ordinary traffic returned forbidden")[1].split("\n")[2]
        get = lambda x: text.split(x)[1].split("\n\n**")[0].split("\n\nNot seen")[0].count("\n- "); lists = (get("**Seen now, not"), get("**Seen in the old")) if old else None; print("   lists:", lists)
        ok &= {"right": lists is None, "lost": lists is not None and (lists[0] > 0) == (old == "right") and (lists[1] > 0) == (old == "both"), "lost again": lists == (0, 0), "refuse": lists and lists[0] > 0 and lists[1] > 0, "narrow": text.count("| **not tested**: not the batch size we wanted, see below |") == 3, "dark": "batch size not known" in text and "not tested**" not in text, "noseed": "with a seed: " in text and "Refused by the server" in text, "busy": text.count("| **not tested**") == 1 and "other requests ran at the same time" in text and text.count("(the other run did not test this)") == 0}.get(name, True)
        if text: O = json.load(open(f"{d}/{name}/result.json"))["counts"]["ordinary"]; Z = [z for o in O for z in o["zero"]]; good = len(Z) == sum(o["applied"]["impossible"] for o in O) and all(z["judged"] == "forbidden" and len(z["row"]) >= 20 and {"prompt", "step", "token"} <= set(z) for z in Z) and (len(Z) > 0) == ("cold" in defect or "wide" in defect); ok &= good; print("   tokens with chance 0 saved:", len(Z), "" if good else "BAD")
        for title, x in parts.items():                                      # the commands in the report: the right form, and they show the defect
            if "too rarely or never" not in title or "already shown" in x and "Example" not in x: continue
            form = "none" if "no command to repeat it" in x else "seed" if '"seed": ' in x else "plain"; want = "none" if defect == "hidden" else "seed" if "with a seed" in title else "plain"; ok &= form == want; print("  ", title, "|", form, "" if form == want else "BAD, expected " + want)
            if form != "none":
                r = subprocess.run(["bash", "-c", x.split("```bash\n")[1].split("```")[0]], capture_output=True, text=True); token = re.search(r"We sent this once more: token (\d+) should come about \d+ times in (\d+) answers", x); got = dict(eval(r.stdout or "[]")); shown = got and sum(got.values()) == int(token[2]) and f"token_id:{token[1]}" not in got; ok &= bool(shown); print("     run again:", "shows it" if shown else "BAD", r.stdout.strip()[:120], r.stderr[:300])
        bad += not ok; print("ok " if ok else "BAD", name, "\n", (text if os.environ.get("FULL") else text.split("\n## ")[0].split("\n| Part")[0]) + c.stderr, flush=True)
    c = subprocess.run([sys.executable, H + "/answercheck.py", "--url", f"http://127.0.0.1:{srv.server_port}", "--out", d + "/no", "--old", f"{d}/{name}/result.json"], capture_output=True, text=True); ok = c.returncode == 2 and "did not run: the old result used other prompts" in c.stderr; bad += not ok; print("ok " if ok else "BAD", c.stdout, c.stderr)
    return bad


def sglang():
    """The program against a made-up SGLang server: right; top-p 2% too large; the frequency penalty is not applied."""
    import http.server, math, random, subprocess, tempfile, threading
    state = dict(defect="", seeds=0); V = 60

    class Web(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *x): pass
        def send(self, x, code=200): b = json.dumps(x).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): x = {"/v1/models": dict(data=[dict(id="made-up", owned_by="sglang")]), "/get_server_info": dict(version="made-up " + (state["defect"] or "right"), mem_fraction_static=.5)}.get(self.path); self.send(x or {}, 200 if x else 404)
        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); p = dict(dict(top_p=1.0, top_k=-1, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, n=1), **q["sampling_params"]); state["seeds"] += "seed" in str(p); ids = q["input_ids"] if "input_ids" in q else [random.Random(q["text"]).randrange(V, 10 ** 6)]; out = [self.one(p, list(ids), ids) for _ in range(p["n"])]
            self.send(out if p["n"] > 1 else out[0])
        def one(self, p, ids, given):
            own, top, T = [], [], p["temperature"] or 1.0; seen = {}; r = random.Random()
            for _ in range(p["max_new_tokens"]):
                g = random.Random(str(ids)); x = [(g.gauss(0, 1.6) - (p["presence_penalty"] + (0 if "penalty" in state["defect"] else p["frequency_penalty"]) * seen[t] if t in seen else 0)) / T for t in range(V)]; z = math.log(sum(map(math.exp, x))); lp = [y - z for y in x]; o = sorted(range(V), key=lambda t: -lp[t]); w = [math.exp(lp[t]) for t in o]; m = 0; acc = 0.
                n = min(p["top_k"] if p["top_k"] > 0 else V, sum(y >= p["min_p"] * w[0] for y in w)); top_p = p["top_p"] * (1.02 if "wide" in state["defect"] else 1) if p["top_p"] < 1 else 1
                while m < n and (top_p >= 1 or acc < top_p): acc += w[m]; m += 1
                t = o[0] if p["temperature"] == 0 else r.choices(o[:m], w[:m])[0]; own.append([lp[t], t, None]); top.append([[lp[u], u, None] for u in o[:20]]); ids.append(t); seen[t] = seen.get(t, 0) + 1
            return dict(output_ids=[x[1] for x in own], meta_info=dict(input_token_logprobs=[[None, t, None] for t in given], output_token_logprobs=own, output_top_logprobs=top))
    class Srv(http.server.ThreadingHTTPServer): request_queue_size = 512; daemon_threads = True
    srv = Srv(("127.0.0.1", 0), Web); threading.Thread(target=srv.serve_forever, daemon=True).start(); d = tempfile.mkdtemp(); bad = 0; few = d + "/few.txt"; open(few, "w").write("\n".join(open(H + "/prompts.txt").read().split("\n")[:200]))
    for name, code, says in (("right", 0, "# NOTHING WRONG FOUND: sglang"), ("wide", 1, "top_p lets forbidden tokens through. Affected: requests with top_p. Seen"), ("penalty", 1, "presence or frequency penalty is applied wrongly")):
        state["defect"] = name if name != "right" else ""; c = subprocess.run([sys.executable, H + "/answercheck.py", "--url", f"http://127.0.0.1:{srv.server_port}", "--out", f"{d}/{name}", "--prompts", few, "--parallel", "64"] + (["--old", f"{d}/right/result.json"] if name != "right" else []), capture_output=True, text=True); text = open(f"{d}/{name}/report.md").read() if os.path.exists(f"{d}/{name}/report.md") else ""
        ok = c.returncode == code and says in text and "seed," not in text and "atch size" not in text and not state["seeds"]
        if name == "wide": r = subprocess.run(["bash", "-c", text.split("```bash\n")[1].split("```")[0]], capture_output=True, text=True); print("     run again:", r.stdout.strip()[:200], r.stderr[:200]); ok &= sum(dict(eval(r.stdout or "[]")).values()) == 64
        bad += not ok; print("ok " if ok else "BAD", name, "exit", c.returncode, "\n", (text if os.environ.get("FULL") else text.split("\n## ")[0]) + c.stderr, flush=True)
    return bad


if __name__ == "__main__":
    what, *x = sys.argv[1:]
    if what == "agree":
        from multiprocessing import Pool
        with Pool(min(4 * len(x) // 3, 24)) as pool: out = pool.map(agree, [(w, part) for w in zip(x[::3], x[1::3], x[2::3]) for part in range(4)], 1)      # four parts of each file, at the same time
        print("\n".join(l for _, o in out for l in o)); sys.exit(any(b for b, _ in out))
    if what in ("honest", "planted", "cold"): bad = simulate(what, *map(int, x))
    if what == "sealed": bad = sealed_sets(int(x[0]), x[1:])
    if what == "right": bad = right_servers(*map(int, x))
    if what == "old": bad = pairs()
    if what == "real": bad = real(x)
    if what == "counts": bad = counts(x)
    if what == "starts": bad = starts(*map(int, x))
    if what == "zeros": bad = zeros(*map(int, x))
    if what == "accused": bad = accused(int(x[0]))
    if what == "whole": bad = whole(int(x[0]))
    if what == "sglang": bad = sglang()
    if what == "time":
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        X = read(x[0]); p = dict(a.OFF, temperature=.7, top_p=.8, top_k=20) if len(x) < 3 else dict(a.OFF, temperature=.7, min_p=.05, top_p=.95, top_k=40); t = time.time()
        with ProcessPoolExecutor(int(x[1]), mp_context=multiprocessing.get_context("spawn")) as pool: T = a.tries(p, "vllm"); parts = [j.result() for j in [pool.submit(a.examine, w, p, "vllm", T) for w in X]]; m = a.measure(X, p, "vllm", pool, [q[2] for q in parts])
        print(f"{sum(map(len, X))} tokens, {x[1]} processes, verdicts and values: {time.time() - t:.1f} s; {a.in_words(m, p, 'vllm')}"); bad = 0
    print("bad:", bad); sys.exit(bool(bad))
