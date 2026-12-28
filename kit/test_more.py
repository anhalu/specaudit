#!/usr/bin/env python3
"""more.py against made-up servers; needs numpy, no GPU. Each part takes about a minute on 28 processors; JOBS: how many at a time.
    test_more.py means               exact: every ratio of shares() has the mean 1 on a right server, computed over all tokens of 300 rows; and how many tokens find a mean change of 1%, 2% and 3%
    test_more.py apart [right, 60]   right servers whose Responses endpoint hides its thinking, with and without equal scores, chat showing the thinking or not: none accused; each value lost at Responses: named
    test_more.py places            same_place(): the mean is 1, and what is found
    test_more.py names              exact: a returned token without its name raises no mean above 1; leaving such steps out would
    test_more.py copies             exact: a front end that gives the score of the returned token twice, once shortened, or without its name, raises no mean of shares() and same_place() above 1; and settle(): what counts as shown twice
    test_more.py stated             a stop token let into the JSON counts only with the backend stated
    test_more.py ends [right, 28]    stop tokens, stop strings, schema: right servers not accused, each fault named"""
import math, os, random, subprocess, sys, tempfile
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); D = os.environ.get("SHIM")
if not D: D = tempfile.mkdtemp(); os.environ["SHIM"] = D; subprocess.run([sys.executable, H + "/test_check.py", "shim", D], check=True)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); sys.path.insert(0, D); import more


def made_up():
    r = random.Random(1); rows = []
    for _ in range(300): w = sorted((math.exp(r.gauss(0, 1.5)) for _ in range(5)), reverse=True); rows.append(([x / sum(w) for x in w], r.sample(range(151936), 5)))
    return rows


def found(a):
    """Is this change found in this many tokens? The chance is moved from the best token to the others, as shared noise does."""
    shift, n, seed = a; g = random.Random(seed); A = []; rows = made_up()
    for i in range(n): q = rows[g.randrange(300)][0]; m = min(shift, q[0] / 2); t = g.choices(range(5), [q[0] - m] + [x + m / 4 for x in q[1:]])[0]; A.append((t, [(j, math.log(x)) for j, x in enumerate(q)] + [(9, -30.0)]))
    return shift, n, more.joined([more.shares([A], 5)])["evidence"] >= math.log10(1000 / 0.05)


def means():
    worst = 0.0
    for q, ids in made_up():
        for x in more.scores(ids, q, set(ids[1:3])):
            for h in more.STEPS: m = sum(a * math.exp(h * b) for a, b in zip(q, x)); worst = max(worst, abs(sum(a * math.exp(h * b - math.log(m)) for a, b in zip(q, x)) - 1))
    print(f"{len(more.SCORES)} scores, {len(more.STEPS)} numbers each; largest distance of a mean from 1: {worst:.1g}"); N = [(d, n) for d in (0.0, 0.01, 0.02, 0.03) for n in (15000, 30000, 60000)]; bad = worst > 1e-9
    with Pool(int(os.environ.get("JOBS", 28))) as pool: R = pool.map(found, sorted(((d, n, s) for d, n in N for s in range(10)), key=lambda j: -j[1]), 1)
    for d, n in N: k = sum(x for a, b, x in R if (a, b) == (d, n)); bad |= k > 0 if d == 0 else k < 9 if (d, n) == (0.02, 60000) else False; print(f"mean change {d:.0%}, {n:,} tokens: found {k} of 10")
    return bad


def one_place(a):
    """8 prompts, 1,500 answers of 4 tokens. In each place the chance of one token moves to another one; which two, is drawn anew for each place."""
    shift, seed = a; r = random.Random(seed); P = []; S = []
    for _ in range(8):
        world = {}; A = []
        for _ in range(1500):
            before = (); ans = []
            for at in range(4):
                if before not in world:
                    w = sorted((math.exp(r.gauss(0, 1.5)) for _ in range(5)), reverse=True); q = [x / sum(w) for x in w]; z = list(q); i, j = r.sample(range(5), 2); m = min(shift, q[i] / 2) if at else 0; z[i] -= m; z[j] += m; world[before] = q, z
                q, z = world[before]; t = r.choices(range(5), z)[0]; ans.append((t, [(i, math.log(x)) for i, x in enumerate(q)] + [(9, -30.0)])); before += (t,)
            A.append(ans)
        P.append(more.same_place(A, 5)); S.append(more.shares(A, 5))
    return shift, more.joined(S, P)


def places():
    """The factor of same_place() has the mean 1 for every guess; and what is found."""
    r = random.Random(2); worst = 0.0
    for q, ids in made_up():
        for p in more.PRIOR: C = [r.randrange(400) for _ in q]; n = sum(C); worst = max(worst, abs(sum(x * (c + p * x) / ((n + p) * x) for x, c in zip(q, C)) - 1))
    bad = worst > 1e-9; print(f"largest distance of a mean from 1: {worst:.1g}"); R = {}; bar = math.log10(1000 / 0.05)
    with Pool(int(os.environ.get("JOBS", 28))) as pool:
        for d, x in pool.imap_unordered(one_place, [(d, s) for d in (0.0, 0.01, 0.02) for s in range(60 if d == 0 else 10)]): R.setdefault(d, []).append(x)
    for d in sorted(R): X = sorted(x["evidence"] for x in R[d]); k = sum(x >= bar for x in X); alone = sum(x["shares"] >= bar for x in R[d]); bad |= k > 0 if d == 0 else k < 9 if d == 0.02 else False; print(f"change {d:.0%} in each place, 48,000 tokens: found {k} of {len(X)} (by the averages alone {alone}); evidence 10^{X[0]:.1f} to 10^{X[-1]:.1f}")
    return bad


def copies():
    """Rows with equal scores among the best five, in the precision of a server. For each token that could come, the step as the front end sends it goes through the check; the mean over the tokens must be 1 (at most 1 if the name is hidden)."""
    import check as c, numpy as np; r = random.Random(3); high = {}; exp = math.exp
    for _ in range(400):
        w = sorted((round(r.gauss(0, 1.5) * 4) / 4 for _ in range(12)), reverse=True); Z = math.log(sum(map(exp, w))); ids = r.sample(range(151936), 12); lp = [float(np.float32(x - Z)) for x in w]
        if lp[4] - lp[5] < 1e-4: continue
        row = [list(x) for x in zip(ids, lp)][:7]; q = [exp(x) for x in lp[:5]]; q = [x / sum(q) for x in q]; old = [row[1][0], row[3][0]]
        ways = {"short, as version 1.4 reads it": lambda t, y: (t, c.shown([t, float(str(np.float32(y))), row], False, 7)), "short, written into the row as before": lambda t, y: (t, sorted((dict(map(tuple, row)) | {t: float(str(np.float32(y)))}).items(), key=lambda x: (-x[1], x[0]))),
                "without its name": lambda t, y: next((n[0] if len(n) == 1 else tuple(n), c.shown([n[0], y, row], False, 7)) for n in [c.came_as(["", float(str(np.float32(y))), row])])}
        for way, f in ways.items():
            if "before" in way and not any(a == b for a, b in zip(lp[:4], lp[1:5])): continue
            X = [([(old[0], row), f(t, y)], p) for (t, y), p in zip(row, q)]; plain = [(old[0], row)]
            E = [sum(p * exp(more.shares([a], 5)["total"][i][k] - more.shares([plain], 5)["total"][i][k]) for a, p in X) for i in range(len(more.SCORES)) for k in range(0, len(more.STEPS), 5)] if way != "short, written into the row as before" else [sum(p * exp(z[i][k]) for z, p in Y) for Y in [[(more_old(f(t, y)), p) for (t, y), p in zip(row, q)]] for i in range(5) for k in range(len(more.STEPS))]
            past = [[(ids[r.randrange(5)], row)] for _ in range(30)]; b = more.same_place(past, 5)[0]; E += [sum(p * exp(more.same_place(past + [[a[1]]], 5)[0][k] - b[k]) for a, p in X) for k in range(len(more.PRIOR))]; high[way] = max(high.get(way, 0), max(E))
    for way, x in high.items(): print(f"the highest mean of any factor, score {way}: {x:.9f}")
    G = lambda *a: [dict(state="wrong", seen="x", again=x) if x is not None else dict(state="right", seen="") for x in a]; T = lambda bad, *k: dict(state="wrong" if bad or any(k) else "right", bad=[{}] * bad, lists=[("chat", "x", 9, x) for x in k]); ok = True
    for name, g, t, want in [("one group, not shown again", G(False, None), None, 0), ("one group, shown again", G(True, None), None, 1), ("two groups", G(False, False), None, 2), ("one group and a comparison of the text", G(False), T(1), 2), ("one comparison of the text", G(None), T(1), 1), ("one token outside a list, once", G(None), T(0, 0, 1), 0), ("twice", G(None), T(0, 2), 1), ("one group and one such token", G(False), T(0, 1), 2)]:
        c.settle(g, t); n = sum(x["state"] == "wrong" for x in g) + ((t or {}).get("state") == "wrong"); ok &= n == want; print(f"{'ok ' if n == want else 'BAD'} {name}: {n} counted")
    a, b, d = (high[k] for k in ("short, as version 1.4 reads it", "without its name", "short, written into the row as before")); return not (a < 1 + 1e-6 and b < 1 + 1e-6 and d > 1.001 and ok)


def more_old(step):
    """The factors of the five places as candidate 1 of version 1.4 had them: the order of the row as it is."""
    t, row = step; ids = [x for x, _ in row[:5]]; w = [math.exp(y) for _, y in row[:5]]; q = [x / sum(w) for x in w]; j = ids.index(t); return [[h * (i == j) - math.log(sum(a * math.exp(h * (i == k)) for k, a in enumerate(q))) for h in more.STEPS] for i in range(5)]


def one_apart(a):
    import test_pathcheck as t
    seed, fault, coarse, open_ = a; s = t.Fake(seed, (t.QWEN, t.FULL, t.WIDE)[seed % 3], fault, coarse=coarse, hide=20, open_=open_); w = next(i for i in t.COMMON if i % 2)
    out, quiet, tell, _ = more.apart(s.post, "fake", 32, seed, word=(w, t.TEXT[w].strip())); bar = 5e-5 / (len(more.ONE) + len(more.OTHERS) + 1); return a, [z["value"] for z in out if z["p"] <= bar], min((z["p"] for z in out if z["p"] > bar), default=1), quiet


def apart(right):
    import test_pathcheck as t
    J = [(100 + i, "", i % 2 == 0, i % 4 == 3) for i in range(right)] + [(i, f, i % 2 == 0, False) for f in t.NEW if f.startswith(t.DROPS) for i in (1, 2, 3)]; bad = 0; low = []
    with Pool(int(os.environ.get("JOBS", 28))) as pool:
        for (_, f, equal, shows), wrong, p, quiet in pool.imap_unordered(one_apart, J):
            if f:                                                               # a lost repetition penalty, with the server's default in its place, also changes what the other two penalties do
                ok = f[len(t.DROPS):] in wrong and (len(wrong) == 1 or f.endswith("repetition_penalty")); weak = equal and f.endswith("min_p") and not wrong; bad += not (ok or weak); print("ok  " if ok else "weak" if weak else "BAD ", f, "(equal scores)" if equal else "", "->", wrong, quiet if not wrong else "")
            else: bad += bool(wrong) or shows and not any("another part" in q for q in quiet); low.append(p); wrong and print("ACCUSED", equal, shows, wrong)
    print(f"right servers: {len(low)}, smallest p of a test {min(low):.2g}; bad: {bad}"); return bad


def one_ends(a):
    import test_pathcheck as t
    seed, fault = a; s = t.Fake(seed, t.QWEN, fault); P = [l.strip() for l in open(H + "/prompts.txt", encoding="utf-8") if l.strip()]; out, quiet, _ = more.ends(s.post, "fake", P, [more.CHAT, more.COMPLETIONS], 32, seed); return a, [z["test"] for z in out if z["wrong"]], sum(z["broken"] for z in out), len(out), quiet


def ends(right):
    F = {"stop_token_ids ignored": "stop_token_ids", "stop strings ignored": "stop", "the schema is ignored": "response_format", "stop tokens are let into the grammar": "response_format with stop_token_ids"}; bad = 0
    with Pool(int(os.environ.get("JOBS", 28))) as pool:
        for (seed, f), wrong, broken, n, quiet in pool.imap_unordered(one_ends, [(i, "") for i in range(right)] + [(i, f) for f in F for i in range(3)]):
            ok = any(x.endswith(", " + F[f]) for x in wrong) if f else not wrong and not broken and n == 6; bad += not ok
            if f or not ok: print("ok " if ok else "BAD", f or "right server", seed, wrong, broken, n, quiet)
    print(f"right servers: {right}; bad: {bad}"); return bad


def stated():
    """A stop token let into the JSON: wrong only if the operator said that the backend is xgrammar, else a line on the page; a server without the fault gets neither."""
    import check as pc, test_pathcheck as t
    bad = 0; P = [l.strip() for l in open(H + "/prompts.txt", encoding="utf-8") if l.strip()]
    for fault in ("", "stop tokens are let into the grammar"):
        for backend in (None, "auto", "guidance", "xgrammar"):
            s = t.Fake(5, t.QWEN, fault); s.backend = backend; x, _ = pc.asked_too(s, P, None, None, ["responses"], 5); wrong = [z["test"] for z in x["bad"]]; line = [y for y in x.get("told", []) if y.startswith("REPORTED")]
            ok = (len(wrong), len(line)) == ((0, 0) if not fault else (1, 0) if backend == "xgrammar" else (0, 1)); bad += not ok; print("ok " if ok else "BAD", fault or "right server", backend, wrong, line[:1])
    return bad


def names(rows=400):
    """A front end returns some tokens without their name. One step at a time, every token that may come is tried with its chance, so the means are exact, not simulated: of every sum over the values, and of the places. They may not exceed 1.
    Beside it the same if the steps without a name were simply left out: that mean is above 1, so the careful way is needed. Rows with equal scores and without."""
    import math, random, check as c
    r = random.Random(4); worst = left = 0.0; many = open_ = 0; most = 0.0
    for k in range(rows):
        x = sorted((round(r.gauss(0, 1.5) * 4) / 4 if k % 2 else r.gauss(0, 1.5) for _ in range(20)), reverse=True); z = math.log(sum(map(math.exp, x)) * 1.05); T = [f"w{i}" for i in range(20)]; top = [[t, y - z] for t, y in zip(T, x)]; hidden = set(r.sample(T[:8], r.randint(1, 3)))
        p = {**c.API, **c.NOTHING, "top_k": r.randint(3, 8), "temperature": r.choice((0.7, 1.0))}; U = c.rivals(p, c.API, [{**p, "top_k": 0, "temperature": 0.5}, {**p, "min_p": 0.3}]); size = [0.0, 0.0, 0.0]
        order = sorted(range(20), key=lambda i: (-top[i][1], T[i])); cut = p["top_k"]; w = {T[i]: math.exp(top[i][1] / p["temperature"]) for i in order[:cut]}; Z = sum(w.values()); logs = [0.0] * len(U); fit = [0.0] * c.PLACES; plain = [0.0] * len(U); due = c.Counter()
        for t, v in w.items():
            y = dict(top)[t]; R = c.examine(dict(steps=[["" if t in hidden else t, y, top]], prompt=(), cut=False, finish="length", id="x"), p, U, size, False); many += t in hidden; open_ += len(c.came_as(["" if t in hidden else t, y, top])) > 1
            if R["bad"]: print("ACCUSED", k, t, R["bad"][0]["why"]); return 1
            assert t not in R["due"] or R["came"][t], "a token that came is counted as one that did not"
            logs = [a + v / Z * math.exp(b) for a, b in zip(logs, R["logs"])]; fit = [a + v / Z * math.exp(b) for a, b in zip(fit, R["fit"])]; plain = [a + v / Z * (1 if t in hidden else math.exp(b)) for a, b in zip(plain, R["logs"])]
        worst = max(worst, *logs, *fit); left = max(left, *plain)
    print(f"tokens without a name: {many} steps in {rows} rows, {open_} of them left open by equal scores; the highest mean of any sum {worst:.6f} (at most 1); if such steps were left out {left:.2f}"); return worst > 1 + 1e-6 or left < 1.01


if __name__ == "__main__": what, *x = sys.argv[1:]; sys.exit(bool(names() if what == "names" else copies() if what == "copies" else means() if what == "means" else places() if what == "places" else stated() if what == "stated" else apart(int((x + ["60"])[0])) if what == "apart" else ends(int((x + ["28"])[0]))))
