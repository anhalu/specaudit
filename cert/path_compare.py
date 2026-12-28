#!/usr/bin/env python3
"""A fairer form of cert/pathpair.py: the saved answers of a labelled server against those of the clean build "-" of its group. Made with the key open. The rule was fixed on "-" and the clean labels K, N, Z only.

The rule. Every label is accused falsely at most once in 1,000: 0.0005 for sampled answers, 0.0005 for the answers that repeat (greedy, beam search, sampled with a seed).
Pairs: the same request, endpoint, prompt and values on both servers, in every round that both have.
Cells: all answers; each endpoint; each endpoint x value under test, x way the value is given (set, other than the default, left out, switched off), x neighbours.
1 Sampled. Nine numbers for each answer: mean log-probability; mean log rank in the row; share of best tokens; mean distance to the best token; share of tokens that came before in the answer; mean number of earlier comings;
  share of tokens outside the row; length; and one distance between the token counts of the two servers. For each cell and number: sum of differences / root of the sum of their squares (the distance of the counts: cube root, standardized).
  If the servers are equal, the two answers of a pair can change places. All pairs are swapped at random 100,000 times, the same swaps for all cells and numbers, and the largest value of all is kept. A cell is accused if its value is reached by at most 0.0005 of these.
2 Answers that repeat. For each answer: is it different from "-" at all; before its middle; in its first tenth. Fisher's exact test, one side, on the number of such requests in a cell: the label against the clean label of its group,
  or against the clean labels of all three groups where these agree (Fisher, each two, p > 0.05). Greedy, seeded, and beam search by its number of beams are counted apart. The beams of one request count once, by the earliest difference. Bonferroni over all tests made.
  A clean label is itself the yardstick here, so only part 1 is a test of it.
usage: path_compare.py <run folder> <out.json> [group-label ...]"""
import gzip, json, math, sys, time
from collections import Counter, defaultdict
from itertools import combinations
from multiprocessing import Pool
import numpy as np
CLEAN = {"1": "K", "2": "N", "3": "Z"}; LEVEL = 0.0005; SWAPS = 100000; WAY = dict(request="set, all other values too", differs="other than the default", default="left out", off="switched off")
NUMBERS = ["log-probability", "rank", "share of best tokens", "distance to the best token", "share of repeated tokens", "earlier comings", "outside the row", "length"]


def load(run, name):
    plan = {r["id"]: r for r in json.load(open(f"{run}/{name}/plan.json"))["requests"]}; seen = Counter(); out = {}
    for a in json.load(gzip.open(f"{run}/{name}/answers.json.gz", "rt")):
        r = plan.get(a["id"]) or plan[a["id"].rsplit("_", 1)[0]]; k = (a["id"], a.get("round", 1)); out[k + (seen[k],)] = (r, a["steps"]); seen[k] += 1
    return out


def cells(r): e = r["endpoint"]; return ["all endpoints", e, f"{e}, {r['value']}", f"{e}, values {WAY[r['who']]}", f"{e}, neighbours {r['near']}"]


def numbers(steps):
    before = Counter(); x = np.zeros(8)
    for t, lp, row in steps: s = [v for _, v in row]; top = max(s); x += [lp, math.log(1 + sum(v > lp + 1e-6 for v in s)), lp >= top - 1e-6, top - lp, before[t] > 0, before[t], all(t != k for k, _ in row), 0]; before[t] += 1
    return np.append(x[:7] / max(len(steps), 1), len(steps))


def pairs(A, B): return [(r, a, B[k][1]) for k, (r, a) in sorted(A.items()) if k in B and (B[k][0]["endpoint"], B[k][0]["sent"]) == (r["endpoint"], r["sent"])]


def fixed(r): return r["mode"] == "greedy" or "seed" in r["sent"]


def sampled(P):
    P = [p for p in P if not fixed(p[0])]; C = defaultdict(list); rng = np.random.default_rng(1)
    for i, (r, _, _) in enumerate(P):
        for c in cells(r): C[c].append(i)
    D = np.array([numbers(b) - numbers(a) for _, a, b in P]); names = [t for t, _ in Counter(s[0] for _, a, b in P for s in a + b).most_common(400)]; at = {t: i for i, t in enumerate(names)}; F = np.zeros((len(P), len(names)), np.float32)
    for i, (_, a, b) in enumerate(P):
        for x, sign in ((a, -1), (b, 1)):
            for s in x:
                if s[0] in at: F[i, at[s[0]]] += sign
    keys = [c for c in C if len(C[c]) > 1 and (D[C[c]] ** 2).sum() > 0]; T = []; Q = []
    for start in range(0, SWAPS, 10000):
        S = rng.choice(np.float32([-1, 1]), (10000, len(P))); t, q = [], []
        if start == 0: S[0] = 1                                                 # the pairs as they are
        for c in keys: d = D[C[c]]; n = np.sqrt((d ** 2).sum(0)); t.append(np.abs(S[:, C[c]] @ np.where(n > 0, d / np.where(n > 0, n, 1), 0).astype(np.float32))); f = F[C[c]]; w = (f ** 2).sum(0); q.append(np.cbrt(((S[:, C[c]] @ f) ** 2 / (w + 1)).sum(1)))
        T.append(np.stack(t, 1)); Q.append(np.stack(q, 1))
    T = np.concatenate(T); Q = np.concatenate(Q); Q = ((Q - Q.mean(0)) / (Q.std(0) + 1e-9))[:, :, None]; T = np.concatenate([T, Q], 2); top = np.sort(T.reshape(len(T), -1).max(1)); found = []
    for i, c in enumerate(keys):
        j = int(T[0, i].argmax()); found.append(dict(cell=c, pairs=len(C[c]), number=(NUMBERS + ["token counts"])[j], value=float(T[0, i, j]), change=float(D[C[c], j].mean()) if j < 8 else None, p=float((top >= T[0, i, j] - 1e-5).mean())))
    return sorted(found, key=lambda x: (x["p"], -x["value"])), len(P)


def early(P):
    """{cell: {request: how far into the answer the first difference comes, 0 to 1; 1 is no difference}}"""
    out = defaultdict(dict)
    for n, (r, a, b) in enumerate(P):
        if not fixed(r): continue
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x[0] != y[0]), None); x = 1.0 if i is None and len(a) == len(b) else (min(len(a), len(b)) if i is None else i) / max(len(a), len(b)) * 0.999
        kind = f"beam search, {r['sent'].get('n', 1)} beams" if r["sent"].get("use_beam_search") else "seed" if "seed" in r["sent"] else "greedy"; key = r["id"] if kind.startswith("beam") else n
        for c in cells(r): c = f"{kind}: {c}"; out[c][key] = min(out[c].get(key, 1.0), x)
    return out


def fisher(a, n, b, m):
    """Chance of at least a of n, if a + b of the n + m are different and the two sides are equal."""
    k = a + b; return sum(math.comb(n, i) * math.comb(m, k - i) for i in range(a, min(n, k) + 1) if k - i <= m) / math.comb(n + m, k)


def repeating(P, clean, own):
    L = early(P); found = []
    for c, x in L.items():
        for name, limit in (("different at all", 1), ("different before the middle", 0.5), ("different in the first tenth", 0.1)):
            count = lambda y: (sum(v < limit for v in y.values()), len(y)); R = {g: count(y[c]) for g, y in clean.items() if c in y}
            if own not in R: continue
            agree = len(R) == 3 and all(min(fisher(*u, *v), fisher(*v, *u)) > 0.025 for u, v in combinations(R.values(), 2)); ref = [sum(v) for v in zip(*R.values())] if agree else R[own]; a, n = count(x)
            found.append(dict(cell=c, what=name, label=[a, n], clean=list(ref), groups=3 if agree else 1, p=fisher(a, n, *ref)))
    for x in found: x["p"] = min(1, x["p"] * len(found))
    return sorted(found, key=lambda x: x["p"])


def one(job):
    run, name = job; g, label = name.split("-"); t = time.time(); P = pairs(load(run, g + "-plain"), load(run, name)); s, n = sampled(P); r = []
    if label not in CLEAN.values(): r = repeating(P, {h: early(pairs(load(run, h + "-plain"), load(run, f"{h}-{c}"))) for h, c in CLEAN.items()}, g)
    return dict(name=name, sampled=s, repeating=r, pairs=n, fixed=len(P) - n, seconds=time.time() - t)


def main(run, out, *names):
    with Pool(3) as pool: X = pool.map(one, [(run, n) for n in names], 1)
    for x in X:
        s = [c for c in x["sampled"] if c["p"] <= LEVEL]; r = [c for c in x["repeating"] if c["p"] <= LEVEL]
        print(f"{x['name']}: {'ACCUSED' if s or r else 'not accused'}; sampled {len(s)} of {len(x['sampled'])} cells ({x['pairs']} pairs), repeating {len(r)} of {len(x['repeating'])} tests ({x['fixed']} pairs), {x['seconds']:.0f} s")
        for c in (s or x["sampled"][:3])[:8]: print(f"  sampled  {c['cell']} ({c['pairs']}): {c['number']}, value {c['value']:.1f}, change {c['change'] if c['change'] is None else round(c['change'], 3)}, p {c['p']:.2g}")
        for c in (r or x["repeating"][:3])[:8]: print(f"  repeats  {c['cell']}: {c['what']} {c['label'][0]} of {c['label'][1]}, clean {c['clean'][0]} of {c['clean'][1]} ({c['groups']} groups), p {c['p']:.2g} after correction")
    json.dump(X, open(out, "w"))


if __name__ == "__main__": main(*sys.argv[1:])
