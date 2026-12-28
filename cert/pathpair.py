#!/usr/bin/env python3
"""A second rival of kit/pathcheck.py: the raw answers of two servers to the same plan. Greedy answers are compared token by token, sampled ones by a two-sample test for each group:
whole answers are shuffled between the two servers, and two statistics are looked at, how often each token comes and the mean log-probability of the returned tokens. It needs a second server that is right.
usage: pathpair.py old/answers.json.gz new/answers.json.gz [out.json]      exit code: 0 no difference, 1 different, 2 not comparable"""
import gzip, json, sys
from collections import Counter, defaultdict
import numpy as np
SHUFFLES = 20000; LEVEL = 0.001


def load(f):
    out = defaultdict(list)
    for a in json.load(gzip.open(f, "rt", encoding="utf-8")):
        if a.get("round", 1) == 1: out[a["group"]].append(a)                    # repeats of single groups happen on one server only
    return out


def shuffled(A, B, r):
    """p-value of the larger of two standardized distances under shuffles of whole answers."""
    X = A + B; n = len(A); names = [t for t, _ in Counter(s[0] for a in X for s in a["steps"]).most_common(300)]; at = {t: i for i, t in enumerate(names)}; F = np.zeros((len(X), len(names))); L = np.array([len(a["steps"]) for a in X], float); S = np.array([sum(s[1] for s in a["steps"]) for a in X])
    for i, a in enumerate(X):
        for s in a["steps"]:
            if s[0] in at: F[i, at[s[0]]] += 1
    M = np.zeros((SHUFFLES + 1, len(X))); M[0, :n] = 1
    for k in range(1, SHUFFLES + 1): M[k, r.permutation(len(X))[:n]] = 1
    a, b = M @ L, (1 - M) @ L; tokens = (((M @ F) / a[:, None] - ((1 - M) @ F) / b[:, None]) ** 2 / (F.sum(0) + 1)).sum(1); mean = np.abs((M @ S) / a - ((1 - M) @ S) / b); z = np.maximum(*((x - x.mean()) / (x.std() + 1e-12) for x in (tokens, mean)))
    return float((z >= z[0] - 1e-12).mean())


def main(old, new, out=None):
    A, B = load(old), load(new); r = np.random.default_rng(1); R = []
    for g in sorted(A.keys() & B.keys()):
        x, y = A[g], B[g]
        if not all(a["steps"] for a in x + y): continue
        if x[0]["mode"] == "greedy": k = [i for i, (a, b) in enumerate(zip(x, y)) if [s[0] for s in a["steps"]] != [s[0] for s in b["steps"]]]; R.append(dict(group=g, text=x[0]["text"], mode="greedy", answers=len(x), differ=len(k), different=bool(k)))
        else: p = shuffled(x, y, r); R.append(dict(group=g, text=x[0]["text"], mode="sampled", answers=len(x) + len(y), p=p, different=p <= LEVEL))
    s = [x for x in R if x["mode"] == "sampled"]; q = [x for x in R if x["mode"] == "greedy"]; lone = sorted(A.keys() ^ B.keys())
    print(f"{'NOT COMPARED' if not R else 'SAMPLED: ' + ('DIFFERENT' if any(x['different'] for x in s) else 'NO DIFFERENCE') + ', GREEDY: ' + ('DIFFERENT' if any(x['different'] for x in q) else 'NO DIFFERENCE')} (two runs of one real server also differ in greedy answers, because of rounding in other batches): greedy {sum(x['different'] for x in q)} of {len(q)} groups differ ({sum(x['differ'] for x in q)} of {sum(x['answers'] for x in q)} answers); sampled {sum(x['different'] for x in s)} of {len(s)} groups differ at p <= {LEVEL}")
    for x in R:
        if x["different"]: print(f"- {x['text']}: " + (f"{x['differ']} of {x['answers']} greedy answers are not the same" if x["mode"] == "greedy" else f"p = {x['p']:.1g}"))
    if lone: print(f"- not compared: {len(lone)} groups that only one of the two has")
    if out: json.dump(R, open(out, "w"))
    return 2 if not R else int(any(x["different"] for x in R))


if __name__ == "__main__": sys.exit(main(*sys.argv[1:]))
