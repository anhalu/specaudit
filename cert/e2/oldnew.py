#!/usr/bin/env python3
"""Old build against new build: the answers of the program's requests on a label against those on the code as published, same seed, so the same requests. The rule is that of cert/path_compare.py (its functions, its bar: 0.0005 for sampled answers, 0.0005 for answers that repeat), read from the files of 1.3.2.
One change, because no clean label is known here: the yardstick for answers that repeat is the published code asked twice with one seed (up to three seeds). Where these agree they are added up, else the one with the largest share of differing answers counts.
usage: oldnew.py OUT.json YARDSTICKS PAIRS     YARDSTICKS: "old:again old:again ...", PAIRS: "label=old:new ..." (folders with check.json and answers.json.gz)"""
import gzip, json, os, sys, time
from collections import Counter
from itertools import combinations
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import path_compare as pc


class Way(dict):
    def __missing__(self, k): return str(k)
pc.WAY = Way(pc.WAY)


def load(d):
    G = {str(g["group"]): g for g in json.load(open(d + "/check.json"))["groups"]}; seen = Counter(); out = {}
    for a in json.load(gzip.open(d + "/answers.json.gz", "rt")):
        g = G.get(str(a["group"]))
        if g is None or not g.get("endpoint"): continue
        k = (str(a["group"]), a["id"], a["round"]); r = dict(id=f"{a['group']}/{a['id']}", endpoint=g["endpoint"], value=str(g["value"]), who=g["who"], near=str(g["near"]), mode=g["mode"], sent=g["sent"] or {})
        out[k + (seen[k],)] = (r, [s[:3] for s in a["steps"] if s[2]]); seen[k] += 1
    return {k: v for k, v in out.items() if v[1]}


def repeating(P, Y):
    L = pc.early(P); found = []
    for c, x in L.items():
        for name, limit in (("different at all", 1), ("different before the middle", 0.5), ("different in the first tenth", 0.1)):
            count = lambda y: (sum(v < limit for v in y.values()), len(y)); R = [count(y[c]) for y in Y if c in y]
            if not R: continue
            agree = all(min(pc.fisher(*u, *v), pc.fisher(*v, *u)) > 0.025 for u, v in combinations(R, 2)); ref = [sum(v) for v in zip(*R)] if agree else max(R, key=lambda v: v[0] / v[1]); a, n = count(x)
            found.append(dict(cell=c, what=name, label=[a, n], clean=list(ref), p=pc.fisher(a, n, *ref)))
    for x in found: x["p"] = min(1, x["p"] * len(found))
    return sorted(found, key=lambda x: x["p"])


def one(job):
    name, old, new, Y = job; t = time.time(); P = pc.pairs(load(old), load(new)); free = [p for p in P if not pc.fixed(p[0])]; s, n = pc.sampled(P) if any([x[0] for x in a] != [x[0] for x in b] or pc.numbers(a).tolist() != pc.numbers(b).tolist() for _, a, b in free) else ([], len(free)); r = repeating(P, [pc.early(pc.pairs(load(a), load(b))) for a, b in Y]); S = [c for c in s if c["p"] <= pc.LEVEL]; R = [c for c in r if c["p"] <= pc.LEVEL]
    return dict(label=name, accused=bool(S or R), pairs=n, fixed=len(P) - n, sampled=S or s[:3], repeating=R or r[:3], cells=len(s), tests=len(r), seconds=round(time.time() - t, 1))


if __name__ == "__main__":
    Y = [tuple(x.split(":")) for x in sys.argv[2].split()]; J = [(x.split("=")[0], *x.split("=")[1].split(":"), Y) for x in sys.argv[3].split()]
    with Pool(int(os.environ.get("E2_POOL", 3))) as pool: X = pool.map(one, J, 1)
    for x in X: s, r = x["sampled"][0] if x["sampled"] else {}, x["repeating"][0] if x["repeating"] else {}; print(f"OLDNEW {x['label']} | {'ACCUSED' if x['accused'] else 'not accused'} | {x['pairs']} sampled pairs, {x['cells']} cells, smallest p {s.get('p')} ({s.get('cell')}: {s.get('number')}) | {x['fixed']} repeating, {x['tests']} tests, smallest p {r.get('p')} ({r.get('cell')}) | {x['seconds']} s", flush=True)
    json.dump(X, open(sys.argv[1], "w"), indent=1)
