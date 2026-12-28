"""Rows only, compare.py version 2: k runs a side, random choices. python3 runs.py <folder of compare.py> <data> <k> <x> <y> <n>"""
import glob, itertools, json, math, os, random, sys
from collections import Counter
sys.path.insert(0, sys.argv[1]); import compare as C
data, k, x, y, N = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]); runs = {s: [C.load(f, "rows") for f in sorted(glob.glob(os.path.join(data, s, "*", "check.json")))] for s in {x, y}}; a, b = len(runs[x]), len(runs[y])
size = math.comb(a, k) * (math.comb(b - k, k) if x == y else math.comb(b, k)); r = random.Random(1); n = Counter()
if not size: print(json.dumps(dict(data=os.path.basename(data), k=k, pair=f"{x}->{y}", choices=0))); sys.exit()
if size <= N: P = [(i, j) for i in itertools.combinations(range(a), k) for j in itertools.combinations(range(b), k) if x != y or not set(i) & set(j)]
else:
    P = set()
    while len(P) < N:
        if x == y: s = r.sample(range(a), 2 * k); P.add((tuple(sorted(s[:k])), tuple(sorted(s[k:]))))
        else: P.add((tuple(sorted(r.sample(range(a), k))), tuple(sorted(r.sample(range(b), k)))))
for i, j in sorted(P):
    R = C.compare([runs[x][q] for q in i], [runs[y][q] for q in j]); n[f"exit {R['exit']}"] += 1; n["new"] += bool(R["new"]); n["new min_p"] += any("min_p" in p["named"] for p in R["new"]); n["gone"] += bool(R["gone"]); n["known"] += bool(R["known"])
    n["old side wrong"] += any(u["wrong"] for u in R["sides"][0].values()); n["new side wrong"] += any(u["wrong"] for u in R["sides"][1].values())
print(json.dumps(dict(data=os.path.basename(data), k=k, pair=f"{x}->{y}", runs=[a, b], possible=size, choices=len(P), **n)))
