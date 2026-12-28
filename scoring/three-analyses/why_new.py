"""Why 0.35.0 (8B) is called new against itself: all choices, by the kind of the wrong call. Written after the result. python3 why_new.py <folder of compare.py> <data>"""
import sys, glob, itertools, json; from collections import Counter
sys.path.insert(0, sys.argv[1]); import compare as C
F = sorted(glob.glob(f"{sys.argv[2]}/d2/*/check.json")); R = [C.load(f, "rows") for f in F]; print("defaults of the server:", json.load(open(F[0]))["defaults"])
for k in (3, 4, 5):
    n = Counter()
    for i in itertools.combinations(range(10), k):
        for j in itertools.combinations([x for x in range(10) if x not in i], k):
            new = C.compare([R[a] for a in i], [R[b] for b in j])["new"]; n["choices"] += 1; n["new"] += bool(new)
            if new: n["only another value named (" + ", ".join(sorted({x for p in new for x in p["named"]} - {"min_p"})) + ")" if all("min_p" not in p["named"] for p in new) else "min_p at one more endpoint" if all("at" in p for p in new if "min_p" in p["named"]) else "min_p itself"] += 1
    print(k, dict(n))
