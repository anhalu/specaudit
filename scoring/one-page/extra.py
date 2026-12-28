#!/usr/bin/env python3
"""Rules 9 to 11 of PLAN.md: cells "not told apart", highest evidence, groups asked again.   extra.py ROOT   (as analyse.py)"""
import collections, glob, json, os, sys
END = ("groups wrong / judged", "tokens that cannot come", "highest evidence against", "tokens", "seconds with requests")
T = [0, 0]; line = collections.defaultdict(lambda: [0, 0]); page = []; top = []
for s in sorted(os.listdir(sys.argv[1])):
    F = sorted(glob.glob(f"{sys.argv[1]}/{s}/seed-*/check.json"))
    if not F: continue
    S = [0, 0]; ev = []; dr = []; ps = []; ng = asked = 0; states = collections.Counter(); again = []; parts = collections.Counter()
    for f in F:
        x = json.load(open(f)); n = k = 0
        for v, _, C in x["table"]:
            if v in END: continue
            for c in C:
                if c == "-": continue
                n += 1; u = c.startswith("not told apart"); k += u
                if s[0] == "c": line[v][0] += u; line[v][1] += 1
        S[0] += k; S[1] += n
        if s[0] == "c": page.append((k, n, x["seed"]))
        for g in x["groups"]:
            ng += 1; states[g["state"]] += 1
            if g.get("evidence") is not None: ev.append((g["evidence"], x["seed"], g["group"], g["endpoint"], g["value"]))
            if len(g.get("rounds") or []) > 1: asked += 1; again.append((x["seed"], g["group"], g["value"], g["state"], [r[0] for r in g["rounds"]]))
        dr.append((x["draws"]["evidence"], x["seed"])); ps += [(z["p"], x["seed"], z["test"]) for z in (x["text"] or {}).get("tests", [])]
        for e, w in x["evidence"].items(): parts[e, w] += 1
    print(f"## {s}: {len(F)} runs; cells not told apart {S[0]} of {S[1]} ({S[0] / max(1, S[1]):.1%}); groups {ng} {dict(states)}; asked again {asked}; evidence {dict(parts)}")
    print("  highest evidence of a group:", max(ev, default=None), "| of the draws:", max(dr), "| smallest p of the text:", min(ps, default=None))
    if s[0] == "c": print("  asked again:", again); T[0] += S[0]; T[1] += S[1]; top += ev
if T[1]:
    page.sort(); med = lambda v: sorted(v)[len(v) // 2]
    print(f"\n## clean, all: {len(page)} pages, not told apart {T[0]} of {T[1]} ({T[0] / T[1]:.1%}); on a page median {med([p[0] for p in page])} ({page[0][0]} to {page[-1][0]}) of {med([p[1] for p in page])} cells; highest share of a page {max(p[0] / p[1] for p in page):.1%}")
    for v, (k, n) in sorted(line.items(), key=lambda z: -z[1][0]): print(f"  {v}: {k} of {n}")
