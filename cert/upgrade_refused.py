#!/usr/bin/env python3
"""Side count, written AFTER the truth was opened, no result: would the decisions of compare.py change if it also stopped when something judged on the old side is refused on the new side?
upgrade_refused.py DATA VERDICTS_CSV. Judged: the pair (endpoint, value) has a group right or wrong in all three old checks. Refused: all three new checks list it under not_judged as "endpoint, value: refused", or the whole endpoint as answered 4xx. compare.py is not changed."""
import csv, json, re, sys
D, V = sys.argv[1:]; load = lambda s: [json.load(open(f"{D}/{s}/check-{c}/check.json")) for c in (8101, 8102, 8103)]
def judged(s): return set.intersection(*({(g["endpoint"], x) for g in d["groups"] or [] if g["state"] in ("right", "wrong") for x in g["value"].split(" and ")} for d in load(s)))
def refused(s):
    S = []
    for d in load(s):
        v = set()
        for l in d["not_judged"] or []:
            m = re.match(r"(completions|chat|responses|batch), ([a-z_]+): refused", l)
            if m: v.add((m[1], m[2]))
            m = re.match(r"(completions|chat|responses|batch): .*answered 4\d\d", l)
            if m: v.add((m[1], "*"))
        S.append(v)
    return set.intersection(*S)
for s in "V33 V34 V35 V36 D33 D34 D35 D36 S0 S1 Y6 Y7 Y8".split(): print(s, "judged", len(judged(s)), "refused", sorted(map(" ".join, refused(s))))
for r in csv.DictReader(open(V)):
    J, X, W = judged(r["old"]), refused(r["new"]), refused(r["old"]); f = lambda Z: {p for p in J if p in Z or (p[0], "*") in Z}; hit = sorted(map(" ".join, f(X))); alone = sorted(map(" ".join, f(X) - f(W)))
    print(r["way"], r["old"], r["new"], "|", r["compare_decision"], "->", "stop" if hit else r["compare_decision"], "|", "; ".join(hit), "| refused on the new side only:", "stop" if alone else r["compare_decision"], "; ".join(alone))
