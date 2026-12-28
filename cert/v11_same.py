#!/usr/bin/env python3
"""Version 1.1 of kit/check.py against the frozen program on saved runs: the outputs of cert/path_again.py with both kits (ag-old-*.json, ag-new-*.json in one folder) and, if there, of cert/text_again.py (tx-*.json).
Prints one line for each run folder: groups compared, groups with another verdict, draws, text, exit code. Folders of a blind round: only whether the exit code is the same, nothing else is printed or kept.
First used on 212 saved runs, 2026-12-25: no difference (kit-v11.md). usage: v11_same.py <folder with the json files>"""
import glob, json, os, sys
from collections import defaultdict
D = sys.argv[1]; read = lambda pat: {x["folder"].rstrip("/"): x for f in sorted(glob.glob(os.path.join(D, pat))) for x in json.load(open(f))}
old, new, text = read("ag-old-*.json"), read("ag-new-*.json"), read("tx-*.json"); key = lambda g: (g["new"], g["seen"], g["what"], None if g["evidence"] is None else round(g["evidence"], 2))
code = lambda x, t: int(any(g["new"] == "wrong" for g in x["groups"]) or bool(x["draws"]) and x["draws"]["state"] == "wrong" or t == "wrong")
R = defaultdict(lambda: defaultdict(int)); lines = []
for d in sorted(set(old) & set(new)):
    a, b = old[d], new[d]; t = text.get(d); run = d.split("/cert/")[-1].split("/")[0]; r = R[run]; A = {g["group"]: g for g in a["groups"]}; B = {g["group"]: g for g in b["groups"]}; to, tn = (t["old"]["state"], t["new"]["state"]) if t and t.get("old") else (None, None)
    if "blind3" in d: r["runs"] += 1; r["other exit code"] += code(a, to) != code(b, tn); continue
    other = [g for g in A if g not in B or A[g]["new"] != B[g]["new"]] + [g for g in B if g not in A]; numbers = [g for g in A if g in B and key(A[g]) != key(B[g]) and g not in other]
    r["runs"] += 1; r["groups"] += len(A); r["other verdict"] += len(other); r["other numbers"] += len(numbers); r["other draws"] += (a["draws"] or {}).get("state") != (b["draws"] or {}).get("state"); r["old program differs from the saved page"] += sum(g["new"] != g["old"] and g["new"] != "open" for g in A.values())
    r["text tests"] += t["old"]["tests"] if t and t.get("old") and "tests" in t["old"] else 0; r["other text"] += bool(t) and t["old"] != t["new"]; r["text not reproduced"] += bool(t) and t.get("replay_same") not in (True, None); r["other exit code"] += code(a, to) != code(b, tn)
    lines += [f"   {d}: {g}: {A.get(g, {}).get('new')} to {B.get(g, {}).get('new')}: {B.get(g, A.get(g))['text']}" for g in other] + ([f"   {d}: text {t['old']['state']} to {t['new']['state']}, {t['removed']} tests removed ({t['held'] or t['drift']})"] if t and t["old"] != t["new"] else [])
for run, r in R.items(): print(run + ": " + ", ".join(f"{k} {v}" for k, v in r.items()))
print("\n".join(lines) or "no difference"); print(f"old only: {len(set(old) - set(new))}, new only: {len(set(new) - set(old))}, text for {len(text)}")
