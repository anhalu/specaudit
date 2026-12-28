#!/usr/bin/env python3
"""Reads check.json of all runs by the rules of PLAN.md.   analyse.py ROOT   (ROOT/<server>/seed-<n>/check.json, servers c1 c2 c3 c4 d1 d2)"""
import collections, glob, itertools, json, math, os, re, sys
from math import comb
ROOT = sys.argv[1]; V = "min_p"


def upper(k, n, a=.05):                                     # exact one-sided limit of Clopper and Pearson
    lo, hi = k / n, 1.0
    if k == n: return 1.0
    for _ in range(60): p = (lo + hi) / 2; lo, hi = (p, hi) if sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1)) > a else (lo, p)
    return hi


lower = lambda k, n: 1 - upper(n - k, n)


def side(p, only=None):
    """k with 95% chance that one of k runs names it"""
    return 1 if p >= .95 else math.ceil(math.log(.05) / math.log(1 - p) - 1e-9) if p > 0 else None


def one(f, where=None):
    """where: count only wrong groups at these endpoints; then the text is not split by endpoint and is left out."""
    x = json.load(open(f)); G = [g for g in x["groups"] if g["state"] == "wrong" and (not where or g["endpoint"] in where)]; own = [g for g in G if g["near"] != "-"] or G
    rows = {v for g in own for v in g["value"].split(" and ")}; text = set(); ends = collections.defaultdict(set)
    for g in own: [ends[v].add(g["endpoint"]) for v in g["value"].split(" and ")]
    for z in x["findings"]:
        if z["tests"]: text.add(z["value"])
        for t in z["tests"]: m = re.search(r"\b(chat|responses|batch|completions)\b", t); ends[z["value"]].add((m[1] if m else "completions") + " (text)")
    if where: text = set()
    names = rows | text | ({"the random draws"} if x["evidence"]["draws"] == "wrong" and not where else set())
    return dict(seed=x["seed"], wrong=x["wrong"], judged=x["judged"], ev=x["evidence"], names=names, rows=rows, text=text, page={z["value"] for z in x["findings"][:6]}, order=[z["value"] for z in x["findings"]], by={z["value"]: z["by"] for z in x["findings"]}, ends={k: sorted(v) for k, v in ends.items()},
                words="last allowed token" in json.dumps([x["explanations"], x["findings"], x["says"], [g.get("what") for g in G]]), seconds=x["seconds"], ngroups=len(x["groups"]), bad=[(g["group"], g["endpoint"], g["value"], g["what"], g["seen"]) for g in G], tests=[(z["test"], z["p"], z["note"]) for z in (x["text"] or {}).get("bad", [])], sent=sum(1 for g in x["groups"] if g["value"] == V), version=x["version"], tokens=x["first"])


def show(name, R):
    n = len(R); print(f"\n## {name}: {n} runs, version {sorted({r['version'] for r in R})}, seconds {min(r['seconds'] for r in R):.0f} to {max(r['seconds'] for r in R):.0f}")
    for r in R: print(f"  {r['seed']}: {'WRONG' if r['wrong'] else 'nothing wrong' if r['judged'] else 'NOT CHECKED'} text={r['ev']['text']} rows={r['ev']['rows']} draws={r['ev']['draws']} words={r['words']} | " + "; ".join(f"{v} [{r['by'].get(v, 'rows')}] at {', '.join(r['ends'].get(v, []))}" for v in (r["order"] or sorted(r["names"]))))
    for what, k in dict(verdict=lambda r: r["wrong"], named=lambda r: V in r["names"], first_six_lines=lambda r: V in r["page"], first_line=lambda r: r["order"][:1] == [V], by_rows=lambda r: V in r["rows"], by_text=lambda r: V in r["text"], rows_any=lambda r: bool(r["rows"]), text_any=lambda r: bool(r["text"]), draws=lambda r: r["ev"]["draws"] == "wrong", cause_in_words=lambda r: r["words"]).items():
        c = sum(map(k, R)); lo = lower(c, n); print(f"  {what}: {c} of {n}, 95% limits {lo:.3f} to {upper(c, n):.3f}; runs per side {side(c / n)} (at the lower limit {side(lo)})")
    P = list(itertools.combinations(R, 2))
    if P:
        for what, k in dict(all=lambda r: r["names"], rows=lambda r: r["rows"], text=lambda r: r["text"]).items(): print(f"  pairs of pages with other values, {what}: {sum(k(a) != k(b) for a, b in P)} of {len(P)}; one names {V} and the other not: {sum((V in k(a)) != (V in k(b)) for a, b in P)}")
    print("  how often each value is named:", dict(collections.Counter(v for r in R for v in r["names"]).most_common()))
    print("  sets of values:", [(sorted(s), c) for s, c in collections.Counter(frozenset(r["names"]) for r in R).most_common()])


def versus(name, O, N):
    """Old against new; the choices of k runs of each side are independent, so the shares multiply: this is the exact share over all choices."""
    print(f"\n## old against new, {name}: {len(O)} x {len(N)} runs")
    for what, k in dict(all=lambda r: r["names"], rows=lambda r: r["rows"], text=lambda r: r["text"]).items():
        for m in (1, 2, 3):
            none = lambda R, f: comb(sum(not f(r) for r in R), m) / comb(len(R), m); a = 1 - none(O, lambda r: V in k(r)); b = none(N, lambda r: V in k(r)); c = none(N, lambda r: bool(k(r))); print(f"  {what}, {m} per side: right {a * b:.4f}, strictly right {a * c:.4f}")


if __name__ == "__main__":
    X = {s: [one(f) for f in sorted(glob.glob(f"{ROOT}/{s}/seed-*/check.json"), key=lambda f: int(re.search(r"seed-(\d+)", f)[1]))] for s in sorted(os.listdir(ROOT)) if os.path.isdir(f"{ROOT}/{s}")}
    for s, R in X.items(): R and show(s, R)
    C = [r for s in ("c1", "c2", "c3", "c4") for r in X.get(s, [])]
    if C: k = sum(r["wrong"] for r in C); print(f"\n## clean: {k} of {len(C)} accused, not checked {sum(not r['judged'] for r in C)}, upper 95% limit {upper(k, len(C)):.4f}"); [print("  ", r["seed"], r["bad"], r["tests"]) for r in C if r["wrong"]]
    D = X.get("d1", []) + X.get("d2", [])
    if D: c = sum(V in r["names"] for r in D); print(f"\n## 0.35.0, both models: named {c} of {len(D)}, lower limit {lower(c, len(D)):.3f}; by rows {sum(V in r['rows'] for r in D)}, by text {sum(V in r['text'] for r in D)}")
    if X.get("d1") and X.get("c2"): versus("Qwen3-0.6B", X["d1"], X["c2"])
    if X.get("d2") and X.get("c4"): versus("Qwen3-8B", X["d2"], X["c4"])
