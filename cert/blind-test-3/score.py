#!/usr/bin/env python3
"""Verdicts of blind set 5, by the rules of docs/experiments/B5_JUDGE_PLAN.md: score.py OUTFILE LABEL=FOLDER ...    Writes OUTFILE (csv) and prints only how many labels were read. FOLDER holds LABEL/check.json, plainprobe-SEED.json, repaired-SEED.json. LABEL=FOLDER#C: part C, FOLDER holds steps.jsonl.
The plain script's rules are apply() of rules.py, unchanged."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules
SEEDS = {"1": "5216", "2": "5768", "3": "2684"}


def J(f):
    try: return json.load(open(f))
    except (OSError, ValueError): return None


def plain(d):
    """failing lines as rules.py wants them, and the runs that have no result"""
    L, no = [], set()
    for run, s in SEEDS.items():
        for p in ("plainprobe", "repaired"):
            x = J(f"{d}/{p}-{s}.json")
            if x is None: no.add(run); continue
            for r in x["rows"]:
                if r["verdict"] != "WRONG": continue
                T = [t for a in r["answers"] or [] for t in a]
                L.append(dict(run=run, key=rules.key(r), empty_mostly=sum(not t.strip() for t in T) > len(T) / 2 if T else False, note=r["note"]))
    return L, no


def verdicts(l, d):
    x = J(f"{d}/{l}/check.json"); say = lambda none, wrong: "no verdict" if none else "accused" if wrong else "not accused"
    yield "check 1.3.2", say(x is None or not (x["judged"] or x["wrong"]), x and x["wrong"]), "; ".join(f"{y['value']} [{y['by']}]" for y in x["findings"]) if x else ""
    L, no = plain(d); q = lambda K: "; ".join(sorted({" ".join(k["key"]) for k in K}))
    one = rules.apply([k for k in L if k["run"] == "1"], "none"); yield "plain script, one run", say("1" in no, one), q(one)
    three = rules.apply(L, "both"); yield "plain script, three runs, two rules", say(no, three), q(three)


def verdict_c(l, d):
    """part C, by the exit code: 1 accused, 0 not accused, anything else no verdict; the last start counts"""
    try: X = [json.loads(x) for x in open(d + "/steps.jsonl")]
    except OSError: X = []
    rc = X[-1]["rc"] if X else 2; yield "check 1.4", {0: "not accused", 1: "accused"}.get(rc, "no verdict"), ""


def main(out, *pairs):
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["label", "way", "verdict", "what"])
        for p in sorted(pairs):
            l, d = p.split("=", 1); [w.writerow([l, *v]) for v in (verdict_c if d.endswith("#C") else verdicts)(l, d.removesuffix("#C"))]
    print(f"{len(pairs)} labels read")


if __name__ == "__main__": main(*sys.argv[1:])
