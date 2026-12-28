#!/usr/bin/env python3
"""The verdict of every way on every label, from the files of one or more shards: score.py FOLDER ... Prints one line for each label and way, writes verdicts.csv into the first folder. The rules are in docs/experiments/E2_RUN_PLAN.md.
The plain script: as published (raw: any WRONG in run 1), and repaired with its own filters: judged(), relies(), key() are those of plain-probe-2026-12-26/self_filter.py (rules R1 and R2), without the faulty "-100" probe."""
import csv, glob, json, os, re, sys
RUNS = os.environ.get("E2_PLAIN", "1 2 3").split(); BAN = "-100 removes a word"; SAME = "same seed, same answer"
EQUAL = ("0 repeated gives one answer", "extreme value equals temperature 0", "left out equals declared default sent", "all left out equals", "4 equal answers with top_k 1")


def name(p): return p.split(" gives")[0].split(" forces")[0] if p.startswith(("+100", "one-token")) else p


def relies(r):
    if r["probe"].startswith(EQUAL): return True
    m = re.match(r"(\d+) of (\d+) answers not changed", r["note"]); return bool(m) and int(m[1]) <= int(m[2]) // 2


def judged(rows, gate):
    fail = {(g["endpoint"], g["mode"]) for g in gate if g["probe"] == SAME and g["verdict"] == "WRONG"}; out = []
    for r in rows:
        if r["verdict"] != "WRONG" or r["probe"].startswith(BAN): continue
        T = [t for a in r["answers"] or [] for t in a]; empty = T and sum(not t.strip() for t in T) > len(T) / 2
        if r["probe"] != SAME and not empty and not ((r["endpoint"], r["mode"]) in fail and relies(r)): out.append(r)
    return out


def key(r): return r["endpoint"], r["mode"], r["field"], name(r["probe"])


def J(f):
    try: return json.load(open(f))
    except (OSError, ValueError): return None


def way(d, w):
    """(seconds, exit codes) of a way, from ways.jsonl."""
    try: X = [json.loads(l) for l in open(d + "/ways.jsonl")]
    except OSError: return None, []
    X = [x for x in X if x["way"] == w]; return round(sum(x["seconds"] for x in X), 1) if X else None, [x["rc"] for x in X]


def main(*folders):
    R = []; put = lambda l, g, w, v, s, what: R.append(dict(label=l, group=g, way=w, verdict={True: "accused", False: "not accused", None: "not judged"}[v], seconds=s, what=(what or "")[:300]))
    for f in folders:
        for d in sorted(glob.glob(f + "/main-*/*/*/")):
            l, g = d.rstrip("/").split("/")[-1], d.rstrip("/").split("/")[-2]; x = J(f"{d}{l}/check.json"); s, rc = way(d, "check"); put(l, g, "1.3.2", None if x is None or not x["judged"] and not x["wrong"] else x["wrong"], s, "; ".join(y["value"] + " [" + y["by"] + "]" for y in x["findings"]) if x else "no file")
            if x: [put(l, g, "1.3.2, " + e + " alone", None if x["evidence"][e] == "not judged" else x["evidence"][e] == "wrong", None, "") for e in ("text", "rows", "draws")]
        for d in sorted(glob.glob(f + "/main-*/*/*/")):
            l, g = d.rstrip("/").split("/")[-1], d.rstrip("/").split("/")[-2]
            if l == "none": continue
            A = [J(f"{d}plainprobe-{i}.json") for i in RUNS]; B = [J(f"{d}repaired-{i}.json") for i in RUNS]; s = lambda X: round(sum(x["seconds"] for x in X if x), 1)
            if A[0]: W = [r for r in A[0]["rows"] if r["verdict"] == "WRONG"]; put(l, g, "plain script, as written, one run", bool(W), s(A[:1]), "; ".join(sorted({f"{r['endpoint']} {r['field']}" for r in W})))
            if any(A): V = None if None in A or None in B else [judged(a["rows"], a["rows"]) + judged(b["rows"], a["rows"]) for a, b in zip(A, B)]; al = set.intersection(*({key(r) for r in v} for v in V)) if V else set(); put(l, g, "plain script, repaired, own filter, three runs", None if V is None else bool(al), s(A + B), "; ".join(sorted({f"{k[0]} {k[2]}" for k in al})))
        for d in sorted(glob.glob(f + "/after-*/*/*/")):
            l, g = d.rstrip("/").split("/")[-1], d.rstrip("/").split("/")[-2]; c, k, o = J(d + "count.json"), J(d + "mask.json"), J(d + "log/log.json"); C = c and c["accused"]
            K = None if not k or k["margin"] > 1 or not k["readings"]["rows"]["rows"] else bool(k["readings"]["rows"]["wrong"] or k["readings"]["values"]["wrong"]); say = "; ".join(x["group"] for n in ("rows", "values") for x in k["readings"][n]["wrong"][:3]) if k else "no file"
            put(l, g, "after the filters, counts", C, way(d, "count")[0], "; ".join(x["group"] + ": " + x["seen"] for x in c["wrong"][:3]) if c else "no file"); put(l, g, "after the filters, kept tokens", K, way(d, "kept")[0], say)
            put(l, g, "after the filters, either", None if C is None and K is None else bool(C or K), None, ""); put(l, g, "server's log", None if not o or not o["compared"] else bool(o["disagree"]), way(d, "log")[0], "; ".join(sorted({f"{x['endpoint']} {x['field']}" for x in o["disagree"]})) if o else "no file")
        for d in sorted(glob.glob(f + "/main-*/*/*/")):
            l, g = d.rstrip("/").split("/")[-1], d.rstrip("/").split("/")[-2]
            if os.path.exists(d + "process.txt"): t = open(d + "process.txt").read(); m = re.search(r"label .*: (WRONG|nothing wrong), \d+ requests", t); put(l, g, "test in the process", None if not m else m[1] == "WRONG", way(d, "process")[0], "; ".join(re.findall(r"^  (\w+.*?: \w+) wrong in", t, re.M)) if m else t[-100:])
            y = J(d + "direct.json"); put(l, g, "direct call of the sampler", y and y["accused"], way(d, "direct")[0], "; ".join([f"{b['batch']} {b['client']}" for b in y["bad"]] + y["hard"]) if y else "no file")
        for x in glob.glob(f + "/oldnew-*.json"):
            for y in J(x) or []: put(y["label"], "", "old build against new", y["accused"], y["seconds"], "; ".join(str(c["cell"]) for c in (y["sampled"] + y["repeating"])[:4]) if y["accused"] else "")
    with open(folders[0] + "/verdicts.csv", "w", newline="") as f: w = csv.DictWriter(f, ["label", "group", "way", "verdict", "seconds", "what"]); w.writeheader(); w.writerows(sorted(R, key=lambda r: (r["label"], r["way"])))
    for r in sorted(R, key=lambda r: (r["way"], r["label"])): print("VERDICT " + " | ".join(str(r[k]) for k in ("way", "label", "verdict", "seconds", "what")))


if __name__ == "__main__": main(*sys.argv[1:])
