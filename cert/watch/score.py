#!/usr/bin/env python3
"""Verdicts of the build watch from saved files only: score.py DATA OUT [smoke]. DATA holds the folders <v|d><MMDD>/ of the runs. Rules: results/build-watch/PLAN.md.
OUT/verdicts.csv: one line a build and server (also those that did not start); OUT/accusations.csv: one line an accusation, still without an outcome; OUT/compare/*.md; OUT/SHA256SUMS. It reads nothing about the builds but builds.csv."""
import csv, glob, hashlib, json, os, re, subprocess, sys
sys.path.insert(0, "kit/earlier/second-version-1.3.2"); import compare
DATA, OUT = sys.argv[1:3]; SMOKE = sys.argv[3:] == ["smoke"]; SEEDS = (8199,) if SMOKE else (8101, 8102, 8103); os.makedirs(OUT + "/compare", exist_ok=True); used = []
WORD = {0: "nothing new", 1: "NEW PROBLEM", 2: "cannot compare", 3: "unclear"}; BASELINE = {("dynamo", "2026-12-11")}
B = [r for r in csv.DictReader(open("results/build-watch/builds.csv"))]; V, A, before, digest = [], [], {}, {}
for b in sorted(B, key=lambda r: (r["project"], r["day"])):
    p, day = b["project"], b["day"]; same = digest.get(p) == b["digest"]; digest[p] = b["digest"]
    for s in ("V", "D") if p == "vllm" else ("Y",):
        F = sorted(glob.glob(f"{DATA}/{'trial/' if SMOKE else ''}{p[0]}{day[5:7]}{day[8:]}/{s}*")); L = dict(project=p, day=day, tag=b["tag"], server=s, counted="no, day before only" if (p, day) in BASELINE else "PAST" if day <= "2026-12-26" else "COMING"); V.append(L)
        if not F: L["state"] = "same build as before, not run" if same else "no run yet"; continue
        S = {f: json.load(open(f + "/state.json")) for f in F if os.path.exists(f + "/state.json")}; ok = [f for f in F if S.get(f, {}).get("ok")]; failed = [f"{os.path.basename(f)}: {S.get(f, {}).get('why', 'no end')}" for f in F if f not in ok]; L["failed starts"] = "; ".join(failed)
        if not ok: L["state"] = "NOT RUN" if F[-1] in S else "no end yet"; continue
        d = ok[-1]; L["state"] = "run"; L["graphs"] = ("piecewise" if d.endswith("-start2") else "default") if s == "D" else ""; pk = json.load(open(d + "/packages.json"))["packages"]; L["engine"] = pk.get("vllm", ""); L["dynamo"] = pk.get("ai-dynamo", "")
        t = [r for r in csv.DictReader(open(d + "/times.csv")) if r["kind"] == "check"]; exits = [int(r["exit"]) for r in t]; L["exits"] = " ".join(map(str, exits)); L["minutes"] = f"{sum(float(r['seconds']) for r in t) / 60:.1f}"; L["began"] = t[0]["began"]
        P = [f"{d}/check-{x}/check.json" for x in SEEDS]; used += P; R = [compare.load(f) for f in P]; L["first check"] = "WRONG" if exits[0] == 1 else "not accused"; L["any check"] = "WRONG" if 1 in exits else "not accused"
        J = {(e, n) for r in R for u in r["units"].values() for e in u["judged"] for n in u["names"]}; L["judged"] = len(J); found = {}
        for i, r in enumerate(R):
            for (kind, _), u in r["units"].items():
                if u["shown"] and exits[i] == 1:
                    for e in sorted(u["where"]) or ["all"]: found.setdefault((" and ".join(sorted(u["names"])), e), []).append((i + 1, kind, u["line"]))
        for (n, e), x in sorted(found.items()): A.append(dict(project=p, day=day, server=s, by="check", value=n, endpoint=e, runs=" ".join(sorted({str(y[0]) for y in x})), evidence=" ".join(sorted({y[1] for y in x})), line=x[0][2]))
        q = before.get((p, s))
        if q and not SMOKE:
            c = subprocess.run([sys.executable, "kit/earlier/second-version-1.3.2/compare.py", "--old", *q[0], "--new", *P, "--out", f"{OUT}/compare/{p}-{s}-{q[1]}-{day}.md"], capture_output=True, text=True); L["against"] = q[1] + (f" ({q[2]} graphs)" if q[2] != L["graphs"] else ""); L["compare"] = WORD.get(c.returncode, f"exit {c.returncode}"); page = open(f"{OUT}/compare/{p}-{s}-{q[1]}-{day}.md").read()
            if c.returncode == 1:
                for x in re.findall(r"^- (.+)$", page.split("## New problem")[1].split("\n## ")[0], re.M): m = re.match(r"\*\*(.+?)\*\*", x); A.append(dict(project=p, day=day, server=s, by="compare", value=m[1] if m else "", endpoint="", runs="", evidence="", line=x[:400]))
        before[p, s] = (P, day, L["graphs"])
def table(f, rows, head):
    with open(f"{OUT}/{f}", "w") as o: w = csv.DictWriter(o, head, lineterminator="\n", restval=""); w.writeheader(); w.writerows(rows)
table("verdicts.csv", V, ["project", "day", "tag", "server", "counted", "state", "graphs", "failed starts", "engine", "dynamo", "began", "exits", "first check", "any check", "judged", "minutes", "against", "compare"]); table("accusations.csv", A, ["project", "day", "server", "by", "value", "endpoint", "runs", "evidence", "line"])
with open(OUT + "/SHA256SUMS", "w") as o:
    for f in used: o.write(f"{hashlib.sha256(open(f, 'rb').read()).hexdigest()}  {os.path.relpath(f, DATA)}\n")
for p in ("vllm", "dynamo"):
    W = [v for v in V if v["project"] == p and v["counted"] in ("PAST", "COMING")]; r = [v for v in W if v["state"] == "run"]; print(f"{p}: {len(W)} servers, {len(r)} run, {sum(v['state'] == 'NOT RUN' for v in W)} not started; first check accuses {sum(v['first check'] == 'WRONG' for v in r)}, any of three {sum(v['any check'] == 'WRONG' for v in r)}; compare: new problem {sum(v.get('compare') == 'NEW PROBLEM' for v in r)}, unclear {sum(v.get('compare') == 'unclear' for v in r)}, nothing new {sum(v.get('compare') == 'nothing new' for v in r)}")
for a in A: print(a["project"], a["day"], a["server"], a["by"], "|", a["value"], "|", a["endpoint"], "|", a["runs"], a["evidence"])
