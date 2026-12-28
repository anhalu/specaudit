#!/usr/bin/env python3
"""Verdicts of the upgrade replay from saved files only: upgrade_score.py DATA OUT. DATA/<server>/ holds check-810?/, script-?/, repaired-?/, times.csv, state.json. Rules: results/upgrade-replay/PLAN.md, section 3.
Writes OUT/verdicts.csv, OUT/compare/*.md, OUT/questions.csv and OUT/SHA256SUMS (of these and of every check.json and script file). It knows nothing of the truth table.
Plan section 7 (added before any verdict was computed): the form "hidden" on the Dynamo servers (DATA/<server>-hidden/hidden-?/) and judged.csv, the pairs of endpoint and field that each program judged, all on the script's 14 fields."""
import csv, glob, hashlib, json, os, re, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); DATA, OUT = sys.argv[1:3]; os.makedirs(OUT + "/compare", exist_ok=True)
STEPS = [("V33", "V34"), ("V34", "V35"), ("V35", "V36"), ("D33", "D34"), ("D34", "D35"), ("D35", "D36"), ("S0", "S1"), ("Y6", "Y7"), ("Y7", "Y8")]
SEEDS, RUNS = (8101, 8102, 8103), ("1", "2", "3"); DECISION = {0: "pass", 1: "stop", 2: "no decision", 3: "no decision"}; WORD = {0: "nothing new", 1: "new problem", 2: "cannot compare", 3: "unclear"}
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); used = []


# apply and key: plain-script-rules-2026-12-27/rules.py, unchanged
def name(p): return p.split(" gives")[0].split(" forces")[0] if p.startswith(("+100", "one-token")) else p
def key(r): return r["endpoint"], r["mode"], r["field"], name(r["probe"])
def apply(L, rule):
    if rule in ("rule 1", "both"): L = [l for l in L if not l["empty_mostly"]]
    if rule in ("rule 2", "both"): S = [{l["key"] for l in L if l["run"] == r} for r in RUNS]; L = [l for l in L if all(l["key"] in s for s in S)]
    return L


def folder(s, more=""):
    """the start whose runs count: the second one if the first failed"""
    for d in (f"{DATA}/{s}{more}", f"{DATA}/{s}{more}-start2"):
        if os.path.exists(d + "/state.json") and json.load(open(d + "/state.json"))["ok"]: return d


def failing(s, forms):
    """questions of the script that fail on the server s with both rules, or None without three finished runs"""
    d = folder(s, "-hidden" if forms == ("hidden",) else ""); L = []
    if not d: return None
    for r in RUNS:
        for f in forms:
            p = f"{d}/{f}-{r}/plain.json"
            if not os.path.exists(p): return None
            used.append(p)
            for x in json.load(open(p))["rows"]:
                if x["verdict"] == "WRONG": T = [t for a in x["answers"] or [] for t in a]; L.append(dict(run=r, key=key(x), empty_mostly=bool(T) and sum(not t.strip() for t in T) > len(T) / 2, note=x["note"]))
    return {l["key"]: l["note"] for l in apply(L, "both")}


def judged(s, form):
    """{(endpoint, field)} that got a verdict in every one of the three runs; form: check, frozen, repaired (frozen or repaired), hidden"""
    d = folder(s, "-hidden" if form == "hidden" else ""); S = []
    if not d: return set()
    for c, n in zip(SEEDS, RUNS):
        v = set()
        if form == "check":
            j = json.load(open(f"{d}/check-{c}/check.json")); one = lambda x: {"min_tokens": "min_tokens+logit_bias+stop_token_ids", "all values": "all defaults", "all": "all defaults", "all sets": "all defaults"}.get(x, x)
            for g in j["groups"] or []:
                if g["state"] in ("right", "wrong"): v |= {(g["endpoint"], one(x)) for x in g["value"].split(" and ")}
            for t in j["text"]["tests"] or []:
                m = re.match(r"(chat|completions|responses|batch), (.+) left out$", t["test"]) or re.match(r"(chat|completions|responses|batch) against \w+, (.+) written out$", t["test"])
                if m: v.add((m[1], one(m[2])))
        else:
            for f in dict(frozen=("script",), repaired=("script", "repaired"), hidden=("hidden",))[form]: v |= {(x["endpoint"], x["field"]) for x in json.load(open(f"{d}/{f}-{n}/plain.json"))["rows"] if x["verdict"] != "cannot tell"}
        S.append(v & basis(s))
    return set.intersection(*S)


FIELDS = ("temperature", "top_p", "top_k", "min_p", "all defaults", "presence_penalty", "frequency_penalty", "repetition_penalty", "logit_bias", "allowed_token_ids", "min_tokens+logit_bias+stop_token_ids", "bad_words", "seed", "n")
def basis(s):
    """14 fields at every endpoint that the script found on this server"""
    return {(e, f) for e in {x["endpoint"] for x in json.load(open(f"{folder(s)}/script-1/plain.json"))["rows"]} for f in FIELDS}


def minutes(a, b, kinds):
    t = 0
    for s in (a, b):
        d = folder(s, "-hidden" if kinds == ("hidden",) else "")
        if not d: return ""
        t += sum(float(r["seconds"]) for r in csv.DictReader(open(d + "/times.csv")) if r["kind"] in kinds)
    return f"{t / 60:.1f}"


rows, Q = [], []
for way in ("step", "rollback"):
    for a, b in STEPS:
        old, new = (a, b) if way == "step" else (b, a); d = [folder(old), folder(new)]; n = f"{way}-{old}-{new}"
        if all(d):
            F = [[f"{x}/check-{s}/check.json" for s in SEEDS] for x in d]
            if all(os.path.exists(f) for x in F for f in x):
                used += F[0] + F[1]; r = subprocess.run([sys.executable, H + "/../kit/earlier/second-version-1.3.2/compare.py", "--old", *F[0], "--new", *F[1], "--out", f"{OUT}/compare/{n}.md"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); rc = r.returncode
                P = open(f"{OUT}/compare/{n}.md").read() if os.path.exists(f"{OUT}/compare/{n}.md") else r.stdout; first = P.strip().splitlines()[0].lstrip("# "); part = P.split("## Known, unchanged")
                known = "; ".join(l.split("**")[1] for l in (part[1].split("\n## ")[0].splitlines() if len(part) > 1 else []) if l.startswith("- **"))
            else: rc, first, known = 2, "a check is missing", ""
        else: rc, first, known = 2, "not run: " + ", ".join(s for s, x in ((old, d[0]), (new, d[1])) if not x), ""
        row = dict(way=way, old=old, new=new, compare=WORD.get(rc, f"exit {rc}"), compare_decision=DECISION.get(rc, "no decision"), compare_first_line=first, known_unchanged=known, compare_minutes=minutes(a, b, ("check",)))
        J = lambda form: f"{len(judged(old, form) & judged(new, form))} of {len(basis(old) & basis(new))}" if all(d) else ""; row["compare_judged"] = J("check")
        for form, kinds in (("frozen", ("script",)), ("repaired", ("script", "repaired")), ("hidden", ("hidden",))):
            if form == "hidden" and old[0] != "Y": row.update(hidden_decision="", hidden_new="", hidden_both="", hidden_minutes="", hidden_judged=""); continue
            x, y = failing(old, kinds), failing(new, kinds)
            if x is None or y is None: row[form + "_decision"], row[form + "_new"], row[form + "_both"] = "no decision", "", ""
            else:
                only = sorted(set(y) - set(x)); row[form + "_decision"] = "stop" if only else "pass"; row[form + "_new"], row[form + "_both"] = len(only), len(set(y) & set(x)); Q += [[way, old, new, form, *k, y[k]] for k in only]
            row[form + "_minutes"] = minutes(a, b, kinds); row[form + "_judged"] = J(form) if x is not None and y is not None else ""
        rows.append(row)
with open(OUT + "/verdicts.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
with open(OUT + "/questions.csv", "w", newline="") as f: w = csv.writer(f); w.writerow("way old new form endpoint mode field question note".split()); w.writerows(Q)
with open(OUT + "/judged.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow("server pairs check frozen repaired hidden not_judged_by_check not_judged_by_better_script_form".split())
    for s in dict.fromkeys(x for st in STEPS for x in st):
        if folder(s): b = basis(s); j = {k: judged(s, k) for k in ("check", "frozen", "repaired")}; h = judged(s, "hidden") if s[0] == "Y" and folder(s, "-hidden") else None; w.writerow([s, len(b), *(len(x) for x in j.values()), "" if h is None else len(h), *("; ".join(" ".join(k) for k in sorted(b - x)) for x in (j["check"], max(j["frozen"], j["repaired"], h or set(), key=len)))])
with open(OUT + "/SHA256SUMS", "w") as f:
    for p in [OUT + "/verdicts.csv", OUT + "/questions.csv", OUT + "/judged.csv", *sorted(glob.glob(OUT + "/compare/*.md"))]: f.write(f"{sha(p)}  {os.path.relpath(p, OUT)}\n")
    for p in sorted(set(used)): f.write(f"{sha(p)}  data/{os.path.relpath(p, DATA)}\n")
for r in rows: print(r["way"], r["old"], r["new"], "|", r["compare"], "|", r["compare_first_line"][:90], "| known:", r["known_unchanged"], "| frozen", r["frozen_decision"], r["frozen_new"], "| repaired", r["repaired_decision"], r["repaired_new"], "| hidden", r["hidden_decision"], r["hidden_new"], "| judged", r["compare_judged"], "/", r["repaired_judged"], "/", r["hidden_judged"], "|", r["compare_minutes"], r["repaired_minutes"])
