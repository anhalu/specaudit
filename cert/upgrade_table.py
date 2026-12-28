#!/usr/bin/env python3
"""The table of the upgrade replay: upgrade_table.py VERDICTS_DIR TRUTH_CSV OUT_CSV. Verdicts were frozen before the truth was opened. Right = stop on a "stop" step, pass on the others; no decision is never right (plan, section 4)."""
import csv, hashlib, sys
V, T, O = sys.argv[1:]; assert hashlib.sha256(open(T, "rb").read()).hexdigest() == "780e483c887b87a4e0c231cf8b96e7aeae176685357cd36fbdb2e3da221b8d20"
truth = {}
for r in csv.DictReader(open(T)):
    a, b = r["step"].split("-"); x = truth.setdefault((a, b), dict(decision=r["decision"], new=[], both=[]))
    if r["counted"] == "yes" and r["visible_with_small_model"] == "yes" and r["judged_in_plan"] == "yes": {"newly broken": x["new"], "broken on both sides": x["both"]}.get(r["status"], []).append(r["row"])
rows = []
for v in csv.DictReader(open(V + "/verdicts.csv")):
    t = truth[v["old"], v["new"]]; right = "stop" if t["decision"] == "stop" else "pass"
    mark = lambda d: "" if not d else "no decision" if d == "no decision" else "right" if d == right else "false stop" if d == "stop" else "miss"
    rows.append(dict(way=v["way"], old=v["old"], new=v["new"], right=right, newly_broken=" ".join(t["new"]), broken_on_both=" ".join(t["both"]), compare=v["compare_decision"], compare_mark=mark(v["compare_decision"]), compare_says=v["compare_first_line"], compare_known=v["known_unchanged"], compare_judged=v["compare_judged"], compare_minutes=v["compare_minutes"],
        **{k: x for f in ("frozen", "repaired", "hidden") for k, x in ((f, v[f + "_decision"]), (f + "_mark", mark(v[f + "_decision"])), (f + "_judged", v[f + "_judged"]), (f + "_minutes", v[f + "_minutes"]))}))
with open(O, "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r["way"], r["old"], r["new"], "| right:", r["right"], r["newly_broken"], "| both:", r["broken_on_both"], "|", *(f"{k} {r[k]} ({r[k + '_mark']}) {r[k + '_judged']} {r[k + '_minutes']} min |" for k in ("compare", "frozen", "repaired", "hidden") if r[k]))
for way in ("step", "rollback"):
    R = [r for r in rows if r["way"] == way]
    for k in ("compare", "frozen", "repaired", "hidden"): m = [r[k + "_mark"] for r in R if r[k]]; print(way, k, "right", m.count("right"), "of", len(m), {x: m.count(x) for x in ("false stop", "miss", "no decision")}, "stops caught", sum(r[k + "_mark"] == "right" and r["right"] == "stop" for r in R if r[k]), "of", sum(r["right"] == "stop" for r in R if r[k]), "minutes", round(sum(float(r[k + "_minutes"]) for r in R if r[k]), 1))
