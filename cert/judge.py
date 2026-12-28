"""Verdicts for every arm from the RESULT lines. python judge.py CAL.log[,CAL2.log] TEST.log ...
table arms: the verdict printed by the run (exact rule, no calibration). real arms: a trusted copy scores each token; a setting alarms when it is worse than clean builds of the same engine and mode.
Two versions of the real arm: 'mean' = the averaging rule of Token-DiFR; 'full' = also a single far-off token, broken length/stop rules and seeds that do not repeat (stronger than published)."""
import json, math, os, sys, statistics as st
from collections import defaultdict
def load(fs): return [json.loads(l[l.index("RESULT ") + 7:]) for f in fs for l in open(f, errors="ignore") if "RESULT {" in l]


FAR = os.environ.get("JUDGE_FAR", "setting")      # largest clean distance taken within the setting, or over all settings of the run
def soft_alarms(d, cal, key="soft"):
    A = []; F = []
    for s, (g, x, z, hit, n) in d[key].items():
        C = [c[key][s] for c in cal if s in c.get(key, {})]
        if not C: continue
        for i, nm in ((0, "greedy margin"), (1, "outside set")):
            b = (g, x)[i]
            if b[3] < 20: continue
            mu = st.mean(c[i][0] for c in C); se = math.sqrt(b[1] ** 2 + st.mean(c[i][1] ** 2 for c in C) + (st.pvariance([c[i][0] for c in C]) if len(C) > 1 else 0)) + 1e-6
            if (b[0] - mu) / se > 4 and b[0] > 1.2 * mu: A.append((round((b[0] - mu) / se, 1), s, nm))
            top = max(c[i][2] for c in C) if FAR == "setting" else max(y[i][2] for c in cal for y in c[key].values())
            if b[2] > 1.5 * top + .25: F.append((round(b[2], 2), s, "one far-off token: " + nm))
        if abs(z - st.mean(c[2] for c in C)) > 5.5: A.append((round(z, 1), s, "surprise"))
        if hit > max(c[3] for c in C): F.append((hit, s, "length/stop"))
    if key == "soft" and d["twins"][1] and d["twins"][0] / d["twins"][1] > max(c["twins"][0] / max(1, c["twins"][1]) for c in cal) + .1: F.append((d["twins"][0], "all", "seeds"))
    return A, F


def main(cal, tests):
    C = defaultdict(list); R = defaultdict(dict)
    for d in load(cal):
        if d["build"] == "clean" and "soft" in d: C[d["mode"], d["arm"]].append(d)
    for d in load(tests):
        k = (d["build"], d["mode"], d["seed"])
        if d.get("error"): R[k]["start " + d["model"]] = ("ERR " if any(w in str(d.get("tail")) for w in ("memory", "Memory")) else "CRASH ") + d["error"]; continue
        dead = not d["alive"] or sum(v for a, v in d["http_bad"].items() if a.isdigit() and int(a) >= 500) > 0
        if d["model"] == "table": R[k]["table/" + d["arm"]] = ("CRASH " if dead else "") + d["verdict"] + (f" @{d['first_t']}s" if d.get("first_t") is not None else "") + " " + (",".join(d["kinds"]) or ",".join(str(x[2]) for x in d["dist_fail"][:1]))
        else:
            c = [x for x in C[d["mode"], d["arm"]] if not (d["build"] == "clean" and x["seed"] == d["seed"])]
            if not c: continue
            A, F = soft_alarms(d, c); w = "CRASH " if dead else ""
            R[k][f"real/{d['arm']} mean"] = w + ("FAIL " + str(max(A)) if A else "PASS"); R[k][f"real/{d['arm']} full"] = w + ("FAIL " + str(max(A + F, key=lambda t: t[0])) if A or F else "PASS")
            if "soft990" in d and all("soft990" in x for x in c): a, _ = soft_alarms(d, c, "soft990"); R[k]["real/ordinary990"] = w + ("FAIL" if a else "PASS")
    cols = ["table/random", "table/ordinary", "real/random mean", "real/random full", "real/ordinary mean", "real/ordinary full", "real/ordinary990"]
    for k in sorted(R): print("|".join(map(str, k)), *[f"\n    {c}: {R[k].get(c, '-')[:110]}" for c in cols])
    summary(R, cols)


def bad(v): return "FAIL" in v or "CRASH" in v
def summary(R, cols):
    """Preset rule: a build is caught in a mode when at least 2 of 3 starts fail (half rounded up when fewer ran); caught when any mode is. A crash in any arm of a start counts for every column. JUDGE_CLEAN = clean builds, known only after the key is opened (development sets: open)."""
    clean = set(filter(None, os.environ.get("JUDGE_CLEAN", "").split(","))) | {"clean"}; V = defaultdict(lambda: defaultdict(list)); miss = []
    for (b, m, s), r in R.items():
        crash = any("CRASH" in str(v) for v in r.values())
        for c in cols:
            if c in r: V[b, m][c].append(crash or bad(r[c]))
            elif crash: V[b, m][c].append(True)
            else: miss.append((b, m, s, c))
    T = {}
    for b in sorted({k[0] for k in V}): T[b] = {c: "".join(m[0] for m in sorted(m for x, m in V if x == b) if (v := V[b, m].get(c)) and 3 * sum(v) >= 2 * len(v)) for c in cols}
    print("\nBUILD TABLE (d default, n n-gram: mode in which the build is caught)"); print("build".ljust(8), *[c.replace("ordinary", "ord").replace("random", "rnd").rjust(16) for c in cols])
    for b in T: print((b + ("*" if b in clean else "")).ljust(8), *[(T[b][c] or ".").rjust(16) for c in cols])
    F = [b for b in T if b not in clean]; C = [b for b in T if b in clean]
    print("caught".ljust(8), *[f"{sum(bool(T[b][c]) for b in F)}/{len(F)}".rjust(16) for c in cols]); print("alarms".ljust(8), *[f"{sum(bool(T[b][c]) for b in C)}/{len(C)}".rjust(16) for c in cols])
    if miss: print("missing:", len(miss), miss[:12])


if __name__ == "__main__": main(sys.argv[1].split(","), sys.argv[2:])
