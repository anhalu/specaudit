#!/usr/bin/env python3
"""score.py: counts and per-defect table from raw/<frozen|repaired>/<label>/plain-<seed>.json. Rules: PLAN.md, README.md.
raw   accused = at least one WRONG row.
net   = WRONG rows left after discarding every probe (alone/together, field, probe name; any endpoint) that also accuses a
        known-correct server OF THE SAME GROUP in any seed.   net-all = the same with the correct servers of ALL groups.
fixed = the probe "-100 removes a word" removed everywhere (bug of the probe, not of the server).
repaired = rows of the frozen script plus rows of repaired.py.   Writes summary.csv and defects.csv."""
import collections, csv, glob, json, os
H = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(dict); T = {}; Q = {}
for f in glob.glob(H + "/raw/*/*/plain-?.json"):
    p, l, s = f.split("/")[-3], f.split("/")[-2], int(f[-6]); x = json.load(open(f)); T[p, l, s] = x["seconds"]; Q[p, l, s] = x["requests"]
    R[p, l][s] = [(r["mode"], r["field"], r["probe"].split(" gives")[0].split(" forces")[0], r["endpoint"]) for r in x["rows"] if r["verdict"] == "WRONG"]
G = {"before 1": ("1M 1U 1V 1W", "1- 1K"), "before 2 (drafter)": ("2X", "2- 2N"), "before 3 (Rust)": ("3Q", "3- 3Z"), "inside 1": ("1A 1B 1D 1E 1F 1H 1I 1J", "1C 1G"),
     "inside 2": ("2A 2B 2D 2F 2G 2H 2I 2J", "2C 2E"), "round 3 plain": ("BE HQ QB QQ RZ DM BG CE CL EP FI GF MI NG OM ZA", "MO UI WR"),
     "round 3 drafter": ("CB MM AE FS", "VI"), "0.35.0 8B Rust": ("0.35.0", "newest"), "0.35.0 0.6B": ("0.35.0-0.6B", "1- 1K")}
SETS = {"six real defects": ["before 1", "before 2 (drafter)", "before 3 (Rust)"], "16 faults inside": ["inside 1", "inside 2"], "blind round 3": ["round 3 plain", "round 3 drafter"], "0.35.0": ["0.35.0 8B Rust", "0.35.0 0.6B"]}
OURS = {"1M": "text+rows", "1U": "text+rows", "1V": "text+rows", "1W": "text+rows", "2X": "rows", "3Q": "text+rows", "1A": "text+draws", "1B": "text+rows", "1D": "", "1E": "text+rows+draws", "1F": "text+rows+draws",
        "1H": "text+rows", "1I": "text+rows", "1J": "text+rows", "2A": "", "2B": "text+rows", "2D": "text+rows", "2F": "draws", "2G": "text+rows+draws", "2H": "text+draws", "2I": "rows+draws", "2J": "text+rows",
        "DM": "", "AE": "", "FS": "", "BG": "text", "BE": "rows+draws", "RZ": "rows+draws", **{l: "rows" for l in "FI HQ MM NG ZA".split()}, **{l: "text+rows" for l in "QB QQ CE CL EP GF MI OM CB".split()},
        "0.35.0": "yes (other runs)", "0.35.0-0.6B": "yes (other runs)"}
WHAT = json.load(open(H + "/defects.json"))
BAN = "-100 removes a word"
ALLC = sorted({c for _, C in G.values() for c in C.split()})
def rows(l, s, how, fixed):
    a = R.get(("frozen", l), {}).get(s); b = R.get(("repaired", l), {}).get(s)
    r = a if how == "frozen" else (None if b is None else (a or []) + b)
    return None if r is None else [y for y in r if not (fixed and y[2] == BAN)]
def bad(C, how, fixed): return {y[:3] for c in C for s in (1, 2, 3) for y in rows(c, s, how, fixed) or []}
def keep(l, g, how, kind):
    fixed = kind.endswith("fixed"); B = set() if kind.startswith("raw") else bad(ALLC if kind.startswith("net-all") else G[g][1].split(), how, fixed)
    return [None if r is None else [y for y in r if y[:3] not in B] for r in (rows(l, s, how, fixed) for s in (1, 2, 3))]
KIND = ("raw", "raw fixed", "net", "net fixed", "net-all fixed")
S = csv.writer(open(H + "/summary.csv", "w")); S.writerow("set script count defects ran_on one_seed all_3_seeds ours both_one_seed only_script only_ours clean_ran clean_accused_one_seed clean_accused_all_seeds which_clean".split())
for name, gs in SETS.items():
    L = [(l, g) for g in gs for l in G[g][0].split()]; K = [(l, g) for g in gs for l in G[g][1].split()]; ours = {l for l, _ in L if OURS[l]}
    for how in ("frozen", "repaired"):
        for kind in KIND:
            k = {l: keep(l, g, how, kind) for l, g in L}; one = {l for l in k if any(k[l])}; al = {l for l in k if all(k[l])}
            c = {l: keep(l, g, how, "raw fixed" if "fixed" in kind else "raw") for l, g in K}; ran = [l for l in c if any(x is not None for x in c[l])]
            row = [name, how, kind, len(L), sum(any(x is not None for x in v) for v in k.values()), len(one), len(al), len(ours), len(one & ours), " ".join(sorted(one - ours)), " ".join(sorted(ours - one)), len(ran), sum(any(c[l]) for l in ran), sum(all(c[l]) for l in ran), " ".join(l for l in ran if any(c[l]))]
            S.writerow(row); print("SUM", *row, sep=" | ")
D = csv.writer(open(H + "/defects.csv", "w")); D.writerow("set label server what frozen_raw frozen_net repaired_raw repaired_net ours ours_evidence script_only probes_net probes_discarded".split())
def c(v): return "/".join("-" if x is None else str(len(x)) for x in v)
def names(v): return "; ".join(f"{e} {f} [{m}] {p} x{n}" for (m, f, p, e), n in collections.Counter(y for x in v if x for y in x).most_common(5))
print()
for name, gs in SETS.items():
    for g in gs:
        for l in " ".join(G[g]).split():
            cl = l in G[g][1].split(); v = [keep(l, g, h, k) for h in ("frozen", "repaired") for k in ("raw fixed", "net fixed")]
            net = v[3] if any(x is not None for x in v[3]) else v[1]
            gone = [[y for y in x if y not in n] if x else x for x, n in zip(v[2] if any(x is not None for x in v[2]) else v[0], net)]
            o = OURS.get(l, ""); hit = any(v[1]) or any(v[3]); flag = "" if cl or o else ("net" if hit else "raw only" if any(v[0]) or any(v[2]) else "")
            row = [name, l, "correct" if cl else "defect", WHAT.get(l, ""), *map(c, v), "" if cl else "yes" if o else "no", o, flag, names(net), names(gone)]
            D.writerow(row); print("|", " | ".join(row[1:11] + [row[11][:170]]), "|")
for p in ("frozen", "repaired"): print(p, "requests", sorted({q for (a, _, _), q in Q.items() if a == p}), "seconds", *(f"{n}: {min(t):.0f}-{max(t):.0f}" for n, gs in SETS.items() for t in [[t for (a, l, _), t in T.items() if a == p and t > 5 and any(l in " ".join(G[g]).split() for g in gs)]] if t))
