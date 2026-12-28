"""Judges the saved answers again with the present cmp.py (the servers are not needed). rejudge.py noise | res"""
import glob, json, os, sys, multiprocessing as mp
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cmp
refs = lambda g, sd: sorted(glob.glob(f"{H}/ref/{g}/s{sd}-*.json.gz"))
def noise(a): g = a.split("/")[-2]; sd = os.path.basename(a).split("-")[0][1:]; return a, cmp.judge(a, [x for x in refs(g, sd) if x != a])["kinds"]
def res(f):
    r = json.load(open(f)); o = f[:-5]; g = r["group"]
    if r.get("drop") == "no effect" and "screen" in r:
        j = cmp.judge(o + ".s0.gz", refs(g, 0)); return f, "no effect" if not j["kinds"] or r.get("confirm") else "CHANGED " + str(list(j["kinds"])), None
    if r.get("drop") or "screen" not in r: return f, r.get("drop"), None
    n0 = [sorted(c["seeded"]["kinds"]) if c.get("seeded") else None for c in r["confirm"]]; r["screen"] = cmp.judge(o + ".s0.gz", refs(g, 0))
    for i, c in enumerate(r["confirm"]):
        for nm, p, sd in (("seeded", "s", i + 1), ("law", "l", i + 11)):
            if c.get(nm): c[nm] = cmp.judge(f"{o}.{p}{i + 1}.gz", refs(g, sd))
    if not r["screen"]["kinds"]: r["drop"] = "no effect"
    json.dump(r, open(f + ".tmp", "w")); os.replace(f + ".tmp", f); return f, r.get("drop"), [len(x or []) for x in n0]
if __name__ == "__main__":
    F = sorted(glob.glob(H + "/ref/*/s*.json.gz")) if sys.argv[1] == "noise" else sorted(glob.glob(H + "/res/*.json"))
    with mp.Pool(8) as p:
        for x in p.imap(noise if sys.argv[1] == "noise" else res, F):
            if (x[1] and sys.argv[1] == "noise") or str(x[1]).startswith("CHANGED"): print(os.path.basename(x[0]), json.dumps(x[1:])[:240])
    print("files", len(F))
    if sys.argv[1] == "res": import pick, collections; print(collections.Counter(("KEPT" if k else w) for k, w in (pick.decide(json.load(open(f))) for f in F)))
