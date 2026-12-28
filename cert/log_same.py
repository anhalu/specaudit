#!/usr/bin/env python3
"""Two versions of kit/check.py --log on the same saved traffic: which kinds of requests get another verdict, and does any number differ?
usage: log_same.py <old check.py> <new check.py> <out folder> <run folder of cert/mixed.py>..."""
import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
old, new, out, *folders = sys.argv[1:]; strip = lambda g: {k: v for k, v in g.items() if k not in ("state", "accused", "words", "seconds", "shown", "measured")} | {"measured": g["measured"] and {k: v for k, v in g["measured"].items() if k not in ("fits", "only_fit")}}


def one(x):
    d, rate, engine = x; K = []
    for n, c in (("old", old), ("new", new)):
        o = f"{out}/{os.path.basename(d)}-{rate}-{n}"; r = subprocess.run([sys.executable, c, "--log", *sorted(glob.glob(f"{d}/raw-{rate}-*.json.gz")), "--engine", engine, "--out", o, "--processes", "2"], capture_output=True, text=True)
        if not os.path.exists(o + "/check.json"): return f"{d} {rate}: {n} did not run: {r.stderr[-300:]}", 1, 0, 0
        K.append({json.dumps([g["endpoint"], g["values"]], sort_keys=True): g for g in json.load(open(o + "/check.json"))["kinds"]})
    a, b = K; far = sum(strip(a[k]) != strip(b.get(k, {"measured": None})) for k in a); turned = [f"{a[k]['endpoint']} {a[k]['values']}: {a[k]['state']} to {b[k]['state']}, fit p {a[k]['measured'] and a[k]['measured']['fit']}" for k in a if a[k]["state"] != b[k]["state"]]
    return f"{os.path.basename(d)} {rate}: {len(a)} kinds, wrong {sum(g['state'] == 'wrong' for g in a.values())} before, {sum(g['state'] == 'wrong' for g in b.values())} now; other numbers differ in {far}" + "".join("\n   " + t for t in turned), far, len(a), len(turned)


jobs = []
for d in folders:
    M = json.load(open(d + "/mixed.json")); jobs += [(d.rstrip("/"), r, M["engine"]) for r in M["rates"] if glob.glob(f"{d}/raw-{r}-*.json.gz")]
with ThreadPoolExecutor(int(os.environ.get("JOBS", 3))) as pool: R = list(pool.map(one, jobs))
print("\n".join(r[0] for r in R)); print(f"{len(R)} logs, {sum(r[2] for r in R)} kinds: {sum(r[3] for r in R)} other verdicts, {sum(r[1] for r in R)} other numbers"); sys.exit(any(r[1] for r in R))
