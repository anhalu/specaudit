#!/usr/bin/env python3
"""extract_set4.py ROOT > set4_wrong_lines.csv: every WRONG line of the plain script on the 24 servers of blind set 4 (reads only)."""
import csv, glob, json, os, sys
ORDER = {"5216": 1, "5768": 2, "2684": 3}                       # seeds of E2_RUN_PLAN.md; the first is "one run"
w = csv.writer(sys.stdout); w.writerow("label group script run endpoint mode field probe note empty answers".split()); n = 0
for d in sorted(glob.glob(sys.argv[1] + "/all/main-*/**/", recursive=True)):
    F = sorted(glob.glob(d + "plainprobe-*.json") + glob.glob(d + "repaired-*.json"))
    for f in F:
        J = json.load(open(f)); p = d.rstrip("/").split("/"); s, r = os.path.basename(f)[:-5].rsplit("-", 1); r = ORDER[r]; n += 1
        W = [x for x in J["rows"] if x["verdict"] == "WRONG"]
        w.writerow([p[-1], p[-2], s, r, "", "", "", "RUN", f"{len(J['rows'])} rows", "", ""])
        for x in W:
            T = [t for a in x["answers"] or [] for t in a]; w.writerow([p[-1], p[-2], s, r, x["endpoint"], x["mode"], x["field"], x["probe"], x["note"], sum(not t.strip() for t in T), len(T)])
print(n, "files", file=sys.stderr)
