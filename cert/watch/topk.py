"""Class added after the first settling (Dynamo 13 December): does every group of requests that names temperature or top_p at Responses also carry top_k -1, a value the plain requests show to be ignored there? topk.py DATA > topk.csv.
Rows: from the values sent in the group. Text: by construction (kit/pathself.py, plan): the sets of temperature and of top_p write every other value out as neutral, so top_k -1 is in each."""
import csv, glob, json, os, re, sys
o = csv.writer(sys.stdout, lineterminator="\n"); o.writerow(["run", "seed", "value", "wrong row groups", "of them with top_k -1", "judged right with top_k -1", "judged right without top_k", "text test wrong (top_k -1 always sent)"])
for d in sorted(glob.glob(sys.argv[1] + "/d1*/Y*") + glob.glob(sys.argv[1] + "/d0*/Y*")):
    for f in sorted(glob.glob(d + "/check-8*/check.json")):
        j = json.load(open(f))
        for v in ("temperature", "top_p"):
            G = [g for g in j["groups"] or [] if g["value"] == v and g["endpoint"] == "responses"]; off = lambda g: g["sent"].get("top_k") == -1; W = [g for g in G if g["state"] == "wrong"]; r = [g for g in G if g["state"] == "right"]
            o.writerow([re.search(r"/(d\d+)/", d)[1], f.split("check-")[1][:4], v, len(W), sum(map(off, W)), sum(map(off, r)), sum(not off(g) for g in r), "yes" if any(b["test"] == f"responses against chat, {v} written out" for b in (j["text"] or {}).get("bad") or []) else "no"])
