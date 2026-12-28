#!/usr/bin/env python3
"""The verdict table of the paper: table.py RESULT "LABEL:SEED ..."    after collect.py, oldnew.py and score.py. It takes the verdicts of score.py as they are and adds columns; it judges nothing.
gpu_seconds: wall seconds of the steps that need the server or the GPU (the program's own computing too, because the server is held meanwhile). cpu_seconds: wall seconds of the steps that need neither. starts: server starts as if the way were used alone; start_seconds: their time."""
import csv, json, os, sys
J = lambda f: json.load(open(f)) if os.path.exists(f) else None
COLS = ["label", "group", "way", "verdict", "reason", "what", "evidence", "gpu_seconds", "cpu_seconds", "starts", "start_seconds"]


def main(res, seeds):
    top = res + "/all"; Z = J(res + "/starts.json"); seed = dict(x.split(":") for x in seeds.split()); group = {k.split()[1]: None for k in Z["starts"]}
    for l in group: group[l] = "drafter" if os.path.isdir(f"{top}/main-drafter/drafter/{l}") else "plain"
    steps = lambda l, stage: {w["name"]: w["seconds"] for w in map(json.loads, open(f"{top}/{stage}-{group[l]}/{group[l]}/{l}/ways.jsonl"))}; out = []
    for r in csv.DictReader(open(top + "/verdicts.csv")):
        l, w = r["label"], r["way"]; g = group[l]; m, a = steps(l, "main"), steps(l, "after"); ms, as_ = Z["starts"]["main " + l]["start"], Z["starts"]["after " + l]["start"]; gpu, cpu, n, st, ev = 0.0, 0.0, 1, ms, ""
        if w.startswith("1.3.2"):
            gpu = m["check"]; x = J(f"{top}/main-{g}/{g}/{l}/{l}/check.json") or {}; E = x.get("evidence") or {}
            ev = w.split(", ")[1].split()[0] if ", " in w else "+".join(k for k in E if E[k] == "wrong")
        elif w.startswith("plain script"): gpu = float(r["seconds"] or 0)
        elif w == "after the filters, counts": gpu, st = a["count"], as_
        elif w == "after the filters, kept tokens": gpu, st = a["kept"], as_
        elif w == "after the filters, either": gpu, st = a["count"] + a["kept"], as_
        elif w == "server's log": gpu, cpu, st = a["ask"], a["logged"], as_
        elif w == "test in the process": cpu, n, st = m["process"], 0, 0
        elif w == "direct call of the sampler": gpu, n, st = m["direct"], 0, 0
        elif w == "old build against new": o = Z["old"][f"{g} old-{seed[l]}"]; gpu, cpu, n, st = m["check"] + o["seconds"], float(r["seconds"]), 2, ms + o["start"]
        else: raise SystemExit("unknown way " + w)
        nj = r["verdict"] == "not judged"; why = ""
        if nj: why = (((x.get("text") or {}).get("why") or x.get("says") or "no file") if w.startswith("1.3.2") else r["what"]) or "gave no verdict"
        out.append(dict(label=l, group=g, way=w, verdict=r["verdict"], reason=str(why)[:300], what="" if nj else r["what"], evidence=ev, gpu_seconds=round(gpu, 1), cpu_seconds=round(cpu, 1), starts=n, start_seconds=st))
    W = sorted({r["way"] for r in out}); L = sorted(group); have = [(r["label"], r["way"]) for r in out]
    lack = [(l, w) for l in L for w in W if have.count((l, w)) != 1]
    assert len(L) == 24 and set(L) == set(seed) and len(W) == 13 and not lack, f"not one line for each label and way: {len(L)} labels, {len(W)} ways, {lack[:5]}"
    with open(res + "/verdicts.csv", "w", newline="") as f: c = csv.DictWriter(f, COLS); c.writeheader(); c.writerows(sorted(out, key=lambda r: (r["label"], r["way"])))
    print(f"table: {len(out)} lines, {len(L)} labels, {len(W)} ways")


if __name__ == "__main__": main(*sys.argv[1:])
