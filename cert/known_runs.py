#!/usr/bin/env python3
"""Runs kit/known.py over many saved runs and counts against the bars of the plan.
usage: known_runs.py --out FOLDER [--each] --list known.json --tokenizer FOLDER [--model FOLDER] [--chat-encoding FILE] [--jobs 5] RUN_FOLDER...
--each: also every list with one loss removed; its bar: red, and the removed loss is named (the value of the entry is among the values that the red results name).
For each run and list: OUT/<list>/<run>/known.{md,json}; OUT/<name of the list>.jsonl holds one line each."""
import argparse, hashlib, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
a = argparse.ArgumentParser(); a.add_argument("--out", required=True); a.add_argument("--each", action="store_true"); a.add_argument("--list", required=True); a.add_argument("--tokenizer", required=True); a.add_argument("--model"); a.add_argument("--chat-encoding"); a.add_argument("--jobs", type=int, default=5); a.add_argument("--processes", type=int, default=5); a.add_argument("runs", nargs="+"); a = a.parse_args()
K = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../kit/earlier/second-version-1.3.2/known.py"); base = os.path.basename(a.list)[:-5]; whole = json.load(open(a.list)); lists = [(base, "", a.list)]; os.makedirs(a.out, exist_ok=True)
for i, e in enumerate(whole["losses"] if a.each else ()):
    f = os.path.join(a.out, f"{base}-without-{i}.json"); json.dump(dict(whole, losses=[x for x in whole["losses"] if x is not e]), open(f, "w")); lists.append((f"{base}-without-{i}", e, f))


def one(job):
    (name, gone, f), d = job; seed = os.path.basename(d.rstrip("/")); out = os.path.join(a.out, name, seed); more = [x for k in ("model", "chat_encoding") if getattr(a, k) for x in ("--" + k.replace("_", "-"), getattr(a, k))]
    p = subprocess.run([sys.executable, K, d, "--list", f, "--tokenizer", a.tokenizer, *more, "--out", out, "--processes", str(a.processes)], capture_output=True, text=True); o = dict(list=name, run=seed, without=gone and gone["name"], exit=p.returncode, error=p.stderr.strip()[-300:] if p.returncode == 2 else "")
    if p.returncode == 2 and not os.path.exists(out + "/known.json"): return o
    x = json.load(open(out + "/known.json")); G = [g for g in x["groups"] if g["state"] != "not tested"]; n = lambda s: sum(g["state"] == s for g in G); T = x["text"] or dict(tests=0, red=[], out=[])
    o.update(check_wrong=x["check"]["wrong"], check_groups=x["check"]["groups"], check_tests=x["check"]["tests"], groups=len(G), red_groups=n("wrong"), red_tests=len(T["red"]), left_out=n("left out"), tests=T["tests"], tests_out=len(T["out"]), can_hide=sum(bool(g["touched"]) and g["laws"] == 1 for g in G), open=sum(bool(g.get("open")) for g in G), replay=sum("replay" in g for g in G), draws=x["draws"]["state"], tokens=x["draws"]["tokens"], names=x["names"], old=x["old"], states={e["name"]: e["state"] for e in x["entries"]}, red=[f"{g['text']}: {g['what']} ({g['seen']})" for g in G if g["state"] == "wrong"] + [z["test"] for z in T["red"]])
    if gone: value = gone.get("value"); o["named"] = o["red_groups"] + o["red_tests"] > 0 and (value in x["names"] if value else bool(set(gone.get("condition", [gone.get("mix")])) & set(x["names"])))
    return o


with ThreadPoolExecutor(a.jobs) as pool: X = list(pool.map(one, [(l, d) for l in lists for d in a.runs]))
open(os.path.join(a.out, base + ".jsonl"), "w").write("".join(json.dumps(x) + "\n" for x in X))
for name, gone, _ in lists:
    Y = [x for x in X if x["list"] == name]; ok = [x for x in Y if x["exit"] != 2]
    if gone: print(f"without {gone['name']}: red {sum(x['exit'] == 1 for x in Y)} of {len(Y)}, named {sum(bool(x.get('named')) for x in Y)}")
    else: print(f"list {name}: red {sum(x['exit'] == 1 for x in Y)} of {len(Y)}, out of date {sum(bool(x['old']) for x in ok)}, not judged {len(Y) - len(ok)}; check.py wrong {sum(x['check_wrong'] for x in ok)}")
    for x in Y:
        if x["exit"] == 2: print("   not judged", x["run"], x["error"])
        elif not gone: print(f"   {x['run']}: check.py {x['check_groups']} groups and {x['check_tests']} tests; with the list {x['red_groups']} and {x['red_tests']}; left out {x['left_out']} of {x['groups']} groups, {x['tests_out']} of {x['tests']} tests; draws {x['draws']}, {x['tokens']:,} tokens; replay differs {x['replay']}" + "".join(f"\n      RED {y[:260]}" for y in x["red"]) + (f"\n      no longer seen: {', '.join(x['old'])}" if x["old"] else ""))
        elif not x.get("named"): print(f"   missed {x['run']}: exit {x['exit']}, names {x['names']}")
