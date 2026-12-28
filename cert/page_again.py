#!/usr/bin/env python3
"""The page of kit/check.py for a saved run folder of the path check, without a server: judges the answers again as path_again.py does and writes report.md and check.json to --out. Seconds for each endpoint were not saved.
usage: page_again.py --kit <folder of "test_check.py shim"> --tokenizer <folder> --out <folder> [--processes N] <run folder>"""
import json, multiprocessing, os, sys
from types import SimpleNamespace as Box
import path_again as pa                                                         # reads the command line
c = pa.pc


def main():
    from transformers import AutoTokenizer
    a = pa.a; d = a.folders[0].rstrip("/"); r, plan, picks = (json.load(open(f"{d}/{f}.json")) for f in ("result", "plan", "picks")); kept = []; repeat = c.repeat; prompts = [l.strip() for l in open(os.path.join(a.kit, "prompts.txt"), encoding="utf-8") if l.strip()]
    def catch(ask, groups, *x): repeat(ask, groups, *x); kept.extend(g for g in groups if g.get("endpoint"))
    c.repeat = catch
    with pa.ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("fork")) as pool:
        pa.again(d, AutoTokenizer.from_pretrained(a.tokenizer), prompts, pool.map); saved = {}
        for x in json.load(pa.gzip.open(f"{d}/answers.json.gz", "rt")): saved.setdefault(x["group"], []).append(x)
        done = {g["group"] for g in kept}; kept.extend(dict(g, answers=saved.get(g["group"], []), U=[], p=c.holds(g["sent"], r["defaults"], picks, pa.END)) for g in r["groups"] if g["group"] not in done)
        for g in kept: g["rounds"] = [x for x in g["rounds"] if "no saved answers" not in x[1]]; g["seen"] = "" if g["state"] == "right" and "no saved answers" in g["seen"] else g["seen"]
        c.write(Box(engine=r["engine"], version=r["version"], model=os.path.basename(r["model"]), run=pool.map), kept, r["not_tested"], r["scale"], Box(log=plan["requests"]), picks, r["defaults"], a.out, r["asked"], r["seconds"], print)


if __name__ == "__main__": main()
