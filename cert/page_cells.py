#!/usr/bin/env python3
"""Every cell of the page of kit/check.py for saved runs, judged again without a server as path_again.py does, also the lines that the page hides. For each folder: the verdicts of all groups, and for each cell its groups and its words.
usage: page_cells.py --kit <folder of "test_check.py shim"> --tokenizer <folder> [--model .. --encoding ..] --out <file.json> [--processes N] <run folder>..."""
import gzip, json, multiprocessing, os, re, sys
import path_again as pa                                                         # reads the command line
c = pa.pc; a = pa.a


def cells(groups, run):
    read = c.applied(groups, run); K = {}; out = []
    for g in groups:
        if g["near"] != "-" and g["state"] != "not tested": K.setdefault((g["value"], g["who"], g["endpoint"]), []).append(g)
    for (n, who, e), G in K.items():
        ok = [g for g in G if g["state"] == "right"]
        out.append(dict(value=n, who=who, endpoint=e, says=c.cell(G, n, read), range=read.get((e, who, n)), untold=c.untold(ok) if hasattr(c, "untold") else None,
            groups=[dict(group=g["group"], state=g["state"], near=g["near"], mode=g["mode"], asked=str(g["sent"].get(n)), seen=g["seen"], evidence=g.get("evidence"), used=g["R"]["used"] if "R" in g else None, tells=g["R"]["tells"] if "R" in g else None,
                         alone=c.untold([g]) if hasattr(c, "untold") and g["state"] == "right" else None, lost=[(x[0], str(x[1]), round(g["R"]["lost"][j], 2), len({tuple(y[1:]) for y in g["R"]["deny"] if y[0] == j})) for j, x in enumerate(g.get("lost", ()))]) for g in G]))
    return out


def one(d, tok, prompts, run):
    r = json.load(open(f"{d}/check.json" if os.path.exists(f"{d}/check.json") else f"{d}/result.json")); picks = r.get("picks") or json.load(open(f"{d}/picks.json")); kept = []; repeat = pa.repeat0
    def catch(ask, groups, *x): repeat(ask, groups, *x); kept.extend(g for g in groups if g.get("endpoint"))
    c.repeat = catch; x = pa.again(d, tok, prompts, run); saved = {}
    for y in pa.LOAD(f"{d}/answers.json.gz"): saved.setdefault(y["group"], []).append(y)
    done = {g["group"] for g in kept}; info = {g["group"]: g for g in r["groups"]}
    kept += [dict(g, answers=saved.get(g["group"], []), U=[], p=c.holds(g["sent"], r["defaults"], picks, pa.END)) for g in r["groups"] if g["group"] not in done and g["state"] != "not tested"]
    return dict(x, defaults=r["defaults"], cells=cells(kept, run))


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer); prompts = [l.strip() for l in open(os.path.join(a.kit, "prompts.txt"), encoding="utf-8") if l.strip()]; O = []; pa.repeat0 = c.repeat
    if a.model: pa.other_model(tok)
    if a.encoding:
        import importlib.util
        spec = importlib.util.spec_from_file_location("chat_encoding", a.encoding); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); pa.ENCODE = m.encode_messages
    with pa.ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("fork")) as pool:
        for d in a.folders:
            m = re.search(r"/(?:[\w]+-)?seed-?(\d+)$", d.rstrip("/")); f = f"{d}/check.json"; k = ((json.load(open(f)).get("seed") if os.path.exists(f) else None) or (int(m[1]) if m else 1)) - 1; k = k * 37 % len(prompts)
            try: O.append(one(d.rstrip("/"), tok, prompts[k:] + prompts[:k], pool.map))
            except Exception as e: O.append(dict(folder=d, error=f"{type(e).__name__}: {e}")); print(d, O[-1]["error"], flush=True); continue
            G = O[-1]["groups"]; print(d.split("specaudit/")[-1], f"groups {len(G)}, other state than saved {[(g['group'], g['old'], g['new']) for g in G if g['old'] != g['new']]}; cells {len(O[-1]['cells'])}", flush=True)
    json.dump(O, open(a.out, "w"))


if __name__ == "__main__": main()
