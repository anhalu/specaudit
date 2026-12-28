#!/usr/bin/env python3
"""Does kit/check.py --log say about saved traffic what kit/answercheck.py says through cert/mixed.py? Both read the same raw answers of the run folders again (mixed.json of an old run was written by the answercheck.py of that day). Compares every kind of client:
answers, tokens, forbidden tokens, evidence, goodness of fit, all measured values, the words, and after how many tokens it was accused.
usage: traffic_same.py --out <folder> [--processes N] <run folder>...     SGLang: mixed.py also sent extra requests for late penalties; check.py sends nothing and lists the penalties of SGLang as not judged."""
import argparse, functools, glob, gzip, json, multiprocessing, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("OUT", "."); sys.path.insert(0, H); import mixed


def old(x):
    """One raw file, read by today's answercheck.py as cert/mixed.py does it."""
    f, engine = x; out = []; R = {}
    for c, i, p, t, end, a in json.load(gzip.open(f, "rt")):
        y, r = mixed.judged((c, i, p, t, end, a if isinstance(a, str) else [(t_, {k: v for k, v in top}) for t_, top in a]), engine); out.append(y)
        if r: R[c] = mixed.a.plus(R[c], r) if c in R else r
    return out, R


same = lambda x, y: x == y or isinstance(x, (int, float)) and isinstance(y, (int, float)) and abs(x - y) <= 1e-6 * max(1, abs(x)) or isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)) and len(x) == len(y) and all(map(same, x, y)) or isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--out", required=True); a.add_argument("--processes", type=int, default=8); a.add_argument("folders", nargs="+"); a = a.parse_args(); bad = 0
    with ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("fork")) as pool:
        for d in a.folders:
            d = d.rstrip("/"); M = json.load(open(d + "/mixed.json")); engine = M["engine"]
            for rate in M["rates"]:
                files = sorted(glob.glob(f"{d}/raw-{rate}-*.json.gz")); X = list(pool.map(old, [(f, engine) for f in files])); Y = [y for out, _ in X for y in out]; R = {c: functools.reduce(mixed.a.plus, r) for c in mixed.CLIENTS for r in [[r[c] for _, r in X if c in r]] if r}; t0 = min(y["start"] for y in Y)
                o = os.path.join(a.out, f"{os.path.basename(d)}-{rate}"); r = subprocess.run([sys.executable, H + "/../kit/check.py", "--log", *files, "--engine", engine, "--out", o, "--processes", str(a.processes)], capture_output=True, text=True)
                if not os.path.exists(o + "/check.json"): print(d, rate, "did not run:", r.stderr[-800:]); bad += 1; continue
                new = json.load(open(o + "/check.json"))["kinds"]; n = 0; wrong = []
                for c, (_, p) in mixed.CLIENTS.items():
                    x = mixed.group(c, Y, R.get(c), t0, engine); p = dict(p, top_p=1.0, top_k=0, min_p=0.0) if not p["temperature"] else p; g = next(g for g in new if same(g["values"], p)); m = x.get("measured")
                    pairs = dict(answers=(x["answers"], g["answers"]), tokens=(x["tokens"], g["tokens"]), forbidden=(x["forbidden"], g["forbidden"]), evidence=(x["evidence"], None if g["evidence"] is None else round(g["evidence"], 2)), measured=(json.loads(json.dumps(m)), g["measured"]), words=(x["words"], g["words"]), accused=(x["accused"] and x["accused"][0], g["accused"]))
                    off = {k: v for k, v in pairs.items() if not same(*v)}; bad += bool(off); n += not off; wrong += [f"{c} (after {x['accused'][0]:,} tokens)"] if x["accused"] else []
                    if off: print(f"  {c}: DIFFERENT {str(off)[:700]}")
                print(f"{os.path.basename(d)}, {rate} rows, {engine} {M['version']}: {n} of {len(mixed.CLIENTS)} kinds the same; {len(Y):,} answers, {sum(y['tokens'] for y in Y):,} tokens; accused: {', '.join(wrong) or 'none'}; exit code of check.py {r.returncode}", flush=True); bad += r.returncode != bool(wrong)
    sys.exit(bool(bad))


if __name__ == "__main__": main()
