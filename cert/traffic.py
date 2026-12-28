"""Ordinary traffic of five kinds against a stock server and planted errors; then cert/applied.py says which parameter values the answers still allow. TR_BUILDS: release or a planted error such as topp*0.999."""
import os, sys, json, gzip, time, threading, importlib.util, shutil
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np, httpcheck as H, applied as A
KINDS = {"card": dict(T=.7, topp=.8, topk=20), "no top-k": dict(T=.7, topp=.8), "warm": dict(T=1., topp=.95), "min-p": dict(T=.7, minp=.05, topp=.95), "min-p, top-k 40": dict(T=.7, minp=.05, topp=.95, topk=40)}


def judge(a):
    build, how, kind, W = a; q = dict(H.PLAIN, **KINDS[kind]); eng = "sglang" if H.SGL else "vllm"; X = [x for w in W for x in w]; v = [H.allowed(r, t, q) for t, r in X]; n = len(X); R = A.rows(X, eng); c = lambda x: np.full(n, float(x)); d = dict(T=c(1 if H.SGL else q["T"]), topp=c(q["topp"] or 1), topk=c(q["topk"]), minp=c(q["minp"]))
    knobs = ["topp"] + ["minp"] * bool(q["minp"]) + ["topk"] * (0 < q["topk"] <= 20) + ["T"] * (not H.SGL); r = dict(what="traffic", build=build, how=how, kind=kind, tokens=n, forbidden=v.count("out"), undecided=v.count("open"))
    for m in (n // 8, n): r[f"after {m} tokens"] = A.measure(tuple(x[:m] for x in R), {k: x[:m] for k, x in d.items()}, knobs, eng)
    bad = [(t, sorted(x.items(), key=lambda y: -y[1])[:6]) for (t, x), y in zip(X, v) if y == "out"][:2]; return dict(r, examples=bad)


def main():
    out = os.environ["OUT"]; C = H.contexts(); L = os.environ.get("TR_BUILDS", "release").split(","); jobs = []; done = [0]; tick = lambda: (done.__setitem__(0, done[0] + 1), print("::progress:: " + json.dumps(dict(phase="servers", step=done[0], of=len(L), unit="parts")), flush=True)); ex = ProcessPoolExecutor(16, mp_context=__import__("multiprocessing").get_context("spawn")); print("::progress:: " + json.dumps(dict(phase="servers", step=0, of=len(L), unit="parts")), flush=True)
    def one(b):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1"); eng = "sglang" if H.SGL else "vllm"
        if "*" in b: import edge; d = f"/tmp/tr/{b.replace('*', '_')}"; os.makedirs(d); shutil.copytree(os.path.dirname(importlib.util.find_spec(eng).origin), d + "/" + eng, symlinks=True, ignore=shutil.ignore_patterns("__pycache__")); edge.plant(d, b); env["PYTHONPATH"] = d
        sv = H.Server(env, f"{out}/{b.replace('*', '_')}.log"); J = []; t = time.time()
        try:
            ask = lambda c, k, n=200: sv.ask(c, dict(H.PLAIN, **KINDS[k]), new=n)[0]; keep = lambda how, k, W: (J.append(ex.submit(judge, (b, how, k, W))), gzip.open(f"{out}/{b.replace('*', '_')}.{how}.{k}.gz", "wt").write(json.dumps([[[t, [[u, round(v, 6)] for u, v in r.items()]] for t, r in w] for w in W])))
            pool = ThreadPoolExecutor(256)
            for k in KINDS if b == "release" else ["card"]: keep("alone", k, list(pool.map(lambda c: ask(c, k), C)))
            if b == "release" and os.environ.get("TR_MIX", "1") == "1":              # greedy requests run all the time; small: 4 greedy + at most 48 others; large: 96 greedy + 160 others of all kinds
                for how, many, width, kinds in (("small batches", 4, 48, ["min-p", "min-p, top-k 40"]), ("large batches", 96, 160, list(KINDS))):
                    stop = threading.Event(); g = ThreadPoolExecutor(many)
                    def busy(i):
                        while not stop.is_set(): sv.ask(C[i], dict(H.PLAIN, T=0.), new=100)
                    B = [g.submit(busy, i) for i in range(many)]; p = ThreadPoolExecutor(width); time.sleep(1); N = [(k, c) for c in C[:224 if many == 4 else 448] for k in kinds]
                    try: W = list(p.map(lambda x: ask(x[1], x[0]), N))
                    finally: stop.set()
                    [x.result() for x in B]; [keep(how, k, [w for (kk, _), w in zip(N, W) if kk == k]) for k in kinds]
            print(f"{b}: server {sv.start:.0f} s, traffic {time.time() - t:.0f} s", flush=True)
        finally: sv.stop()
        jobs.extend(J); tick()
    lock = threading.BoundedSemaphore(int(os.environ.get("TR_WORKERS", 3)))
    def guarded(b, i):
        time.sleep(8 * min(i, 2))
        with lock:
            try: one(b)
            except Exception as e: print("RESULT " + json.dumps(dict(what="traffic", build=b, error=repr(e)[-1500:])), flush=True)
    T = [threading.Thread(target=guarded, args=(b, i)) for i, b in enumerate(L)]; [t.start() for t in T]; [t.join() for t in T]
    for j in jobs: print("RESULT " + json.dumps(j.result()), flush=True)


if __name__ == "__main__": main()
