"""A part of the requests of the saved streams, read by the rule of kit/check.py --log (1.3), answers in the order of their starts. python3 share_13.py <kit> <out.json>"""
import collections, glob, gzip, json, math, os, random, statistics, sys, time
sys.path.insert(0, sys.argv[1]); import check as K
from concurrent.futures import ProcessPoolExecutor
C = "DATA/"; RUNS = {t: sorted(glob.glob(f"{C}*-sa-{t}/mixed.json"))[-1].rsplit("/", 1)[0] for t in ("mx26", "mx35", "mxs0", "mxs1")}; SHARES = (1, .3, .1, .03, .01)


def read(z):
    tag, r, k, f = z; out, R, left, broken, _ = K.read_log((k, f, None, "sglang" if "mxs" in tag else "vllm", None)); raw = json.load(gzip.open(f)); return tag, r, k, [(i, x[3], x[4]) for i, x in enumerate(raw)], out, dict(left), len(broken)


def accused(key, Y, engine):
    """[(time, own tokens, rule)] as in kind() of check.py"""
    p = dict(key[1]); own = ready = 0; sums = None; at = []; high = None; g = {}; first = []
    for y in Y:
        ready = max(ready, y["end"]); first += [(y["end"], own + s + 1, "forbidden token" if p["temperature"] else "not the best token") for s, _ in y["bad"][:1]]; own += y["tokens"]
        if "sums" in y:
            sums = K.merge(sums, y["sums"]) if sums else y["sums"]
            if high is None and K.evidence_traffic(sums) >= 3: high = (ready, own, "evidence")
    at = [min(first)] if first else []; at += [high] if high else []
    if sums and K.fit(sums)[0] < K.FIT: at.append((ready, own, "fit"))
    if not sums and "exam" in Y[0]:
        K.SHOWN = key[2]; over, _ = K.punished(g, Y, p, 20, None); K.SHOWN = 20; at += [(ready, own, "penalty")] * over
    return at


def cell(z):
    tag, r, share, seed = z; S, Y = DATA[tag, r]; A = sorted(S, key=lambda x: x[2]); R = random.Random(seed); on = {x[0] for x in A if R.random() < share}; t0 = min(x[1] for x in A); G = {}
    for y in Y:
        if y["at"][1] in on: G.setdefault(y["key"], []).append(y)
    res = [(t - t0, own, why, str({k: v for k, v in key[1] if v not in (1.0, 0.0, -1, 0, None) or k == "temperature"})) for key, X in G.items() for t, own, why in accused(key, X, None)]
    return dict(tag=tag, rows=r, share=share, seed=seed, answers=len([1 for y in Y if y["at"][1] in on]), tokens=sum(y["tokens"] for y in Y if y["at"][1] in on), accused=sorted(res), stream=max(x[2] for x in A) - t0)


if __name__ == "__main__":
    t = time.time(); J = [(tag, r, k, f) for tag, d in RUNS.items() for r in (30, 150) for k, f in enumerate(sorted(glob.glob(f"{d}/raw-{r}-*.json.gz")))]; DATA = {}; left = collections.defaultdict(collections.Counter); P = int(os.environ.get("PROCS", 30)); print(RUNS, len(J), flush=True)
    with ProcessPoolExecutor(P) as pool:
        for tag, r, k, S, out, l, b in pool.map(read, sorted(J, key=lambda z: -os.path.getsize(z[3]))):
            D = DATA.setdefault((tag, r), ([], [])); D[0].extend(((k, i), s, e) for i, s, e in S)
            for y in out: y["at"] = (None, (k, y["at"][1]))
            D[1].extend(out); left[tag, r].update(l)
    for S, Y in DATA.values(): Y.sort(key=lambda y: y["start"])
    print(f"read {time.time() - t:.0f} s", {k: (len(S), len(Y), dict(left[k])) for k, (S, Y) in DATA.items()}, flush=True)
    with ProcessPoolExecutor(P) as pool: W = list(pool.map(cell, [(tag, r, s, seed) for tag, r in sorted(DATA) for s in SHARES for seed in (range(20) if s < 1 else (0,))]))
    json.dump(W, open(sys.argv[2], "w")); print(f"done {time.time() - t:.0f} s")
