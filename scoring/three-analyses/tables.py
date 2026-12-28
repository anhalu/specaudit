"""Tables of README.md from the results. python3 tables.py share | runs | fit (reads results/)"""
import collections, glob, json, math, os, statistics, sys
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); inf = math.inf


def share():
    W = json.load(open(H + "/share.json")); NAME = dict(mx26="vLLM 0.26.0", mx35="vLLM 0.35.0", mxs0="SGLang 1.0.0", mxs1="SGLang 1.0.1"); BY = collections.defaultdict(list); [BY[w["tag"], w["rows"], w["share"]].append(w) for w in W]
    print("check at 100%: our reading against the page of check.py --log")
    for (tag, r, s), L in sorted(BY.items()):
        if s != 1: continue
        d = json.load(open(f"{H}/log-{tag}-{r}/check.json")); want = sorted(g["accused"] for g in d["kinds"] if g["state"] == "wrong"); mine = {}
        for t, own, why, key in L[0]["accused"]: mine.setdefault(key, []).append((t, own))
        got = sorted(min(v)[1] for v in mine.values()); print(" ", tag, r, "same" if got == want else "DIFFERENT", got, want)
    print("| Server | Load | " + " | ".join(f"{s:.0%}" for s in (1, .3, .1, .03, .01)) + " |")
    for tag in NAME:
        for r in (30, 150):
            c = []
            for s in (1, .3, .1, .03, .01):
                L = BY[tag, r, s]; X = [w["accused"][0][0] if w["accused"] else inf for w in L]; n = sum(x < inf for x in X); m = statistics.median(X); c.append(f"{'-' if m == inf or 2 * n <= len(L) else f'{m:.1f}'} ({n if s < 1 else 20 * n})")
            print(f"| {NAME[tag]} | {'low' if r == 30 else 'high'} | " + " | ".join(c) + " |")
    print("which rule accuses, selections of 20 (any time; one selection can count for several):")
    for (tag, r, s), L in sorted(BY.items()):
        if s in (.1, .01): print(" ", tag, r, s, dict(collections.Counter(why for w in L for why in {a[2] for a in w["accused"]})), "first:", dict(collections.Counter(w["accused"][0][2] for w in L if w["accused"])), "answers", statistics.median(w["answers"] for w in L), "tokens", statistics.median(w["tokens"] for w in L), "stream", round(L[0]["stream"], 1), "max s", max([w["accused"][0][0] for w in L if w["accused"]], default=None))


def runs():
    R = {}
    for f in glob.glob(H + "/runs/*.json"): d = json.load(open(f)); R[d["data"], d["pair"], d["k"]] = d
    for data in ("r13", "r12"):
        print(data)
        for p in ("c2->d1", "c4->d2", "d1->d1", "d2->d2", "c1->c2", "c3->c4", "c1->c1", "c2->c2", "c3->c3", "c4->c4"):
            c = []
            for k in (3, 4, 5, 6):
                d = R.get((data, p, k)); N = d and d["choices"]; c.append("missing" if d is None else "-" if not N else f"new {100 * d.get('new', 0) / N:.1f} e1 {100 * d.get('exit 1', 0) / N:.1f} e3 {100 * d.get('exit 3', 0) / N:.1f} e0 {100 * d.get('exit 0', 0) / N:.1f} wrong {100 * d.get('old side wrong', 0) / N:.0f}/{100 * d.get('new side wrong', 0) / N:.0f} (N {N})")
            print("  ", p, " | ".join(c))


def ci(x, n):
    """95% interval of a rate, Wilson, per 10,000"""
    z = 1.96; p = x / n; d = 1 + z * z / n; m = p + z * z / 2 / n; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n); return 1e4 * (m - h) / d, 1e4 * (m + h) / d


GRID = (0, 5, 10, 20, 30, 50, 100, 200, 500); P = lambda z: math.erfc(abs(z) / 2 ** .5)
def fit():
    Z = json.load(open(H + "/sim.json")); n = lambda x, V, b=1e-4: sum(P(z) < b and v >= V for z, v in x["out"])
    for h in "AB":
        for w in ("all", "peaked"):
            print(f"half {h}, {w}: alarms per 10,000 [95%]; variance of a token; streams")
            for x in Z.values():
                if x["half"] == h and x["rows"] == w: a = n(x, 0); lo, hi = ci(a, x["streams"]); print(f"  {x['kind']:26s} {x['tokens']:6d} {1e4 * a / x['streams']:6.2f} [{lo:.2f}, {hi:.2f}] {'WELL ABOVE' if lo > 2 else ''} var/token {x['var_per_token']:.4f} streams {x['streams']} few unlikely {sum(P(z) < 1e-4 and z < 0 for z, _ in x['out'])}/{a}")
        print("  V: worst case per 10,000 (all, peaked); pooled")
        for V in GRID: print("  ", V, *(f"{w} {max((1e4 * n(x, V) / x['streams'], x['kind'], x['tokens']) for x in Z.values() if x['half'] == h and x['rows'] == w)}" for w in ("all", "peaked")), "cases above 2:", sum(1e4 * n(x, V) / x["streams"] > 2 for x in Z.values() if x["half"] == h))
        for b in (1e-5, 1e-6, 1e-7): print("  bar", b, "worst per 10,000", max((round(1e4 * n(x, 0, b) / x["streams"], 2), x["kind"], x["rows"], x["tokens"]) for x in Z.values() if x["half"] == h))
    F = json.load(open(H + "/finds.json")); RIGHT = {"1C", "1G", "2C", "2E", "1-", "2-"}; L = sorted({s[1:3] for s in F}); print(len(L), "samplers")
    for w in ("all", "peaked"):
        for m in (200, 1000, 6000, 30000):
            print(f"{w} rows, {m} tokens (first piece: finds of 16, right ones accused of 6 | all pieces: accusing of pieces, faulty; right)")
            for V, b in [(v, 1e-4) for v in GRID] + [(0, 1e-5), (0, 1e-6)]:
                hit = lambda x: P(x[0]) < b and x[1] >= V; found = [l for l in L if any(F[f"s{l}-{c}"][f"{w}|{m}"] and hit(F[f"s{l}-{c}"][f"{w}|{m}"][0]) for c in range(1, 7))]; al = {r: [hit(x) for s, o in F.items() if (s[1:3] in RIGHT) == r for x in o[f"{w}|{m}"]] for r in (False, True)}
                print(f"   V {V} bar {b}: {len(set(found) - RIGHT)} of 16, {len(set(found) & RIGHT)} of 6 | {sum(al[False])} of {len(al[False])}; {sum(al[True])} of {len(al[True])} | {' '.join(x for x in found if x not in RIGHT)}")


if __name__ == "__main__": globals()[sys.argv[1]]()
