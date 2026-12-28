"""Saved streams of cert/mixed.py judged again by its present rule. Arguments: processes, then folders with mixed.json and raw-ROWS-*.gz. No server.
Compared with cert/places_streams.py, which reads the same rows with cert/places.py: the first accusation of each client must come at the same second."""
import glob, gzip, json, multiprocessing, os, sys
H = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("OUT", "/tmp"); os.environ["MX_K40"] = "1"; sys.path[:0] = [H, H + "/../kit"]; import answercheck as a, mixed as m


def read(w):
    f, eng = w; return [m.judged((*x[:5], x[5] if isinstance(x[5], str) else [(t, dict(l)) for t, l in x[5]]), eng) for x in json.load(gzip.open(f))]


def one(w):
    c, answers, ranges, t0, eng = w; return c, m.group(c, answers, ranges, t0, eng)


if __name__ == "__main__":
    J = [(d, json.load(open(d + "/mixed.json")), rows) for d in sys.argv[2:] for rows in sorted({int(f.split("-")[-1][:-8]) for f in glob.glob(d + "/sums-*.json.gz")})]; W = [(f, r["engine"]) for d, r, rows in J for f in sorted(glob.glob(f"{d}/raw-{rows}-*.gz"))]
    with multiprocessing.get_context("fork").Pool(int(sys.argv[1])) as pool:
        got = dict(zip([f for f, _ in W], pool.imap(read, W, 1))); jobs = []
        for d, r, rows in J:
            done = [x for f in sorted(glob.glob(f"{d}/raw-{rows}-*.gz")) for x in got[f]]; R = {}; saved = json.load(gzip.open(f"{d}/sums-{rows}.json.gz")); t0 = min(y["start"] for y in saved)
            for y, x in done:
                if x: R[y["client"]] = a.plus(R[y["client"]], x) if y["client"] in R else x
            answers = [y for y, _ in done] + [y for y in saved if y["client"] == "not read"]; jobs += [(d, rows, r["version"], (c, answers, R.get(c), t0, r["engine"])) for c in r["clients"] if c in m.SAMPLED]
        out = {}
        for (d, rows, v, _), x in zip(jobs, pool.imap(one, [j[3] for j in jobs], 1)): out.setdefault((d, rows, v), []).append(x)
    for (d, rows, v), X in out.items():
        first = min(((g["accused"][2], g["accused"][1], c) for c, g in X if g["accused"]), default=None); print(f"\n== {'/'.join(d.split('/')[-2:])} {rows} rows {v}: " + (f"ACCUSED after {first[0]} s, {first[1]:,} tokens served, by '{first[2]}'" if first else "nobody accused"))
        for c, g in X: print(f"   {c} | tokens {g['tokens']} | forbidden {g['forbidden']}, first {g['first']} | ruled {g['ruled_1000']} | end {g['evidence']:.1f} | fit {g['measured']['fit']:.1g} | {g['words']}")
