"""Scores the 12 unseen releases against Tables 1a and 1b of predictions_unseen.md (sha256 a8ac14ab...), by the rules in edge-pairs.md. Reads only result.json files. Writes unseen_scoring.csv and unseen_table.tex into the current folder."""
import collections, csv, glob, json, os
C = os.environ.get("CERT", "DATA/"); N, K = "min_p + top_p", "min_p + top_p + top_k"
LAST = lambda n: 1 - 1e-6 ** (1 / n)                                         # the largest mean chance of a placed token in a setting that the program calls unclear
V = {"0.16.0": "un16", "0.17.0": "un17", "0.27.1": "un27", "0.28.0": "un28", "0.29.0": "un29", "0.30.0": "un30", "0.31.0": "un31", "0.32.0": "un32", "0.33.0": "un33", "0.34.0": "un34"}
CELLS = ["lost, alone", "lost, small, no top_k", "lost, small, top_k 40", "lost, large, no top_k", "lost, large, top_k 40", "forbidden at T 0.2, alone", "forbidden at T 0.2, small", "forbidden at T 0.2, large", "forbidden, other three kinds", "penalties wrong"]
P = {"0.16.0": "nnnnnnnnnn", "0.17.0": "yyyyyyyynn"} | {v: "nyyyynyynn" for v in ("0.27.1", "0.28.0", "0.29.0")} | {v: "nnyyynnynn" for v in ("0.30.0", "0.31.0", "0.32.0", "0.33.0", "0.34.0")}
word = dict(y="yes", n="no"); out = []; G = collections.defaultdict(dict)


def judged(r, where, name):
    """Settings of this kind that were judged: (surely at least, at least by the rates). The program saves the number of unclear settings only for all kinds together."""
    c = r["counts"]; total = sum(s["name"] == name and s["side"] == "inside" for s in c["settings"]); lost = {w: {x["prompt"]: x["due"] / x["n"] for x in r["findings"][w] if x["name"] == name and "lost" in x} for w in ("alone", "small", "large")}
    sure = max(len(lost[where]), total - c[where]["unclear"])
    known = {}                                                              # the rate of each setting that was named in some wave of this run
    for w in lost: known |= lost[w]
    rate = lambda w: c[w]["placed"][name]["due"] / c[w]["copies"]; m = total - len(lost[where]); rest = rate(where) - sum(lost[where].values()); full = max(rate(w) for w in lost); free = total - len(known)
    small = sorted(x - LAST(c[where]["copies"]) for p, x in known.items() if p not in lost[where]); gap = full - rate(where) + .02; bad = 0      # each unclear setting takes away at least this much
    for x in small:
        if gap >= x: bad += 1; gap -= x
    a = total - bad - free
    b = total - max(u for u in range(m + 1) if u == 0 or rest <= (m - u) * .5 + u * LAST(c[where]["copies"]) + .02)      # a placed token has at most the chance 1/2
    return total, sure, max(sure, a, b)


def add(release, run, cell, predicted, count, of, yes, tested, why, sure=""):
    score = "not tested" if not tested else "unclear" if yes is None else "hit" if yes == (predicted == "yes") else "wrong accusation" if yes else "miss"
    out.append(dict(release=release, cell=cell, predicted=predicted, observed=count, denominator=of, score=score, confidence=sure, note=why, run=run)); G[release][cell] = (count, of, score, predicted)


def tokens(r, kinds, where):
    O = [o for o in r["counts"]["ordinary"] if o["where"] == where and (o["p"]["temperature"], o["p"]["top_p"]) in kinds]; J = [o["allowed"] + o["forbidden"] for o in O]; f = sum(o["forbidden"] for o in O)
    return f, sum(J), len(O) == len(kinds) and (f > 0 or min(J) >= 20000), min(J), [o["batch"] for o in O]


def load(tag, i=-1): f = sorted(glob.glob(f"{C}*-sa-{tag}/kit/result.json"))[i]; r = json.load(open(f)); return r, f.split("/")[-3]


def penal(r): return len({x["prompt"] for x in r["findings"]["penalties"]}) if r["engine"] == "sglang" else r["counts"]["penalties"]["wrong"]


def rest(release, run, r):
    """Accusations that belong to no predicted cell. Ruled-out values of the kind with min_p + top_p are the lost token itself, where that is seen."""
    x = [c for c in r["causes"] if not (c["filter"] in (N, K) and c["kind"] == "lost") and not (c["kind"] == "forbidden" and c["traffic"].startswith("temperature 0.2,")) and c["kind"] != "wrong" and not (c["kind"] == "ruled out" and "min_p" in c["traffic"] and "last allowed token is lost" in c["says"])]
    out.append(dict(release=release, cell="(extra) any other accusation", predicted="no", observed=len(x), denominator="", score="wrong accusation" if x else "none", confidence="not a cell of the tables", note="; ".join(f"{c['kind']}: {c['traffic']}: {c['says']}" for c in x), run=run))


for v, tag in V.items():
    r, run = load(tag); assert r["version"].startswith(v) and r["engine"] == "vllm" and not r["refused"]; c = r["counts"]
    for cell, p in zip(CELLS, P[v]):
        p = word[p]; sure = "less sure" if v == "0.17.0" and cell.startswith("lost") else ""
        if cell.startswith("lost"):
            where = cell.split(", ")[1]; names = [N, K] if where == "alone" else [N if "no top_k" in cell else K]; count = sum(x["name"] in names and "lost" in x for x in r["findings"][where]); J = [judged(r, where, n) for n in names]; size = where == "alone" or c[where]["batch"]["reached"]
            add(v, run, cell, p, count, sum(t for t, _, _ in J), count > 0, bool(size) and all(b >= 6 for _, _, b in J), "judged at least " + " and ".join(f"{b} of {t}" + (f" (surely {s}; the rest from the saved rates)" if s < 6 else "") for t, s, b in J), sure)
        elif cell.endswith("small"): add(v, run, cell, p, "", "", False, False, "the program has no such wave", sure)
        elif cell.startswith("forbidden at"): f, n, ok, low, B = tokens(r, [(.2, .8)], cell.split(", ")[1]); add(v, run, cell, p, f, n, f > 0, ok and (B[0] is None or bool(B[0]["reached"])), "judged tokens", sure)
        elif cell.startswith("forbidden"): f, n, ok, low, B = tokens(r, [(.7, .8), (1., .95), (.7, .95)], "alone"); add(v, run, cell, p, f, n, f > 0, ok, f"judged tokens, at least {low} in each kind", sure)
        else: n = penal(r); add(v, run, cell, p, n, c["penalties"]["checked"], True if n >= 3 else None if n else False, True, "answers", sure)
    rest(v, run, r)
for v, tag, i in (("SGLang 0.5.23, first run (old program)", "uns05", 0), ("SGLang 0.5.23", "uns05", -1), ("SGLang 1.0.0", "uns10", -1)):
    r, run = load(tag, i); n = sum("+" in s["name"] for s in r["counts"]["settings"]); assert r["engine"] == "sglang" and n == 0 and not r["refused"]; o, = [o for o in r["counts"]["ordinary"] if o["p"]["min_p"]]; single = sum("lost" in x for x in r["findings"]["alone"])
    why = f"the program has no setting with min_p + top_p on SGLang and sends no seed there; {single} of {sum(s['side'] == 'inside' for s in r['counts']['settings'])} settings with one filter lose a token"
    add(v, run, "lost, any batch, seed or not", "no", 0, 0, False, False, why); add(v, run, "lost, min_p + top_p + top_k", "no", 0, 0, False, False, why + f"; ordinary traffic with min_p, top_p, top_k 40 and no seed: the values {'fit' if o['applied']['fits'] else 'DO NOT FIT'}, a loss in 10% or more of the steps where it can occur is {'not ruled out' if o['applied']['lost'] else 'ruled out'}", "unsure, not counted")
    f, n, ok, low, _ = tokens(r, [(.7, .8), (1., .95), (.7, .95), (.2, .8)], "alone"); add(v, run, "forbidden, all four kinds", "no", f, n, f > 0, ok, f"judged tokens, at least {low} in each kind"); n = penal(r); add(v, run, "penalties wrong", "yes", n, 64, True if n >= 3 else None if n else False, True, f"answers; {r['counts']['penalties']['wrong']} of {r['counts']['penalties']['checked']} steps"); rest(v, run, r)

with open("unseen_scoring.csv", "w", newline="") as f: w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
span = lambda x: f"{min(x):,}" if min(x) == max(x) else f"{min(x):,} to {max(x):,}"


def show(R, cell):
    x = [G[r][cell] for r in R]
    if all(y[2] == "not tested" for y in x): return "--"
    s = span([y[0] for y in x]); return f"\\textbf{{{s}}}" if x[0][3] == "yes" else s


L = [r"\begin{tabular}{@{}l r rr rr rr r r@{}}", r"\toprule", r"& \multicolumn{5}{c}{Last allowed token lost, settings of 16 or 8} & \multicolumn{3}{c}{Forbidden tokens} & Penalties \\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(l){10-10}",
     r"Release & alone & small & small, 40 & large & large, 40 & $T$ 0.2, alone & $T$ 0.2, large & other kinds & wrong, of 64 \\", r"\midrule"]
for name, R in (("vLLM 0.16.0", ["0.16.0"]), ("vLLM 0.17.0", ["0.17.0"]), ("vLLM 0.27.1 to 0.29.0", ["0.27.1", "0.28.0", "0.29.0"]), ("vLLM 0.30.0 to 0.34.0", ["0.30.0", "0.31.0", "0.32.0", "0.33.0", "0.34.0"])): L.append(" & ".join([name] + [show(R, c) for c in CELLS if c != "forbidden at T 0.2, small"]) + r" \\")
for v in ("SGLang 0.5.23", "SGLang 1.0.0"):
    r = load("uns05" if "0.5" in v else "uns10")[0]; f = tokens(r, [(.2, .8)], "alone")[0]; g = tokens(r, [(.7, .8), (1., .95), (.7, .95)], "alone")[0]; L.append(" & ".join([v + (r"$^{*}$" if "0.5" in v else "")] + ["--"] * 5 + [str(f), "--", str(g), show([v], "penalties wrong")]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open("unseen_table.tex", "w").write("\n".join(L) + "\n")
T = collections.Counter(); D = collections.Counter()
for x in out:
    if x["cell"].startswith("(extra)"): continue
    g = "first run of 0.5.23" if "first" in x["release"] else "unsure" if x["confidence"].startswith("unsure") else "SGLang" if "SGL" in x["release"] else "vLLM"; T[g, x["score"]] += 1; T[g, "predicted " + x["predicted"], x["score"]] += 1
    if x["confidence"] == "less sure": T["less sure", x["score"]] += 1
for k, n in sorted(T.items()): print(n, k)
print("\nnot a hit:"); [print("  ", x["release"], "|", x["cell"], "| predicted", x["predicted"], "|", x["score"], "|", x["note"]) for x in out if x["score"] not in ("hit", "none")]
print("\njudged from the rates:"); [print("  ", x["release"], "|", x["cell"], "|", x["note"]) for x in out if "surely" in x["note"]]
