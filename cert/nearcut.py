"""Ordinary traffic as its own test beside the cut. In every row some tokens lie close to the top-p cut. Inside: how often should they have come, how often did they? Outside: how often did they come (must be 0), and how often would they, if the filter kept them?
Arguments: engine file [engine file ...]; files *.ordinary.gz of cert/httpcheck.py (temperature 0.7, top-p 0.8, top-k 20)."""
import gzip, json, math, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../kit"); import answercheck as a
W = [.0005, .001, .002, .005, .01]; M = a.MARGIN; P = dict(a.OFF, temperature=.7, top_p=.8, top_k=20)


def tail(ps, came):
    """P(at most `came`) for independent draws with chances ps: exact."""
    d = [1.] + [0.] * came
    for p in ps:
        for i in range(came, 0, -1): d[i] = d[i] * (1 - p) + d[i - 1] * p
        d[0] *= 1 - p
    return sum(d)


def one(x):
    eng, f = x; I = []; O = []; n = 0
    for w in json.load(gzip.open(f)):
        for tok, items in w:
            tok = int(tok); lp = {int(k): v for k, v in items}; r = a.Row(lp, .7 if eng == "vllm" else 1.); n += 1; o = r.top; ws = [r.weight[t] for t in o]; tot = sum(ws); lo, hi = (tot, tot) if eng == "vllm" else (tot, tot + r.unseen)
            if eng == "vllm" and lp[o[-1]] >= lp[o[19]] - 1e-6 and len(o) > 1 and abs(lp[o[-1]] - lp[o[-2]]) < 1e-6: hi += r.unseen          # an unseen token may tie with rank 20
            if hi / lo - 1 > M / 2: continue                                       # the cut is not known well enough
            before = 0.; kept = 0.; near = []
            for j, t in enumerate(o):
                if j and abs(lp[t] - lp[o[j - 1]]) < 1e-6: near = [y for y in near if y[0] != o[j - 1]]; before += ws[j]; continue      # ties are not used
                d = before / (P["top_p"] * lo) - 1
                if abs(d) <= W[-1] and abs(d) > M and j: near.append((t, d, ws[j], before))
                if d <= 0: kept += ws[j]
                before += ws[j]
            for t, d, wt, b in near: (I if d < 0 else O).append((abs(d), wt / kept if d < 0 else wt / (kept + wt), tok == t))
    R = dict(file=os.path.basename(f), dir=os.path.basename(os.path.dirname(f)), tokens=n, inside=[], outside=[])
    for d in W:
        x = [(p, c) for e, p, c in I if e <= d]; k = sum(c for _, c in x); R["inside"].append(dict(within=d, rows=len(x), due=round(sum(p for p, _ in x), 1), came=k, chance=float(f"{tail([p for p, _ in x], k):.2g}")))
        x = [(p, c) for e, p, c in O if e <= d]; R["outside"].append(dict(within=d, rows=len(x), if_kept=round(sum(p for p, _ in x), 1), came=sum(c for _, c in x)))
    return R


if __name__ == "__main__":
    J = list(zip(sys.argv[1::2], sys.argv[2::2]))
    with Pool(min(8, len(J))) as p:
        for r in p.imap(one, J): print("NEARCUT " + json.dumps(r), flush=True)
