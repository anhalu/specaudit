"""Which parameters did the server apply? (frozen-network/edge-pairs.md, sixteenth smoke)
Every returned row gives the chance of every token under any value of a parameter. A value v is ruled out when other values explain the returned tokens 1,000 times better: mean over the others of L(u) / L(v) >= 1000. A server that applies v
is ruled out with probability at most 1/1000, for any network, any prompt, any number of tokens, and at any moment one stops (each factor has mean at most 1 given the past and the row).
A row that leaves it open which tokens v keeps (a token closer than MARGIN to a cut, a tie at a cut, unseen tokens) is skipped for v. That is decided from the row alone, before the token counts, so the bound stays. Only a token that v surely forbids counts there.
Arguments: engine:file ... ; *.ordinary.gz (temperature 0.7, top-p 0.8, top-k 20) or *.json of cert/httpcheck.py (settings beside a cut)."""
import gzip, json, os, sys, time
import numpy as np
MARGIN = 2e-4; LIMIT = np.log(1000.); LEAK = (0., 1e-3); PART = (0., .01, .1, .5, .9); N = 20
REL = np.array(sorted({0.} | {s * x / 100 for s in (-1, 1) for x in (.03, .05, .07, .1, .15, .2, .3, .4, .5, .7, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20)}))


def ties(lp):
    """For each rank: first and last rank with the same score. Rows are sorted, best first."""
    step = np.zeros(lp.shape, bool); step[:, 1:] = lp[:, :-1] - lp[:, 1:] >= 1e-6; r = np.arange(N); first = np.maximum.accumulate(np.where(step, r, 0), 1); end = np.ones(lp.shape, bool); end[:, :-1] = step[:, 1:]; last = np.minimum.accumulate(np.where(end, r, N)[:, ::-1], 1)[:, ::-1]
    return first, last


def law(R, T, topp, topk, minp, eng, V=151936, lost=False):
    """Chance of the returned token of each row: (upper bound with every doubt for the server, one exact law of this kind). Parameters: one number for each row."""
    lp, own, idx, first, last = R; best = lp[:, :1]; T = T[:, None]; w = np.exp((lp - best) / T); W = w.sum(1); miss = np.maximum(0, 1 - np.exp(lp).sum(1)) + 2e-6; b, t = best[:, 0], T[:, 0]
    unseen = np.where(t <= 1, miss * np.exp(lp[:, -1] * (1 / t - 1) - b / t), V ** np.maximum(0, 1 - 1 / t) * miss ** (1 / t) * np.exp(-b / t))
    lo = np.ones(lp.shape, bool); hi = lo.copy(); up = np.ones(len(lp), bool); m = minp[:, None]; on = m > 0
    lo &= ~on | (w > m * (1 + MARGIN)); hi &= ~on | (w >= m * (1 - MARGIN)); up &= (minp <= 0) | (w[:, -1] >= minp * (1 - MARGIN))
    k = topk.astype(int); shown = (k > 0) & (k <= N); kth = np.where(shown, lp[np.arange(len(lp)), np.clip(k, 1, N) - 1], -np.inf)[:, None]; r = np.arange(len(lp))
    lo &= ~shown[:, None] | (last < k[:, None]); hi &= lp >= kth - 1e-6; up &= lp[:, -1] >= kth[:, 0] - 1e-6; lo &= hi
    before = lo.copy(); p = topp; f = p < 1; Zl = (w * lo).sum(1); Zh = (w * hi).sum(1) + up * unseen; whole = np.ones(len(lp), bool) if eng == "sglang" else (minp <= 0) & (k <= 0); Zh = np.where(whole, W + unseen, Zh); Zl = np.where(whole, np.where(t == 1, Zh - 3e-6 * np.exp(-b), W), Zl)
    cum = np.zeros((len(lp), N + 1)); np.cumsum(w, 1, out=cum[:, 1:]); strict = np.take_along_axis(cum, first, 1); incl = np.take_along_axis(cum, last + 1, 1) - w; F = f[:, None]
    lo &= ~F | (incl < (p * Zl * (1 - MARGIN))[:, None]); hi &= ~F | (strict <= (p * Zh * (1 + MARGIN))[:, None]); lo[:, 0] |= last[:, 0] == 0; up &= ~f | (W <= p * Zh * (1 + MARGIN)); lo &= hi
    if lost:                                                                   # known defect: when top-p drops nothing that min-p left, the last allowed token disappears
        hit = f & (minp > 0) & ~up & (lo == hi).all(1) & (lo == before).all(1) & (lo.sum(1) > 1); z = lo.sum(1) - 1; hit &= first[np.arange(len(lp)), z] == z; g = np.flatnonzero(hit); lo[g, z[g]] = hi[g, z[g]] = False
    Kl = (w * lo).sum(1); Kh = (w * hi).sum(1) + up * unseen; out = idx >= N; j = np.minimum(idx, N - 1); up_ = up; up = up & (~out | (((k <= 0) | (own >= kth[:, 0] - 1e-6)) & ((minp <= 0) | (np.exp((own - b) / t) >= minp * (1 - MARGIN))))); wt = np.exp((own - b) / t); h = np.where(out, up, hi[r, j]); l = np.where(out, False, lo[r, j])
    shown = np.where(out, 1., np.where(h, wt / np.maximum((w * hi).sum(1), 1e-300), 0.))                            # the law given that the token is one of the 20 shown
    return np.where(~h, 0., np.where(out, 1., np.minimum(1, wt / np.maximum(Kl, 1e-300)))), np.where(h, wt / Kh, 0.), shown, np.where((w * hi).sum(1) > Kl * 1.01, 2, up_), wt / (W + unseen), np.where(out, 1., wt / W)


def measure(R, q, knobs, eng):
    """q: declared parameters, arrays. For each knob the errors that the answers still allow."""
    H = [("declared", 0.)] + [(f, float(e)) for f in knobs for e in (range(-6, 0) if f == "topk" else REL) if e]; up = []; U = []; lW = []
    def add(a, b, c, mix):                                                      # one hypothesis: its upper bound a, its exact law b, and mixtures of b with c
        up.append(a)
        with np.errstate(divide="ignore"): U.extend(np.log((1 - k) * b + k * c) for k in mix); lW.extend([np.log(.7)] + [np.log(.3 / (len(mix) - 1))] * (len(mix) - 1))
    for f, e in H:
        v = dict(q)
        if e: v[f] = np.maximum(1, q[f] + e) if f == "topk" else q[f] * (1 + e)
        a, b, c = law(R, v["T"], np.minimum(v["topp"], 1), v["topk"], v["minp"], eng); add(a, b, c, LEAK); base = (a, b) if not e else base
    named = []
    if (q["minp"] > 0).any() and (q["topp"] < 1).any():                        # a named defect: the last allowed token is lost, in all steps or in some
        a, b, _ = law(R, q["T"], q["topp"], q["topk"], q["minp"], eng, lost=True)
        with np.errstate(divide="ignore"): U.extend(np.log((1 - k) * b + k * base[1]) for k in PART); lW.extend([np.log(1.)] * len(PART))
        for k in PART: named.append(f"last allowed token lost in {1 - k:.0%} of the steps"); up.append((1 - k) * a + k * base[0])
    lW = np.array(lW); lW -= np.logaddexp.reduce(lW); P = np.array(up); doubt = np.isnan(P); no = (P == 0).sum(1); n = P.shape[1]; M = np.zeros((len(U), len(P))); own = np.zeros(len(P)); bad = np.zeros(M.shape, bool)
    for i in range(0, n, 8192):                                                # pieces: small matrices, summed in 64 bits
        x = np.array([u[i:i + 8192] for u in U], np.float32); y = P[:, i:i + 8192]; d = ~np.isfinite(x); x[d] = 0; c = ~np.isnan(y) & (y > 0); own += np.log(np.where(c, y, 1)).sum(1); c = c.T.astype(np.float32); M += x @ c; bad |= (d.astype(np.float32) @ c) > .5
    M[bad] = -np.inf; ev = np.logaddexp.reduce(M + lW[:, None], 0) - own; ok = (no == 0) & (ev < LIMIT); res = {}
    for f in knobs:
        x = [(e, o) for (g, e), o in zip(H, ok) if g == f] + [(0., ok[0])]; x.sort(); left = [e for e, o in x if o]; u = 1 if f == "topk" else 100
        res[f] = None if not left else [("<=" if left[0] == x[0][0] and f != "topk" else "") + f"{left[0] * u:g}", (">=" if left[-1] == x[-1][0] and f != "topk" else "") + f"{left[-1] * u:g}"]
    return dict(declared="fits" if ok[0] else "RULED OUT", evidence_against_declared=None if no[0] else round(float(ev[0] / np.log(10)), 1), impossible_tokens=int(no[0]), rows_in_doubt=int(doubt[0].sum()), still_possible_percent=res, **({"other explanations left": [n for n, o in zip(named, ok[len(H):]) if o]} if named else {}))


def rows(X, eng):
    """[(token, {token: log-probability})] -> arrays. Equal scores are ordered by token number: vLLM lists the returned token first, and an order that depends on the draw would break the bound."""
    lp = np.empty((len(X), N)); own = np.empty(len(X)); idx = np.empty(len(X), int)
    for i, (tok, r) in enumerate(X): o = sorted(r, key=lambda t: (-r[t], t))[:N]; lp[i] = [r[t] for t in o]; own[i] = r[tok]; idx[i] = o.index(tok) if tok in o else N
    return (lp, own, idx) + ties(lp)


def one(a):
    eng, f = a.split(":"); t = time.time(); out = []
    if f.endswith(".gz"):
        X = [(tok, {int(k): v for k, v in it}) for w in json.load(gzip.open(f)) for tok, it in w]; R = rows(X, eng); n = len(X); c = lambda v: np.full(n, float(v)); q = dict(T=c(.7 if eng == "vllm" else 1), topp=c(.8), topk=c(20), minp=c(0))
        knobs = ["topp", "topk"] + ["T"] * (eng == "vllm")
        for m in (n // 8, n): out.append(dict(kind="ordinary", tokens=m, **measure(tuple(x[:m] for x in R), {k: v[:m] for k, v in q.items()}, knobs, eng)))
    else:
        d = json.load(open(f))
        for wave, nm in (("A", "alone"), ("B", "beside greedy")):
            for g in ("topp", "minp", "topk", "minp+topp"):
                X = []; Q = []
                for s, ans in zip(d["S"], d[wave]):
                    if s["knob"] == g: X += [(tok, {int(k): v for k, v in r.items()}) for ((tok, r),) in ans]; Q += [s["q"]] * len(ans)
                if not X: continue
                q = {k: np.array([float(x[k]) or (1. if k == "topp" else 0.) for x in Q]) for k in ("T", "topp", "topk", "minp")}
                if eng == "sglang": q["T"][:] = 1.
                out.append(dict(kind="beside " + g, wave=nm, tokens=len(X), **measure(rows(X, eng), q, [k for k in g.split("+")] + ["T"] * (eng == "vllm"), eng)))
    return dict(file="/".join(f.split("/")[-2:]), engine=eng, seconds=round(time.time() - t, 1), results=out)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(min(len(sys.argv) - 1, 24)) as p:
        for r in p.imap(one, sys.argv[1:]): print("APPLIED " + json.dumps(r), flush=True)
