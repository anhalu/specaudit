"""Alternatives that know no defect. The declared values give every allowed token its chance. Each alternative says: tokens at one PLACE among the allowed ones come c times as often as they should (the others share the rest).
Mean over places and factors of L(alternative) / L(declared): a server that applies the declared values reaches 1,000 with probability at most 1/1,000, at any length.
Rows that leave it open which shown tokens stay count 1 (decided by the row alone). Where unseen tokens may stay, a token is judged given that it is one of the 20 shown."""
import math, numpy as np, applied as A
N = 20; M_ = A.MARGIN; FACT = np.log([.02, .2, .5, .8, 1.25, 2., 5.])
PLACES = ["first", "second", "third", "rank 4 to 7", "rank 8 and later", "last, top_p cut", "last, min_p cut", "last, top_k cut", "last but one", "lowest 2% of the chance", "lowest 10%", "lowest 30%", "upper half", "first of equals", "last of equals", "token number from 32,768", "token number from 65,536", "token number from 131,072", "odd token number", "already in the answer", "same token as one step before", "flatter or steeper"]
def kept(R, q):
    """vLLM: which shown tokens stay (surely / perhaps), may unseen ones stay, chances of the shown ones, who cut."""
    lp, own, idx, first, last = R; n = len(lp); T, topp, topk, minp = (q[k] for k in ("T", "topp", "topk", "minp")); best = lp[:, :1]; w = np.exp((lp - best) / T[:, None]); W = w.sum(1); b = best[:, 0]
    miss = np.maximum(0, 1 - np.exp(lp).sum(1)) + 2e-6; unseen = np.where(T <= 1, miss * np.exp(lp[:, -1] * (1 / T - 1) - b / T), 151936 ** np.maximum(0, 1 - 1 / T) * miss ** (1 / T) * np.exp(-b / T))
    m = minp[:, None]; on = m > 0; lo = ~on | (w > m * (1 + M_)); hi = ~on | (w >= m * (1 - M_)); up = (minp <= 0) | (w[:, -1] >= minp * (1 - M_)); bym = lo.copy()
    k = topk.astype(int); shown = (k > 0) & (k <= N); kth = np.where(shown, lp[np.arange(n), np.clip(k, 1, N) - 1], -np.inf)[:, None]; lo &= ~shown[:, None] | (last < k[:, None]); hi &= lp >= kth - 1e-6; up &= lp[:, -1] >= kth[:, 0] - 1e-6; edge = shown & (k == N); up &= ~shown | edge; lo &= hi; pre = lo.copy()
    f = topp < 1; Zl = (w * lo).sum(1); Zh = (w * hi).sum(1) + up * unseen; whole = (minp <= 0) & (k <= 0); Zh = np.where(whole, W + unseen, Zh); Zl = np.where(whole, np.where(T == 1, Zh - 3e-6 * np.exp(-b), W), Zl)
    cum = np.zeros((n, N + 1)); np.cumsum(w, 1, out=cum[:, 1:]); strict = np.take_along_axis(cum, first, 1); incl = np.take_along_axis(cum, last + 1, 1) - w; F = f[:, None]
    lo &= ~F | (incl < (topp * Zl * (1 - M_))[:, None]); hi &= ~F | (strict <= (topp * Zh * (1 + M_))[:, None]); lo[:, 0] |= last[:, 0] == 0; up &= ~f | (W <= topp * Zh * (1 + M_)); lo &= hi
    sure = (lo == hi).all(1); z = edge & up; lo[z] &= lp[z] > kth[z] + 1e-6;     # top_k 20: an unseen token may tie with rank 20, so such a row judges only the tokens above rank 20
    c = lo.sum(1); pcut = f & (pre.sum(1) > c); mcut = ~pcut & (minp > 0) & (bym.sum(1) == c); return lo, hi, up, w, pcut, mcut, sure & (c > 0)
def whose(answers):
    """answers: [[(token, {token: log-probability})]]. For every shown token, in the order of applied.rows: its number, was it already generated in this answer, was it the token one step before."""
    ids = []; seen = []; same = []
    for x in answers:
        old = set(); was = None
        for tok, r in x: o = sorted(r, key=lambda t: (-r[t], t))[:N]; ids.append(o); seen.append([t in old for t in o]); same.append([t == was for t in o]); old.add(tok); was = tok
    return np.array(ids), np.array(seen), np.array(same)
def places(R, q, W):
    lo, hi, up, w, pcut, mcut, sure = kept(R, q); ids, seen, same = W; Q = w * lo; Q /= np.maximum(Q.sum(1, keepdims=True), 1e-300); c = lo.sum(1)[:, None]; r = np.arange(N)[None]; first, last = R[3], R[4]; before = np.cumsum(Q, 1) - Q; end = (r == c - 1) & (c > 1) & ~up[:, None]
    end &= first == r                                                       # a tie at the last place: no single last token
    after = 1 - before; X = [r == 0, r == 1, r == 2, (r > 2) & (r < 7), r > 6, end & pcut[:, None], end & mcut[:, None], end & ~pcut[:, None] & ~mcut[:, None], (r == c - 2) & (c > 2), after <= .02, after <= .1, after <= .3, before + Q <= .5, (first == r) & (np.minimum(last, c - 1) > r), (last == r) & (first < r), ids >= 32768, ids >= 65536, ids >= 131072, ids % 2 == 1, seen, same]
    return np.array([x & lo for x in X]), Q, sure
def table(R, q, W):
    """(alternatives x tokens) log L(alt)/L(declared) of the returned tokens; names; forbidden tokens"""
    lo, hi, up, w, pcut, mcut, sure = kept(R, q); X, Q, _ = places(R, q, W); n = len(Q); idx = R[2]; at = np.arange(n); shown = idx < N; j = np.minimum(idx, N - 1); tie = (q["topk"].astype(int) == N) & up & (R[1] >= R[0][:, -1] - 1e-6); forb = np.where(shown, ~hi[at, j], ~up) & ~tie; use = sure & shown & lo[at, j]; out = []; names = []
    for name, x in zip(PLACES, X):
        mass = (Q * x).sum(1); own = x[at, j]
        for f in FACT: z = np.log1p(mass * (np.exp(f) - 1)); out.append(np.where(use, own * f - z, 0.)); names.append((name, float(np.exp(f))))
    lq = np.where(lo, np.log(np.maximum(Q, 1e-300)), 0.)
    for g in (.5, .7, .85, .93, 1.07, 1.15, 1.3, 1.5): Z = np.log(1e-300 + (np.where(lo, np.exp(np.maximum(g * lq, -700)), 0)).sum(1)); out.append(np.where(use, (g - 1) * lq[at, j] - Z, 0.)); names.append((PLACES[-1], g))
    return np.array(out), names, forb, dict(X=X, Q=Q, use=use, j=j, lo=lo, lq=lq)
def evidence(L):
    """log10 of the mean over the alternatives, after each token"""
    C = np.cumsum(L, 1); return (np.logaddexp.reduce(C, 0) - np.log(len(L))) / np.log(10), C
def pcdf(k, m):
    if k < 0: return 0.
    if m <= 0: return 1.
    i = np.arange(k + 1); return min(1., float(np.exp(i * np.log(m) - m - np.array([math.lgamma(x + 1) for x in i])).sum()))
def together(Ls):
    """All clients in one test: the same alternative for every client. Ls: one (alternatives x tokens) array per client; token i of each client is read in turn."""
    return evidence(np.stack(Ls, 2).reshape(len(Ls[0]), -1))[0]
def counts(S, n):
    """The simple rivals on the first n tokens, one-sided or two-sided, each at 1 in 1,000: last allowed token, due against came; and the mean log chance (goodness of fit)."""
    X, Q, use, j, lo, lq = (S[k] for k in ("X", "Q", "use", "j", "lo", "lq")); u = use[:n]; end = X[5:8, :n].any(0); d = (Q[:n] * end).sum(1)[u]; came = end[np.arange(n), j[:n]][u].sum(); v = (d * (1 - d)).sum();
    p = 2 * min(pcdf(came, d.sum()), 1 - pcdf(came - 1, d.sum())); m = (Q[:n] * lq[:n]).sum(1); s = np.sqrt(np.maximum((Q[:n] * lq[:n] ** 2).sum(1) - m ** 2, 0)); z = (lq[np.arange(n), j[:n]] - m)[u].sum() / max(np.sqrt((s[u] ** 2).sum()), 1e-9); return p, math.erfc(abs(z) / 2 ** .5), (float(d.sum()), int(came))
def values(R, q, lost=False):
    """The other family: one parameter has another value (the list of cert/applied.py). (alternatives x tokens) log L(alt)/L(declared); 0 where the declared values leave the row open."""
    up, exact, plain = A.law(R, *(q[k] for k in ("T", "topp", "topk", "minp")), "vllm"); use = np.isfinite(up) & (up > 0); own = np.log(np.where(use, up, 1.)); out = []; names = []
    for f in ("T", "topp", "minp", "topk"):
        for e in (range(-6, 7) if f == "topk" else A.REL):
            if not e: continue
            v = dict(q); v[f] = np.where(q[f] > 0, np.clip(q[f] + e, 1, N), 0) if f == "topk" else np.minimum(q[f] * (1 + e / 1.0), 1.) if f == "topp" else q[f] * (1 + e)
            if f != "T" and not (v[f] != q[f]).any(): continue
            _, b, c = A.law(R, *(v[k] for k in ("T", "topp", "topk", "minp")), "vllm")
            for k in A.LEAK:
                with np.errstate(divide="ignore"): x = np.log((1 - k) * b + k * c) - own
                out.append(np.where(use, np.maximum(x, -1e4), 0.)); names.append((f, round(float(e), 4), k))
    return np.array(out), names
def both(Lv, Lp):
    """Half the weight for other values, half for places: log10 evidence after each token. One bound for both."""
    a, b = evidence(Lv)[0], evidence(Lp)[0]; return np.log10(.5 * 10 ** np.clip(a, -300, 300) + .5 * 10 ** np.clip(b, -300, 300))
