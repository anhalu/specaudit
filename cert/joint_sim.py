"""Prediction a (simulated right servers) and d (values off the grid). Rows of the arm without a filter."""
import json, sys, numpy as np, joint as J, joint_law as A
X = list(json.load(open(sys.argv[1])).values())[0]; r = np.random.default_rng(int(sys.argv[2])); what = sys.argv[3]
R = A.rows([(t, {int(a): b for a, b in q}) for t, q in X], "vllm"); lp, own, idx, first, last = R; N = 20
def outcomes(rows):                                                     # every row 21 times: token at rank 0..19, or outside
    n = len(rows); l = np.repeat(lp[rows], N + 1, 0); j = np.tile(np.arange(N + 1), n); o = np.where(j < N, l[np.arange(len(l)), np.minimum(j, N - 1)], l[:, -1] - 1); return l, o, j, np.repeat(first[rows], N + 1, 0), np.repeat(last[rows], N + 1, 0)
def draw(p): c = np.cumsum(p, 1); return (r.random((len(p), 1)) * c[:, -1:] > c).sum(1)
if what == "bound":                                                     # 500 servers, 300 rows each, against a tenth of the grid
    rows = r.choice(len(X), 300, False); S = outcomes(rows); pts = [J.GRID[i] for i in r.choice(len(J.GRID), 1000, False)]; true = (1., 1., 0, 0.); pts = [true] + [p for p in pts if p != true]; q = lambda v: np.full(len(S[0]), float(v))
    T = np.array([np.maximum(np.log(np.maximum(A.law(S, *(q(z) for z in p), "vllm")[2] * (1 - J.LEAK) + J.LEAK * A.law(S, *(q(z) for z in p), "vllm")[5], 1e-300)), -1e4) for p in pts], np.float32).reshape(len(pts), 300, 21); a = A.law(S, *(q(z) for z in true), "vllm"); assert (a[3] == 1).all(); own_ = np.log(a[0]).reshape(300, 21)
    P = np.exp(lp[rows]); P = np.concatenate([P, np.maximum(0, 1 - P.sum(1, keepdims=True))], 1); bad = 0; top = -9
    for _ in range(500): j = draw(P); g = np.arange(300); e = (np.logaddexp.reduce(T[:, g, j].sum(1).astype(float)) - np.log(len(pts)) - own_[g, j].sum()) / np.log(10); bad += e >= 3; top = max(top, e)
    print(f"right servers at T 1 without a filter: {bad} of 500 lose the true point; largest evidence 10^{top:.2f}")
else:
    t, p = map(float, what.split(",")); keep = r.permutation(len(X))[:30000]; w = np.exp((lp[keep] - lp[keep, :1]) / t); Z = w.sum(1); c = np.cumsum(w, 1) - w; ok = c < p * Z[:, None]; j = draw(w * ok)
    Y = [(None, None)] * len(keep); Q = (lp[keep], lp[keep][np.arange(len(keep)), j], j, first[keep], last[keep]); left = [(g, 0.) for g in J.GRID]; at = 0
    for n in (1000, 3000, 30000):
        e = J.judge(tuple(x[at:n] for x in Q), [g for g, _ in left], "vllm"); at = n; left = [(g, o + x) for (g, o), x in zip(left, e) if o + x < 3]; print(f"drawn at T {t}, top_p {p}: {n:6} tokens: {J.span(left)}")
        if not left: break
    e = [(g, J.confirm(Q, g, 'vllm')) for g, _ in left[:12]]; ok = [g for g in e if g[1] < 3]; print('   against close neighbours:', J.span(ok) if ok else 'NO POINT STAYS', ['10^%.1f' % x for _, x in e])
