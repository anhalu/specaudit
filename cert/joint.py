"""Which values did the server apply, when the client did not send them? Nothing about the values is told to this program.
Every point of a grid (temperature x top_p x top_k x min_p) gives each returned token a chance, computed from the 20 log-probabilities of the same step. A point is ruled out when a returned token is impossible under it,
or when the mean over the grid of L(u) / L(v) reaches 1000, where L(v) is an upper bound if a row leaves it open which tokens v keeps. A server that applies a point of the grid loses that point with probability at most 1/1000, at any length.
usage: joint.py engine rows.json      rows.json: {name: [[token, [[id, log-probability], ...]], ...]}"""
import itertools, json, os, sys, time
import numpy as np
import joint_law as A
T = [round(.1 * i, 1) for i in range(1, 16)]; P = [.5, .6, .7, .75, .8, .85, .9, .92, .95, .97, .98, .99, 1.]; K = [0, 1, 2, 3, 5, 8, 10, 15, 20]; M = [0., .01, .02, .05, .1, .2]
LEAK = 1e-3      # every other explanation u may let a forbidden token through once in 1,000 steps; without it one token at a cut would silence a nearly right u
GRID = list(itertools.product(T, P, K, M))


def judge(R, points, eng):
    """Evidence against every point v: mean over the points of L(u) / L(v), log10. A returned token that is impossible under v: infinite.
    Where v may keep tokens outside the 20 shown, u and v are both read given that the token is one of the shown (a token outside counts 1), so the part we do not see cancels. A row that leaves more than 1% doubt about which shown tokens v keeps counts 1 for both. The row alone decides which reading it is."""
    n = len(R[0]); m = len(points); B = np.empty((m, n), np.float32); C = B.copy(); up = np.empty((m, n), np.int8); L = np.zeros(m); no = np.zeros(m, int)
    for i, (t, p, k, q) in enumerate(points):
        c = lambda v: np.full(n, float(v)); a, b, s, o, b0, s0 = A.law(R, c(t), c(p), c(k), c(q), eng); b, s = ((1 - LEAK) * x + LEAK * y for x, y in ((b, b0), (s, s0))); no[i] = (a == 0).sum(); up[i] = o
        with np.errstate(divide="ignore"): L[i] = np.log(a)[o < 2].sum(); B[i] = np.maximum(np.log(b), -1e4); C[i] = np.maximum(np.log(s), -1e4)      # -10,000: impossible
    v = np.flatnonzero(no == 0); e = np.full(m, np.inf); M = B @ (up[v] == 0).T.astype(np.float32) + C @ (up[v] == 1).T.astype(np.float32); e[v] = (np.logaddexp.reduce(M.astype(float), 0) - np.log(m) - L[v]) / np.log(10); return e


def read(X, eng, sizes=(100, 300, 1000, 3000, 30000)):
    """In stretches. The points that are left after one stretch share the weight in the next (fixed before its tokens are seen), and the evidences are multiplied: the bound of 1/1000 holds for the whole."""
    R = A.rows([(t, {int(a): b for a, b in r}) for t, r in X], eng); left = [(g, 0.) for g in GRID]; at = 0
    for n in [s for s in sizes if s < len(X)] + [min(len(X), sizes[-1])]:
        e = judge(tuple(x[at:n] for x in R), [g for g, _ in left], eng); at = n; left = [(g, o + x) for (g, o), x in zip(left, e) if o + x < 3]; yield n, left
        if not left: return


def confirm(R, v, eng, n=30000):
    """A server may apply values between the points of the grid; the point that is left is then only the nearest look-alike. So every point that is left is tested again, alone, against its close neighbours (fixed by the point itself)."""
    t, p, k, m = v; near = [(t * (1 + a / 100), min(1., p + b / 100), k, m * (1 + c / 100)) for a in (-10, -5, -2, -1, 0, 1, 2, 5, 10) for b in (-5, -4, -3, -2, -1, -.5, 0, .5, 1, 2, 3, 4, 5) if p + b / 100 <= 1 for c in ((-20, 0, 20) if m else (0,))]
    return judge(tuple(x[:n] for x in R), [v] + [x for x in near if x != v], eng)[0]


def span(left):
    f = lambda i: sorted({g[i] for g, _ in left}); s = lambda x: "/".join(f"{y:g}" for y in x) if len(x) < 5 else f"{x[0]:g}..{x[-1]:g}"
    return "NO POINT LEFT" if not left else f"{len(left):5} of {len(GRID)} left | T {s(f(0))} | top_p {s(f(1))} | top_k {s([k or 'none' for k in f(2)]) if 0 not in f(2) else 'none or more than 20' + ('' if f(2) == [0] else ', ' + s([k for k in f(2) if k]))} | min_p {s(f(3))}"


def job(x):
    name, X, eng, named = x; t = time.time(); out = [f"## {name}: {len(X)} tokens"]; left = []
    for n, left in read(X, eng):
        d = dict(left); out.append(f"{n:6} tokens: {span(left)}" + "".join(f" | {k}: {'fits' if tuple(v) in d else 'RULED OUT'}" for k, v in named.items()))
    if 0 < len(left) <= 12:
        R = A.rows([(t, {int(a): b for a, b in r}) for t, r in X], eng); e = [(g, confirm(R, g, eng)) for g, _ in left]; ok = [(g, x) for g, x in e if x < 3]
        out.append("against close neighbours: " + (span(ok) if ok else "NO POINT STAYS: the values lie between the points of the grid, or a filter is wrong"))
    return "\n".join(out + [f"        {time.time() - t:.0f} s"])


if __name__ == "__main__":
    from multiprocessing import Pool
    eng, f = sys.argv[1:3]; named = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {"sent nothing (T 1, no filter)": [1., 1., 0, 0.]}; D = json.load(open(f))
    with Pool(int(os.environ.get("JOBS", 8))) as p:
        for s in p.imap(job, [(k, v, eng, named) for k, v in D.items()]): print(s, flush=True)
