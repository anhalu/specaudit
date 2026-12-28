"""Repeats on the same server, by kind: copies 7 to 11 (s1 against s1b), and stock pairs."""
import glob, cmp, collections, multiprocessing as mp
def one(a):
    n, x, y = a; X, Y = cmp.load(x), cmp.load(y); c = {}; q = 0
    for k in X:
        if k.startswith(("d_", "w_")): continue
        d = [cmp.pair(X[k][r], Y[k][r])[1] > 0 for r in X[k] if r in Y.get(k, {})]; c[k] = (sum(d), len(d)); q += sum(d)
    return n, q, sum(v[1] for v in c.values()), c
if __name__ == "__main__":
    R = sorted(glob.glob("ref/drafter/s1-*.json.gz")); J = [(f"copy {i}", f"res_h/h{i}.s1.gz", f"res_h/h{i}.s1b.gz") for i in range(7, 12)] + [(f"stock {i},{i+1}", R[i], R[i + 1]) for i in range(len(R) - 1)]
    with mp.get_context("fork").Pool(7) as p: X = p.map(one, J)
    for n, q, m, c in X: print(n, "requests that differ", q, "of", m, "| again", c["again"], "againz", c["againz"], "| most", sorted(((v[0], k) for k, v in c.items()), reverse=True)[:7])
