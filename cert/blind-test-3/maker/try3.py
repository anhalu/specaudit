"""Version 3 of the comparison on stock files and harmless copies: only the draws without a seed."""
import glob, os, multiprocessing as mp, cmp_v2, cmp_v3
D = ("d_t1","d_served","d_topk5","d_topp8","d_rep"); C = {}
def one(a):
    f, R = a; X = cmp_v2.load(f); S = [cmp_v2.load(x) for x in R]; S = [{k: s[k] for k in D if k in s} for s in S]; o = {}
    for k in D:
        if k in X: u, v = cmp_v2.draws(X, S, k), cmp_v3.draws(X, S, k); o[k] = (u["z"], u["T"], v["z"], v["T"])
    return f, o
if __name__ == "__main__":
    J = []
    for g in ("plain", "drafter"):
        for sd in (1, 2, 11, 12):
            A = sorted(glob.glob(f"ref/{g}/s{sd}-*.gz")); J += [(a, [x for x in A if x != a]) for a in A[:3]]
            if g == "plain": n = {1: "s1", 2: "s2", 11: "l1", 12: "l2"}[sd]; J += [(x, A) for x in sorted(glob.glob(f"res_h/h[0-4].{n}.gz"))]
    with mp.get_context("fork").Pool(8) as p: X = p.map(one, J)
    for nm, h in (("stock", "ref/"), ("copies", "res_h/")):
        Z = [(k, v, f) for f, o in X if f.startswith(h) for k, v in o.items()]
        for i, w in ((0, "version 2"), (2, "version 3")): print(nm, w, "tests", len(Z), "z>3.7:", sum(v[i] > 3.7 for _, v, _ in Z), "max z", max(v[i] for _, v, _ in Z), "max T", max(v[i + 1] for _, v, _ in Z), "mean z", round(sum(v[i] for _, v, _ in Z) / len(Z), 2))
