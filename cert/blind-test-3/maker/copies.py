"""The 12 harmless copies, judged by the present comparison: kinds that differ in both runs, broken rules, and whether the same requests give the same answers again as often as on stock."""
import glob, json, os, multiprocessing as mp, cmp, harmless
refs = lambda g, sd: sorted(glob.glob(f"ref/{g}/s{sd}-*.json.gz"))
def one(i):
    g = harmless.H[i][0]; o = f"res_h/h{i}"; J = {n: cmp.judge(f"{o}.{n}.gz", refs(g, sd))["kinds"] for n, sd in (("s1", 1), ("s2", 2), ("l1", 11), ("l2", 12))}; c = {}
    hz = lambda n: sum("hazard" in v for v in J[n].values()); oth = {n: {k: {a: b for a, b in v.items() if a not in ("hazard", "hazard0", "p", "n", "d")} for k, v in J[n].items()} for n in J}; oth = {n: {k: v for k, v in x.items() if v} for n, x in oth.items()}
    A, B = cmp.load(o + ".s1.gz"), cmp.load(o + ".s1b.gz"); R = [cmp.load(x) for x in refs(g, 1)[:3]]
    def rate(X, Y):
        n = d = 0
        for k in X:
            if k.startswith(("d_", "w_")): continue
            for r in X[k]:
                if r in Y.get(k, {}): a, b, _ = cmp.pair(X[k][r], Y[k][r]); n += a; d += b
        return d, n
    return i, g, harmless.H[i][3], (hz("s1"), hz("s2")), oth, rate(A, B), rate(R[0], R[1]), rate(R[1], R[2])
if __name__ == "__main__":
    I = [i for i in range(12) if os.path.exists(f"res_h/h{i}.json")]
    with mp.get_context("fork").Pool(7) as p:
        for x in p.imap(one, I): print("copy", x[0], x[1], "text changes" if x[2] else "text stays", "| kinds with other seeded text", x[3], "| other effects", {n: v for n, v in x[4].items() if v}, "| again on the same server: differs %d of %d tokens; stock against stock %d of %d, %d of %d" % (*x[5], *x[6], *x[7]))
