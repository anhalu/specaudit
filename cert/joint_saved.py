"""Is the point that the client sent still left at the end? top_k above 20 counts as none: a row shows 20 scores."""
import json, re, sys, multiprocessing, joint as J
def one(z):
    f, c, X = z; g = lambda n, d: float((re.search(n + r" ([\d.]+)", c) or [0, d])[1]); p = (g("T", 1), g("top_p", 1), int(g("top_k", 0)), g("min_p", 0)); p = p if p[2] <= 20 else (p[0], p[1], 0, p[3])
    out = None
    for n, left in J.read(X, "vllm"):
        if out is None and p not in dict(left): out = n
        last = len(left)
    R = J.A.rows([(t, {int(a): b for a, b in r}) for t, r in X], "vllm"); ok = [g for g, _ in left if J.confirm(R, g, "vllm") < 3] if last <= 12 else None; short = lambda L: J.span([(g, 0) for g in L]).split("left | ")[-1]
    return f"{f:8} {c:42} {len(X):6} tokens | sent {p} | {'RULED OUT by %d tokens' % out if out else 'kept'} | {last} left | after the neighbours {'-' if ok is None else str(len(ok)) + ': ' + short(ok)}"
if __name__ == "__main__":
    W = [(f, c, X) for f in sys.argv[1:] for c, X in json.load(open(f + ".json")).items()]
    with multiprocessing.get_context("fork").Pool(14) as p: print("\n".join(p.imap(one, W)))
