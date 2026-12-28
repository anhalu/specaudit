"""Why some settings on vLLM 0.33.0 and 0.34.0 keep the last allowed token (prompts 411, 213, 120 on 0.33.0; 287 on both).
The stand-alone top-p part of vllm/v1/sample/ops/topk_topp_triton.py is repeated here in 32-bit numpy, step by step, for a row in which min_p has left only two tokens. The GPU itself is not used.
Arguments: that file of 0.33.0, that file of 0.34.0, the folder with the saved runs."""
import collections, glob, gzip, hashlib, json, math, re, sys
from multiprocessing import Pool
import numpy as np
np.seterr(all="ignore"); f = np.float32; BLOCK, VOCABULARY = 8192, 151936; INF = float("inf")


def part(source):
    """The stand-alone top-p part and the final mask of the source, and the table of 200 sigmas that it uses."""
    text = open(source).read(); a = text.index("#### STANDALONE TOP-P SAMPLING ####"); table = next(x for x in (re.findall(r"-?\d+\.\d+", m) for m in re.findall(r"\[([^\[\]]*)\]", text)) if len(x) == 200)
    return text[a:text.index("num_kept += tl.sum(duplicate_keep_mask)", a)], [float(x) for x in table]


def kernel(row, p, table):
    """(tokens that stay, where the search starts, what the final guard does)"""
    block = row[:BLOCK]; block = block[np.isfinite(block)]; n = len(block)                 # zeroth pass: mean and spread from the first block of token ids only
    mean = f(block.sum() / n) if n else f(0); square = f((block * block).sum() / n) if n else f(0); spread = np.sqrt(max(f(square - mean * mean), f(0))); top = f(mean + spread * f(10))
    finite = row[np.isfinite(row)]; prob = np.exp(row - top); total = prob.sum(dtype=f); prob = prob / total                                     # first pass
    sigma = f(table[max(0, min(int(f(p) * f(200)), 199))]); sigma = f(sigma + abs(sigma) * f(-.25)); limit = f(np.exp(f(mean + spread * sigma) - top) / total); above = prob[prob > limit]      # second pass: "outliers"
    high, low = f(np.exp(finite.max() - top) / total), f(np.exp(finite.min() - top) / total); outliers = above.sum(dtype=f) > f(p)
    if outliers: low = limit
    buffer = above if outliers else prob; steps = 0
    while True:                                                                             # third pass: the search
        pivot = f((high - low) * f(.5) + low); on = buffer > pivot; share = buffer[on].sum(dtype=f); least = buffer[on].min() if on.any() else f(1); same = int((buffer[on] == least).sum()) if on.any() else 0
        if share >= f(p) and share - least * same < f(p): break
        if share > f(p): low = pivot
        elif share < f(p): high = pivot
        steps += 1
        if high - low < 1e-9 or steps >= 18: pivot = f((high + low) / f(2)); break
    start = "outlier limit" if outliers else "smallest survivor"; cut = f(np.log(f(pivot * total)) + top)
    if not cut < finite.max(): return list(np.flatnonzero(np.isfinite(row))), start, "guard skips the mask"
    stay = row > cut; equal = f(np.log(f(least * total)) + top); keep = same - int(f(share - f(p)) / least)
    if keep < same: twice = np.flatnonzero(np.abs(row - equal) < 1e-9); stay[twice[max(keep, 0):]] = False
    return list(np.flatnonzero(stay)), start, "mask applied"


def lines(z):
    """First-token rows of the four prompts in the saved mixed traffic."""
    name, file = z; out = []
    for client, i, p, start, end, x in json.load(gzip.open(file)):
        if i in (411, 213, 120, 287) and not isinstance(x, str): r = sorted(((v, t) for t, v in map(tuple, x[0][1])), reverse=True); out.append((i, name, tuple((t, round(v - r[0][0], 3)) for v, t in r[:3])))
    return out


if __name__ == "__main__":
    a, b, runs = sys.argv[1:]; A, B = part(a), part(b); table = A[1]
    print("1. THE SOURCE"); [print(f"   {v}: sha256 {hashlib.sha256(open(x, 'rb').read()).hexdigest()[:16]}, stand-alone top-p part and final mask {hashlib.sha256(q[0].encode()).hexdigest()[:16]}") for v, x, q in (("0.33.0", a, A), ("0.34.0", b, B))]
    print("   the part is the same in both:", A == B, "| the guard `if not (final_pivot < max_logit)` is in it:", "if not (final_pivot < max_logit)" in A[0])

    print("\n2. EMULATION: two survivors, top_p 0.95, 160 heights of the row (best score 12 to 31.875 before the temperature)")
    cases = [("411, equal scores", .7, {5711: 0, 1083: 0}), ("411, 0.125 apart", .7, {5711: 0, 1083: -.125}), ("213, equal scores", .7, {16262: 0, 13: 0}), ("213, 0.125 apart", .7, {16262: 0, 13: -.125}), ("120, equal scores", 1., {13: 0, 11: 0}), ("120, 0.125 apart", 1., {11: 0, 13: -.125}),
             ("287 on 0.33.0 (T 0.8), ids 9759, 31340", .8, {9759: 0, 31340: -.5}), ("287 on 0.34.0 (T 0.7), ids 9759, 31340", .7, {9759: 0, 31340: -.5}), ("287 if the best id were 759", .7, {759: 0, 31340: -.5}), ("442, a setting that loses the token", .7, {11: 0, 566: -.75})]
    for name, T, two in cases:
        seen = collections.Counter()
        for height in np.arange(12, 32, .125):
            row = np.full(VOCABULARY, -INF, f)
            for t, x in two.items(): row[t] = f(f(height + x) / f(T))
            stay, start, guard = kernel(row, .95, table); seen["KEPT" if len(stay) == 2 else "lost" if len(stay) == 1 else f"{len(stay)} stay", f"search starts at the {start}", guard] += 1
        print(f"   {name:41s}", "; ".join(f"{k[0]} in {n} of 160 ({k[1]}, {k[2]})" for k, n in seen.items()))

    print("\n3. SAVED SETTINGS THAT KEEP THE TOKEN IN LARGE BATCHES (160 requests), from result.json; `due` = expected number of the token if it is never lost")
    R = {t: json.load(open(sorted(glob.glob(f"{runs}/*-sa-{t}/kit/result.json"))[-1])) for t in ("un17", "un27", "un28", "un29", "un30", "un31", "un32", "un33", "un34")}; low = collections.Counter()
    for t in R:
        c = R[t]["counts"]
        for where in ("alone", "small", "large"):
            for x in R[t]["findings"][where]:
                if "lost" in x and "+" in x["name"]: q = {int(k): math.exp((v - max(x["row"].values())) / x["p"]["temperature"]) for k, v in x["row"].items()}; low[min(k for k, w in q.items() if w >= x["p"]["min_p"]) < BLOCK] += 1
        if t not in ("un33", "un34"): continue
        for name in ("min_p + top_p", "min_p + top_p + top_k"):
            lost = {x["prompt"]: x for x in R[t]["findings"]["large"] if x["name"] == name and "lost" in x}; placed = c["large"]["placed"][name]; kept = [s for s in c["settings"] if s["name"] == name and s["prompt"] not in lost]
            if kept: print(f"   {R[t]['version']}, {name}: kept", "; ".join(f"prompt {s['prompt']}, token {s['token']}, T {s['p']['temperature']}, min_p {s['p']['min_p']:.4f}" for s in kept), f"| together due {placed['due'] - sum(x['due'] for x in lost.values()):.1f}, came {placed['came'] - sum(x['came'] for x in lost.values())}")
    half = 160 * .5; two = lambda gap, T: 160 * math.exp(-gap / T) / (1 + math.exp(-gap / T))
    print(f"   calculated from equal scores (411, 213, 120: half of 160 each) and 0.5 apart (287): 0.33.0 without top_k {2 * half + two(.5, .8):.1f}, with top_k {half:.1f}; 0.34.0 {two(.5, .7):.1f}")
    print("   min_p of a setting is the root of the product of the last allowed and the next weight. With the last allowed token 0.125 below the best: " + ", ".join(f"{n}: {math.exp((-.125 + x) / 2 / T):.4f}" for n, T, x in ((411, .7, -.5), (213, .7, -.625), (120, 1, -1.375))) + f"; 287 with 0.5: {math.exp((-.5 - 1.375) / 2 / .8):.4f}")
    print(f"   lost settings of nine releases, all batch sizes: {low[True]} with a survivor below id {BLOCK}, {low[False]} without")

    print("\n4. FIRST-TOKEN ROWS OF THE SAME PROMPTS IN OTHER SAVED RUNS (mixed traffic on 0.35.0 and 0.26.0): (token id, score below the best); the rows of the kept settings themselves are not saved")
    with Pool(16) as pool: seen = collections.Counter(x for out in pool.imap_unordered(lines, [(v, x) for v, t in (("0.35.0", "mx35"), ("0.26.0", "mx26")) for x in glob.glob(sorted(glob.glob(f"{runs}/*-sa-{t}/mixed.json"))[-1].rsplit("/", 1)[0] + "/raw-*.gz")], 1) for x in out)
    for (i, v, r), n in sorted(seen.items()): print(f"   prompt {i} on {v}: {n} x", r)
