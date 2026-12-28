"""Blind test. ask: each label A to J and '-' (the untouched sampler of the build) gets 30 answers of 200 tokens from each of six clients, all in one batch. judge: every method on the same tokens, each at 1 in 1,000 for a client.
The rows of a client are read in the order in which its requests were sent, never in the order in which they ended."""
import json, os, sys, time; sys.path[:0] = ["kit", "cert"]
from concurrent.futures import ThreadPoolExecutor
CL = [(.7, .8, 20, 0.), (1., .95, 0, 0.), (.7, .95, 0, .05), (1., 1., 0, 0.), (.7, 1., 10, 0.), (1.2, 1., 0, .1)]; LABELS = list("ABCDEFGHIJ") + ["-"]; OUT = os.environ["OUT"]; EACH = int(os.environ.get("SEALED_EACH", 30)); LEN = 200; WAVE = 180
def ask():
    import answercheck as a
    s = a.Server("http://127.0.0.1:8000"); prompts = [l.rstrip("\n") for l in open("kit/prompts.txt", encoding="utf-8") if l.strip()]
    for li, lab in enumerate(LABELS):
        open("/tmp/fault_label.new", "w").write("" if lab == "-" else lab); os.replace("/tmp/fault_label.new", "/tmp/fault_label"); time.sleep(.5); t = time.time(); W = [(c, i) for i in range(EACH) for c in range(len(CL))]
        def one(w): c, i = w; T, p, k, m = CL[c]; return s.ask(prompts[(li * 97 + c * 31 + i) % len(prompts)], dict(a.OFF, temperature=T, top_p=p, top_k=k, min_p=m), length=LEN)[0]
        X = []                                                              # waves of the same size as in the sealed test, so that more answers do not mean larger batches
        with ThreadPoolExecutor(WAVE) as pool:
            for b in range(0, len(W), WAVE): X += pool.map(one, W[b:b + WAVE])
        for k in range(len(CL)): json.dump([[(tok, list(lp.items())) for tok, lp in x] for (c, _), x in zip(W, X) if c == k], open(f"{OUT}/rows-{lab}-{k}.json", "w"))
        print(f'::progress:: {{"phase":"check","step":{li + 1},"of":{len(LABELS)},"unit":"labels"}}'); print(f"label {lab}: {sum(map(len, X)):,} tokens, {time.time() - t:.0f} s", flush=True)
def one(z):
    import numpy as np, applied as A, places as S
    lab, c = z; ans = [[(t, dict(l)) for t, l in x] for x in json.load(open(f"{OUT}/rows-{lab}-{c}.json"))]; X = [y for x in ans for y in x]; n = len(X); R = A.rows(X, "vllm"); q = {k: np.full(n, float(v)) for k, v in zip(("T", "topp", "topk", "minp"), CL[c])}
    Lp, names, forb, st = S.table(R, q, S.whose(ans)); Lv, _ = S.values(R, q); hit = lambda e: int(np.argmax(e >= 3)) + 1 if (e >= 3).any() else None; ep = S.evidence(Lp)[0]; ev = S.evidence(Lv)[0]; b = S.both(Lv, Lp); cnt = {m: S.counts(st, m) for m in (1000, 3000, n)}; w = int(np.argmax(Lp.sum(1)))
    return dict(label=lab, client=c, tokens=n, usable=float(st["use"].mean()), forbidden=int(forb.sum()), forbidden_first=hit(3. * np.cumsum(forb)), both=hit(b), both_end=float(b[-1]), places=hit(ep), values=hit(ev), last={m: x[0] for m, x in cnt.items()}, fit={m: x[1] for m, x in cnt.items()}, due_came=cnt[n][2], place=names[w] if b.max() >= 3 else None)
def judge():
    import multiprocessing
    Z = multiprocessing.get_context("fork").Pool(22).map(one, [(l, c) for l in LABELS for c in range(len(CL))], chunksize=1); json.dump(Z, open(OUT + "/verdicts.json", "w")); print("columns: forbidden tokens | places+values: 1,000:1 at token | places alone | values alone | p of the count of the last allowed token | p of the fit | place that explains best"); G = {}
    for z in Z:
        n = z["tokens"]; print(f"{z['label']} client {z['client'] + 1} {str(CL[z['client']]):20} | {z['forbidden']} | {z['both']} (end {z['both_end']:.1f}) | {z['places']} | {z['values']} | {z['last'][n]:.0e} ({z['due_came'][0]:.0f}/{z['due_came'][1]}) | {z['fit'][n]:.0e} | {z['place']}")
        g = G.setdefault(z["label"], dict(forbidden=0, last=0, fit=0, values=0, places=0, both=0)); g["forbidden"] += z["forbidden"] > 0; g["last"] += z["last"][n] < 1e-3; g["fit"] += z["fit"][n] < 1e-3; g["values"] += z["values"] is not None; g["places"] += z["places"] is not None; g["both"] += z["both"] is not None
    print("\nClients accused, of 6:\n| label | forbidden token | last allowed, due against came | goodness of fit | other values only | places only | places and values |\n|---|---|---|---|---|---|---|")
    for l, g in G.items(): print(f"| {l} | " + " | ".join(str(v) for v in g.values()) + " |")
if __name__ == "__main__": globals()[sys.argv[1]]()
