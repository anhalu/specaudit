"""Which entries are kept if some kept ones are dropped after the final starts? next5.py <positions>"""
import json, multiprocessing as mp, os, sys, pick
out = [int(x) for x in sys.argv[1:]]; ER = pick.early(); I = [i for i in range(6000) if not ER[0][i]]; L = pick.L
def stat(i): return pick.static(L[i], ER[1])
if __name__ == "__main__":
    with mp.get_context("fork").Pool(24) as p: ST = dict(zip(I, p.map(stat, I, 20)))
    n = 0; st = set(); fn = {}; K = []
    for i in range(6000):
        m = L[i]
        if m["place"] != "drafter" or ER[0][i] or ST[i]: continue
        a = (m["file"], *m["st"]); q = (m["file"], m["fn"])
        if a in st or fn.get(q, 0) >= 2: continue
        f = f"res/{i:05d}.json"
        if not os.path.exists(f): n += 1; n <= 12 and print("no result", i, m["fn"], m["op"], repr(m["old"][:60]), repr(m["new"][:60])); continue
        k, w = pick.decide(json.load(open(f)))
        if i in out: k, w = False, "crashes"
        if k is None: print("undecided", i, w)
        if k: K.append(i); st.add(a); fn[q] = fn.get(q, 0) + 1; print("kept", i, m["fn"], w[0]); 
    print(K, "without a result", n)
