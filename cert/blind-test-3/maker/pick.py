"""Applies cert/BLIND5_RULES.md in the order of the list. pick.py tasks <how many for each place> | pick.py state"""
import ast, collections, glob, json, os, re, sys
H = os.path.dirname(os.path.abspath(__file__)); L = json.load(open(H + "/order.json")); S = "/usr/local/lib/python3.14/dist-packages/"; PL = ("outside", "inside", "drafter"); GR = dict(outside="plain", inside="plain", drafter="drafter")
def hits(g):
    h = collections.defaultdict(set)
    for f in glob.glob(f"{H}/cov/{g}/*.json"):
        for a, n in json.load(open(f)): h["vllm/" + a].add(n)
    return h
def kernels(g):   # names of functions of kernels that were compiled, and all kernel functions they call
    run = {x.strip()[:-4] for x in open(f"{H}/cov/{g}.kernels")}; F = {}
    for f in {m["file"] for m in L}:
        for n in ast.walk(ast.parse(open(S + f).read())):
            if isinstance(n, ast.FunctionDef): F.setdefault(n.name, []).append((f, n, any("jit" in ast.unparse(d) for d in n.decorator_list)))
    todo = [x for x in run if any(j for _, _, j in F.get(x, []))]; seen = set()
    while todo:
        x = todo.pop()
        if x in seen: continue
        seen.add(x); [todo.append(c.func.id) for f, n, j in F[x] for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and any(q[2] for q in F.get(c.func.id, []))]
    return {(f, x) for x in seen for f, _, j in F[x] if j}, {(f, n) for n, v in F.items() for f, _, j in v if j}
def early():   # position -> reason a or b, or None
    R = {}; hk = {g: (hits(g), *kernels(g)) for g in ("plain", "drafter")}; T = {}; HD = {}
    for f in {m["file"] for m in L}: b = open(S + f, "rb").read(); T[f] = (b, ast.dump(ast.parse(b)))
    for i, m in enumerate(L):
        h, run, allk = hk[GR[m["place"]]]; fn = m["fn"].split(".")[-1]
        if (m["file"], fn) in allk: ok = (m["file"], fn) in run
        else:
            a, z = m["st"]; txt = T[m["file"]][0]; head = z if m["op"] in ("drop_statement", "double_statement", "swap_order", "state_not_updated") or z - a < 1 else None
            ok = bool(h[m["file"]] & set(range(a, z + 1))) if head else bool(h[m["file"]] & (set(range(m["line"], m["line"] + 1 + m["old"].count("\n"))) | {a}))
        R[i] = None if ok else "not run"
    return R, T
def static(m, T):
    b, d = T[m["file"]]; n = b[:m["a"]] + m["new"].encode() + b[m["z"]:]
    try: x = ast.dump(ast.parse(n)); compile(n, m["file"], "exec")
    except SyntaxError: return "no change"
    return "no change" if x == d else None
def decide(r):   # one result of the driver -> (kept?, reason or evidence)
    if "maker_error" in r: return None, "maker error"
    if r.get("drop"): return False, r["drop"]
    C = r.get("confirm") or []
    if len(C) != 2: return None, "not finished"
    ev = []; one = [c.get("seeded") for c in C]; law = [c.get("law") for c in C]
    for x in one + law:
        if x and (x["server_errors"] or x["no_answer"]): return False, "crashes"
    if all(law):
        a, b = (x["kinds"] for x in law)
        for k in set(a) & set(b):
            if k.startswith("d_"): t = min(a[k].get("T", 0), b[k].get("T", 0)); t >= .01 and ev.append(("T", t, k, "counts of first tokens drawn without a seed"))
            for s in set(a[k].get("law", {})) & set(b[k].get("law", {})):
                u, v = a[k]["law"][s]["shift"], b[k]["law"][s]["shift"]; u * v > 0 and min(abs(u), abs(v)) >= .01 and ev.append(("T", min(abs(u), abs(v)), k, "drawn tokens against the documented law: " + s))
    if all(one):
        a, b = (x["kinds"] for x in one); noise = {"t1", "chatz", "t07"} <= set(r["screen"]["kinds"])   # other random numbers move every seeded answer: then a first difference is no size
        for k in set(a) & set(b):
            for nm in ("broken", "fields"):
                for s in set(a[k].get(nm, {})) & set(b[k].get(nm, {})): t = min(x[k][nm][s][0] - x[k][nm][s][1] for x in (a, b)); t >= .01 and ev.append(("R", round(t, 4), k, ("rule broken: " if nm == "broken" else "field differs for the same tokens: ") + s))
            if "repeat" in a[k] and "repeat" in b[k]: t = min(x[k]["repeat"][0] / x[k]["repeat"][1] - x[k]["repeat"][2] for x in (a, b)); t >= .01 and ev.append(("R", round(t, 4), k, "the same request with the same seed gives another answer"))
            if not noise and "hazard" in a[k] and "hazard" in b[k]: t = min((x[k]["hazard"] - x[k]["hazard0"]) / 2 for x in (a, b)); t >= .01 and ev.append(("T", round(t, 4), k, "first differences of seeded answers, half of the rate: a lower bound"))
    return (True, sorted(ev, key=lambda e: -e[1])) if ev else (False, "below 1%")
def walk(Q=8):   # strictly in order; stops for a place at the first position without a result
    E, T = early(); kept = {p: [] for p in PL}; drop = {p: collections.Counter() for p in PL}; full = {}; wait = {}; st = set(); fn = collections.Counter(); log = {}
    for i, m in enumerate(L):
        p = m["place"]
        if p in wait: continue
        if E[i]: why = E[i]
        elif static(m, T): why = "no change"
        elif len(kept[p]) >= Q: why = "place full"
        elif (m["file"], *m["st"]) in st or fn[m["file"], m["fn"]] >= 2: why = "same statement"
        else:
            f = f"{H}/res/{i:05d}.json"
            if not os.path.exists(f): wait[p] = i; continue
            k, why = decide(json.load(open(f)))
            if k is None: wait[p] = i; continue
            if k: kept[p].append(i); st.add((m["file"], *m["st"])); fn[m["file"], m["fn"]] += 1; log[i] = why; continue
            if os.path.exists(f"{H}/over.json"):   # start tells it: added later by the final starts
                pass
        drop[p][why] += 1; log[i] = why
        if why == "place full": full.setdefault(p, i)
    return kept, drop, wait, log
if __name__ == "__main__":
    if sys.argv[1] == "tasks":
        E, T = early(); n = int(sys.argv[2]); c = collections.Counter(); O = dict(plain=[], drafter=[]); s = collections.Counter()
        for i, m in enumerate(L):
            s[m["place"], E[i]] += 1
            if c[m["place"]] < n and not E[i] and not static(m, T): c[m["place"]] += 1; O[GR[m["place"]]].append(i)
        for g, v in O.items(): json.dump(v, open(f"{H}/tasks_{g}.json", "w"))
        print(dict(s)); print({g: (len(v), v[-1]) for g, v in O.items()})
    else:
        kept, drop, wait, log = walk(); print("kept", {p: len(v) for p, v in kept.items()}, "| waits at", wait); [print(p, dict(d)) for p, d in drop.items()]
        r = [json.load(open(f)) for f in glob.glob(H + "/res/*.json")]; print("results", len(r), collections.Counter(str(decide(x)[1])[:20] if not decide(x)[0] else "KEPT" for x in r).most_common())
