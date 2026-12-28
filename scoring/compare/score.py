"""k runs a side, read by kit/compare.py; one line of JSON. python3 score.py <folder of compare.py> <data> <k> <x> <y> <most> [rows|all|text] [plant]
Every choice of disjoint runs if there are at most <most>, else that many drawn with a fixed seed. Beside the share of the choices it counts ORIGINAL RUNS: in how many different runs of the new side a choice was called, and a
split of all runs into sides that share no run (blocks), which are independent trials. plant: a fault put into the new side, see PLANTS."""
import copy, glob, itertools, json, math, os, random, sys, tempfile
from collections import Counter
sys.path.insert(0, sys.argv[1]); import compare as C
data, k, x, y, N = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]); only = (sys.argv[7:] or ["rows"])[0]; plant = (sys.argv[8:] or [None])[0]; only = None if only == "all" else only
# (value, endpoint or None for all, kinds of requests, does a token come that cannot come?)
PLANTS = {"presence-chat": ("presence_penalty", "chat", ("request", "differs", "default"), False), "presence-differs-only": ("presence_penalty", None, ("differs",), False), "presence-all": ("presence_penalty", None, ("request", "differs", "default"), False),
          "min_p-chat-ignored": ("min_p", "chat", ("request", "differs"), True), "min_p-all-ignored": ("min_p", None, ("request", "differs"), True), "logit_bias-chat": ("logit_bias", "chat", ("request", "differs"), True)}


def files(s): return sorted(glob.glob(os.path.join(data, s, "*", "check.json")))


def load(f, planted):
    if not planted: return C.load(f, only)
    v, e, who, sure = PLANTS[plant]; d = json.load(open(f))
    for g in d["groups"]:
        if g["value"] == v and g["near"] != "-" and g["who"] in who and e in (None, g["endpoint"]) and g["state"] != "not tested":
            g.update(state="wrong", seen="9 of 600 tokens cannot come with the declared values" if sure or g["mode"] == "greedy" else "planted"); g.update(dict(parts=[8.0, 8.0, 8.0], evidence=8.0) if g["mode"] == "sampled" else {})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as t: json.dump(d, t)
    r = C.load(t.name, only); os.unlink(t.name); return r


X = [load(f, False) for f in files(x)]; Y = [load(f, bool(plant)) for f in files(y)]; a, b = len(X), len(Y); r = random.Random(1); n = Counter(); same = x == y
size = math.comb(a, k) * (math.comb(b - k, k) if same else math.comb(b, k)); out = dict(data=os.path.basename(data.rstrip("/")), only=only or "all", k=k, pair=f"{x}->{y}", plant=plant, runs=[a, b], possible=size)
if not size: print(json.dumps(dict(out, choices=0))); sys.exit()
if size <= N: P = [(i, j) for i in itertools.combinations(range(a), k) for j in itertools.combinations(range(b), k) if not same or not set(i) & set(j)]
else:
    P = set()
    while len(P) < N:
        s = r.sample(range(a), 2 * k) if same else r.sample(range(a), k) + r.sample(range(b), k); P.add((tuple(sorted(s[:k])), tuple(sorted(s[k:]))))
blocks = []                              # sides that share no run, one split drawn with a fixed seed
i = r.sample(range(a), a); j = i if same else r.sample(range(b), b); step = 2 * k if same else k
for q in range(0, min(a, b) - step + 1, step): blocks.append((tuple(i[q:q + k]), tuple(j[q + k:q + 2 * k] if same else j[q:q + k])))
target = PLANTS[plant][0] if plant else "min_p"; block = Counter(); seen = set()


def one(i, j): R = C.compare([X[q] for q in i], [Y[q] for q in j]); return R, [f"exit {R['exit']}"] + [t for t, z in (("new", R["new"]), (f"new, {target} named", any(target in p["named"] for p in R["new"])), ("gone", R["gone"]), (f"gone, {target} named", any(target in p["named"] for p in R["gone"])), (f"{target} on the page, not called", any(target in u for u in R["unclear"]) and not any(target in p["named"] for p in R["new"]))) if z]


for i, j in sorted(P): R, w = one(i, j); n.update(w); seen |= set(j) if R["new"] else set()
for i, j in blocks: block.update(one(i, j)[1])
print(json.dumps(dict(out, choices=len(P), **{t: n[t] for t in sorted(n)}, new_runs_ever_in_a_call=len(seen), blocks=len(blocks), in_blocks=dict(sorted(block.items())))))
