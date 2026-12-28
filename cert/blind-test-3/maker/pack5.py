"""Pack and key of set 5: pack5.py <picked.json: {"plain": [positions], "drafter": [positions]}> <pack out> <key map>. The names stay once drawn."""
import base64, hashlib, json, os, secrets, string, sys, zlib
import harmless
H = os.path.dirname(os.path.abspath(__file__)); L = json.load(open(H + "/order.json")); ST = os.environ.get("B5_STOCK", H + "/../stock"); rnd = secrets.SystemRandom()
OLD4 = set("AT DD DV FM MK OR RQ TI TZ UR WH WQ XE XV YC JH NL OK OV QF TN TV VS VX".split()) | set(os.environ.get("B5_NOT", "").split())   # names of set 4, void names
def edit(f, b, a, z, new):   # smallest whole lines around the place that occur once
    t = b.decode(); a, z = len(b[:a].decode()), len(b[:z].decode()); x, y = t.rfind("\n", 0, a) + 1, (t.find("\n", z) + 1 or len(t))
    while t.count(t[x:y]) != 1: x = t.rfind("\n", 0, x - 1) + 1 if x else 0; y = t.find("\n", y) + 1 or len(t)
    return [f, t[x:y], t[x:a] + new + t[z:y]]
def edits(k):
    if k.startswith("h"): h = harmless.H[int(k[1:])]; return [[h[1], a, b] for a, b in h[2]]
    m = L[int(k)]; b = open(f"{ST}/{m['file']}", "rb").read(); assert b[m["a"]:m["z"]].decode() == m["old"]; return [edit(m["file"], b, m["a"], m["z"], m["new"])]
def main(pick, out, kf):
    P = json.load(open(pick)); W = {g: [str(x) for x in P[g]] + [f"h{i}" for i, h in enumerate(harmless.H) if h[0] == g] for g in ("plain", "drafter")}
    K = json.load(open(kf)) if os.path.exists(kf) else {}; have = {tuple(v) for v in K.values()}; U = [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase if a + b not in OLD4 and a + b not in K]; rnd.shuffle(U)
    want = [(g, x) for g in W for x in W[g]]; K = {l: v for l, v in K.items() if tuple(v) in want}; free = [w for w in want if w not in have]; rnd.shuffle(free)
    for w in free: K[U.pop()] = list(w)
    json.dump(K, open(kf, "w"), indent=1); X = {l: edits(v[1]) for l, v in K.items()}; size = {}
    for e in X.values():
        for f in {e_[0] for e_ in e}:
            t = s = open(f"{ST}/{f}").read()
            for g, a, b in e:
                if g == f: assert t.count(a) == 1; t = t.replace(a, b)
            compile(t, f, "exec"); size[f] = max(size.get(f, 0), len(t.encode()), len(s.encode()))
    old = {}
    if os.path.exists(out): q = json.load(open(out))["pack"]; z = base64.b85decode(next(iter(q.values()))); old = dict(json.loads(zlib.decompress(z[4:4 + int.from_bytes(z[:4], "big")]))["files"])
    F = [[f, old[f] if old.get(f, 0) >= size[f] + 5 else size[f] + 200 + rnd.randrange(200)] for f in sorted(set(size) | set(old))]; print("files with another size than in the old pack:", sum(old.get(f) != n for f, n in F), "of", len(F)); Z = {l: zlib.compress(json.dumps(dict(files=F, edits=e)).encode(), 9) for l, e in X.items()}; n = max(map(len, Z.values())) + 500
    B = {l: base64.b85encode(len(z).to_bytes(4, "big") + z + os.urandom(n - len(z))).decode() for l, z in sorted(Z.items())}
    json.dump(dict({g: " ".join(sorted(l for l in K if K[l][0] == g)) for g in W}, pack=B), open(out, "w"), indent=0); print("labels", {g: sum(v[0] == g for v in K.values()) for g in W}, "files", len(F), "lengths", {len(b) for b in B.values()}, hashlib.sha256(open(out, "rb").read()).hexdigest())
if __name__ == "__main__": main(*sys.argv[1:4])
