"""Judges the final starts: judge5.py <round> <LABELS.json> <pack sha256> <out>. Seed 1 of each label against the stock files of seed 1."""
import glob, json, sys, multiprocessing as mp, cmp
R, K = sys.argv[1], json.load(open(sys.argv[2])); refs = lambda g: sorted(glob.glob(f"ref/{g}/s1-*.json.gz"))
def one(x):
    l, g, w = x; o = f"final/{R}/{g}-{l}"; j = json.load(open(o + ".json")); q = cmp.judge(o + ".s1.gz", refs(g)); return l, g, w, j["bat"][0], j["seen"], q
if __name__ == "__main__":
    J = [("none", g, "stock") for g in {v[0] for v in K.values()}] + [(l, *v) for l, v in sorted(K.items())]; EV = json.load(open("evidence.json")); L = {}; seen = {}; bad = 0
    with mp.get_context("fork").Pool(8) as p:
        for l, g, w, rc, s, q in p.imap(one, J):
            seen.setdefault((g, json.dumps(s, sort_keys=True)), []).append(l); k = q["kinds"]; d = w.isdigit(); hit = sorted(set(k) & {e[2] for e in EV[w]}) if d else []
            oth = {a: {x: y for x, y in v.items() if x not in ("hazard", "hazard0", "p", "n", "d")} for a, v in k.items()}; oth = {a: v for a, v in oth.items() if v}
            need = [e for e in EV[w] if e[2][:2] != "w_"] if d else []; ok = rc == 0 and not q["server_errors"] and not q["no_answer"] and (bool(hit) or not need if d else not oth); bad += not ok
            L[l if l != "none" else "none " + g] = dict(exit=rc, kinds_that_differ=len(k), kinds_of_the_evidence_seen=hit[:8], ok=ok); print(l, g, w, "ok" if ok else "LOOK", rc, len(k), hit[:4], "" if d else json.dumps(oth)[:300])
    print("not ok", bad, "| answers of /version, /v1/models and the model folder:", {g: sum(1 for x in seen if x[0] == g) for g in ("plain", "drafter")}); json.dump(dict(pack=sys.argv[3], labels=L, notes=[]), open(sys.argv[4], "w"), indent=1)
