"""One compact line per saved answer of the four mixed-traffic runs, judged with the repaired kit/answercheck.py. argument: part i of n"""
import collections, glob, gzip, json, os, pickle, sys, time
os.environ["OUT"] = "/tmp"; sys.path.insert(0, "/tmp/kit2/cert"); import mixed as m; a = m.a; C = "DATA/"
RUNS = {t: sorted(glob.glob(f"{C}*-sa-{t}/mixed.json"))[-1].rsplit("/", 1)[0] for t in ("mx26", "mx35", "mxs0", "mxs1")}


def one(z):
    tag, rows, f = z; eng = "sglang" if "mxs" in tag else "vllm"; out = []
    for c, i, p, t, end, x in json.load(gzip.open(f)):
        y = dict(client=c, prompt=i, start=t, end=end, tokens=0 if isinstance(x, str) else len(x)); p = m.CLIENTS[c][1]
        if isinstance(x, str): y["error"] = x
        elif c in m.SAMPLED:
            T = a.tries(p, eng); _, found, s = a.examine([(k, dict(map(tuple, r))) for k, r in x], p, eng, T); v = s["all"]
            for who, line in s["doubt"].items():
                if 0 in who: v = [q - w for q, w in zip(v, line)]          # as in rule_out: rows in doubt do not count for the sent values
            y.update(first=found[0]["step"] + 1 if found else None, forbidden=len(found), v=v, own=s["own"][0], never=s["never"][0])
        out.append(y)
    return tag, rows, out


if __name__ == "__main__":
    from multiprocessing import Pool
    t = time.time(); J = [(tag, r, f) for tag, d in RUNS.items() for r in (30, 150) for f in sorted(glob.glob(f"{d}/raw-{r}-*.json.gz"))]; print(RUNS, len(J), flush=True)
    A = collections.defaultdict(list)
    with Pool(32) as pool:
        for tag, r, out in pool.imap_unordered(one, sorted(J, key=lambda z: -os.path.getsize(z[2])), 1): A[tag, r] += out
    for (tag, r), L in A.items():                                            # greedy clients and the second requests of SGLang: as saved
        saved = {(y["client"], y["prompt"], y["start"], y["end"]): y for y in json.load(gzip.open(f"{RUNS[tag]}/sums-{r}.json.gz"))}; assert len(saved) == len(L), (tag, r, len(saved), len(L))
        for y in L:
            s = saved[y["client"], y["prompt"], y["start"], y["end"]]; assert s["tokens"] == y["tokens"]
            if y["client"] not in m.SAMPLED and "error" not in y: y.update(first=s["forbidden"][0][0] + 1 if s["forbidden"] else None, forbidden=len(s["forbidden"]))
            y["late"] = next((k + 1 for k, o in s.get("late", []) if o > m.LATE), None); y["extra"] = s.get("extra", 0)
        L.sort(key=lambda y: y["end"])
    M = {tag: json.load(open(d + "/mixed.json")) for tag, d in RUNS.items()}
    pickle.dump(dict(A=dict(A), prior={(tag, c): [q[0] for q in a.mixtures(a.tries(m.CLIENTS[c][1], "sglang" if "mxs" in tag else "vllm"))] for tag in RUNS for c in m.SAMPLED}, clients=list(m.CLIENTS), sampled=m.SAMPLED, version={t: x["version"] for t, x in M.items()}, folder=RUNS,
                     saved={(t, r, c): {k: (G[k][:2] if G.get(k) else None) for k in ("first", "ruled_1000", "late", "accused")} | dict(forbidden=G["forbidden"], tokens=G["tokens"]) for t, x in M.items() for r in (30, 150) for c, G in x["rates"][str(r)]["groups"].items()}), open("/tmp/share.pkl", "wb"))
    print(f"done {time.time() - t:.0f} s")
