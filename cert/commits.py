"""Commit trial (frozen-network/edge-pairs.md): the official package of each commit that touched the sampler of vLLM, unmodified, on the frozen network.
CT_RANGE = a slice of the commits that have a package; or CT_SHAS = full commit ids. One engine start per build."""
import os, sys, json, time, random, shutil, subprocess, threading, queue, urllib.request, urllib.parse, re, zipfile, io, signal
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); E = os.environ
import torch, edge as X, fgate as G, wgate as W, heavy as Y
from safetensors.torch import load_file


def fetch(sha, d):
    """The official package of a commit, unpacked; nothing is installed."""
    b = f"https://wheels.vllm.ai/{sha}/"; get = lambda u: urllib.request.urlopen(u, timeout=90).read()
    for k in range(3):
        try: m = re.findall(r">([^<]*x86_64\.whl)<", get(b + "vllm/").decode()); zipfile.ZipFile(io.BytesIO(get(b + urllib.parse.quote(m[0])))).extractall(d); return m[0]
        except Exception as e: err = repr(e); time.sleep(3)
    raise RuntimeError("package: " + err)


def main():
    OUT = E["OUT"]; DIR = E["FR_DIR"]; D = OUT + "/ckpt"; os.makedirs(D, exist_ok=True); T0 = time.time(); F = open(OUT + "/commits.jsonl", "a"); lk = threading.Lock()
    def say(**r):
        with lk: print("RESULT " + json.dumps(r), flush=True); F.write(json.dumps(r) + "\n"); F.flush()
    def tick(ph, n, of): print("::progress:: " + json.dumps(dict(phase=ph, step=n, of=of, unit="parts", t=round(time.time() - T0))), flush=True)
    for f in ("model.safetensors", "config.json"): os.path.exists(D + "/" + f) or os.symlink(DIR + "/" + f, D + "/" + f)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"): shutil.copy("MODELS/Qwen3-0.6B/" + f, D + "/" + f)
    L = json.load(open(HERE + "/commits.json")); by = {c["sha"]: c for c in L}
    B = [dict(sha=s, title=by.get(s, {}).get("title", "parent")) for s in E["CT_SHAS"].split(",")] if E.get("CT_SHAS") else [c for c in L if c["wheel"]][slice(*map(int, E["CT_RANGE"].split(":")))]
    B = [dict(sha="", title="the release in this image")] + B; tick("compute", 0, 1); S = load_file(DIR + "/rows.st")["S"].cuda(); few, full = X.flip(); C = []; due = {}; waves = []
    for kind in ("flip", "hash"):
        r = random.Random(8); torch.manual_seed(8); X.KIND = kind; k0 = len(C)
        for f in X.KN: C += [dict(q, knob=f) for q in X.find(S, f, r, few=few if kind == "flip" else None)]
        Z = W.answers(S, C[k0:], kind, full, faults=[]); w = [k0 + j for j, z in enumerate(Z) if z["ok"] and not z["alt"]]; due.update({k0 + j: z["out"] for j, z in enumerate(Z)}); waves.append(["edge " + kind, w])
    k0 = len(C)
    for i, p in enumerate(X.KN): C += [dict(q, knob=p, max=min(q["max"], 8)) for q in [q for w in G.requests(S, 500 + i, 900 if p == "T" else 40, only=[p] if p != "T" else ["none"]) for q in w if q["T"] not in (0, 1)][:8]]
    od = {k: W.answers(S, C[k0:], k, full, faults=[]) for k in ("flip", "hash")}; o = [k0 + j for j in range(len(C) - k0) if all(od[k][j]["ok"] and not od[k][j]["alt"] for k in od)]; waves.append(["ordinary", o]); k1 = len(C); C += [dict(C[j], seed=None, lp=1) for j in o]; waves.append(["log-probabilities", list(range(k1, len(C)))])
    # second pass: the edge settings by log-probabilities, a full batch by log-probabilities, heavy tokens without seed or log-probabilities
    k2 = len(C); C += [dict(C[j], seed=None, lp=1, max=min(C[j]["max"], 8)) for n, w in waves[:2] for j in w]; waves.append(["log-probabilities, edge settings", list(range(k2, len(C)))]); r = random.Random(21); k3 = len(C)
    C += [dict(T=r.choice([.3, .6, .7, 1.]), seed=None, max=1, lp=1, topp=r.choice([.8, .9, .95]), prompt=[r.randrange(150000), r.randrange(len(S))], **(dict(minp=r.choice([.02, .05, .1])) if i % 2 else {}), knob="min-p with top-p" if i % 2 else "top-p alone") for i in range(256)]; waves.append(["log-probabilities, full batch", list(range(k3, len(C)))]); k4 = len(C)
    C += [dict(T=r.choice([.1, .3, .7]), seed=None, max=1, lp=1, topp=r.choice([.8, .9, .95]), prompt=[r.randrange(150000), r.randrange(len(S))], knob="top-p alone") for _ in range(48)]; waves.append(["log-probabilities, small batch", list(range(k4, len(C)))]); H = Y.requests(S, random.Random(12)); hb = len(C); Q, HW = Y.waves(H, hb); C += Q; h0 = len(waves); waves += [[f"{n} {i}", w] for i, (n, w) in enumerate(HW)]
    job = OUT + "/job.json"; json.dump(dict(ckpt=D, requests=C, waves=waves), open(job, "w")); SC = S.cpu(); del S; torch.cuda.empty_cache(); say(what="computed", waves={n: len(w) for n, w in waves}, builds=len(B), seconds=round(time.time() - T0)); tick("compute", 1, 1); q = queue.Queue(); [q.put(x) for x in enumerate(B)]; done = [0]; V = {}
    def one(k, i, c):
        n = c["sha"][:10] or "release"; o = f"{OUT}/{i}_{n}.json"; d = f"/tmp/ct/{i}"; os.makedirs(d, exist_ok=True); w = "release"
        try: w = fetch(c["sha"], d) if c["sha"] else "release"
        except Exception as e: return say(what="build", i=i, sha=n, title=c["title"][:90], error=str(e)[-200:])
        p = subprocess.Popen([sys.executable, HERE + "/recall.py", job, o, "default", "0"], env=dict(E, CERT_ENGINE="vllm", RC_ROLE="ask", RC_FLAGS=json.dumps(dict(logprobs_mode="processed_logprobs", max_logprobs=20)), PYTHONPATH=":".join(x for x in (d if c["sha"] else "", E.get("PYTHONPATH", "")) if x), PYTHONDONTWRITEBYTECODE="1"), stdout=open(f"{OUT}/{i}_{n}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd="/tmp")
        try: p.wait(300)
        except subprocess.TimeoutExpired: pass
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass
        shutil.rmtree(d, ignore_errors=True); A = json.load(open(o)) if os.path.exists(o) else dict(error="died: " + open(f"{OUT}/{i}_{n}.log", errors="ignore").read()[-500:])
        if A["error"]: return say(what="build", i=i, sha=n, title=c["title"][:90], package=w.split("-")[1] if "-" in w else w, error=A["error"][-500:])
        a = dict(zip([x[0] for x in waves], A["answers"])); V[i] = a; R = {}
        for kd in ("flip", "hash"): R["edge " + kd] = sum(y != due[j] for j, y in zip(waves[0 if kd == "flip" else 1][1], a["edge " + kd])); R["ordinary " + kd] = sum(y != od[kd][j - k0]["out"] for j, y in zip(waves[2][1], a["ordinary"]))
        L2 = {}
        for nm, wv in waves[4:7]:
            u = [(j, X.lp_check(SC, C[j], *y)) for j, y in zip(wv, a[nm])]; b2 = [j for j, (e, m, _) in u if e > X.LTOL or m]; L2[nm] = dict(wrong=len(b2), kept_set=sum(m > 0 for _, (_, m, _) in u), of=len(wv), which={f: nb for f in sorted({C[j]["knob"] for j in wv}) if (nb := sum(C[j]["knob"] == f for j in b2))})
        L2.update(Y.judge(H, hb, HW, A["answers"][h0:]))
        v = [X.lp_check(SC, C[j], *y) for j, y in zip(waves[3][1], a["log-probabilities"])]; bad = [j for j, (e, m, _) in zip(waves[3][1], v) if e > X.LTOL or m]
        kd = "flip" if R["edge flip"] <= R["edge hash"] else "hash"; ch = [j for j, y in zip(waves[0 if kd == "flip" else 1][1], a["edge " + kd]) if y != due[j]]
        say(what="build", i=i, sha=n, title=c["title"][:90], package=w.split("-")[1] if "-" in w else w, noise=kd if R["edge " + kd] <= 40 else "neither", wrong_answers=R, logprobs_wrong=len(bad), largest_logprob_error=round(max(e for e, *_ in v), 6), edge_by_parameter={f: n for f in X.KN if (n := sum(C[j]["knob"] == f for j in ch))}, logprobs_by_parameter={f: n for f in X.KN if (n := sum(C[j]["knob"] == f for j in bad))}, second_pass=L2, version=A.get("version"), own_file=A.get("file", "").startswith(d) if c["sha"] else True, seconds=sum(A["seconds"]))
    def worker(k):
        time.sleep(6 * k)
        while True:
            try: i, c = q.get_nowait()
            except queue.Empty: return
            try: one(k, i, c)
            except Exception as e: say(what="build", i=i, sha=c["sha"][:10], error="judge: " + repr(e)[:300])
            with lk: done[0] += 1
            tick("builds", done[0], len(B))
    T = [threading.Thread(target=worker, args=(k,)) for k in range(4)]; [t.start() for t in T]; [t.join() for t in T]; last = None
    for i in sorted(V):                                             # what changed against the build before it in the list
        if last is not None: say(what="against the build before", i=i, sha=B[i]["sha"][:10], before=B[last]["sha"][:10] or "release", answers_that_differ={n: sum(x != y for x, y in zip(V[i][n], V[last][n])) for n in ("edge flip", "edge hash", "ordinary")})
        last = i
    say(what="end", ran=len(V), of=len(B), minutes=round((time.time() - T0) / 60, 1))


if __name__ == "__main__": main()
