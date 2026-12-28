"""A heavy token beside the cut (frozen-network/edge-pairs.md, seventh smoke). No seed, no noise rule, no log-probabilities.
A token with at least a quarter of the kept probability lies 0.05% outside a cut (a correct engine never returns it) or 0.05% inside (64 tries miss it with probability below 1e-8)."""
import os, sys, json, time, random, shutil, subprocess, threading, queue, signal, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); E = os.environ; D = 5e-4; N = 64


def requests(S, r, need=4):
    import torch; out = []
    for f in ("topp", "minp", "topk", "minp+topp"):
        k = 0
        while k < need:
            row = r.randrange(len(S)); T = r.choice([1., .8, .7, .6]); v, ix = (S[row].double() / T).softmax(0).sort(descending=True, stable=True); n = r.choice([1, 2, 3])
            if v[n] == v[n - 1] or v[n] == v[n + 1] or v[n] / v[:n + 1].sum() < .25: continue
            if f == "topp": x = float(v[:n].sum()); c = dict(inside=dict(topp=x * (1 + D)), outside=dict(topp=x * (1 - D))); bad = not .05 < x < .99
            elif f == "minp": x = float(v[n] / v[0]); c = dict(inside=dict(minp=x * (1 - D)), outside=dict(minp=x * (1 + D))); bad = x > .99
            elif f == "topk": c = dict(inside=dict(topk=n + 1), outside=dict(topk=n)); bad = False
            else: bad = bool(v[n + 1] > .7 * v[n]); c = dict(inside=dict(minp=float((v[n] * v[n + 1]).sqrt() / v[0]), topp=.95))      # min-p leaves n + 1 tokens and top-p must drop none
            if bad: continue
            k += 1; out += [dict(kind="heavy", knob=f, side=s, T=T, seed=None, max=1, prompt=[r.randrange(150000), row], tok=int(ix[n]), share=round(float(v[n] / v[:n + 1].sum()), 3), **q) for s, q in c.items()]
    return out


def waves(H, base):
    """Requests and waves: 64 copies of each setting, alone and beside greedy requests. base = index of the first request."""
    Q = [dict(h) for h in H for _ in range(N)]; W = [["heavy, default path", list(range(base + a, base + min(a + 256, len(Q))))] for a in range(0, len(Q), 256)]; g = base + len(Q); Q += [dict(T=0., seed=None, max=8, prompt=[1, 7 * i]) for i in range(16)]
    return Q, W + [["heavy, beside greedy", list(range(g, g + 16)) + list(range(base + a, base + min(a + 240, len(H) * N)))] for a in range(0, len(H) * N, 240)]


def judge(H, base, W, A):
    """Per company: settings whose cut is wrong, by parameter and side."""
    R = {}
    for comp in ("heavy, default path", "heavy, beside greedy"):
        c = [0] * len(H); m = [0] * len(H)
        for (nm, w), a in zip(W, A):
            if nm == comp:
                for j, y in zip(w, a):
                    i = (j - base) // N
                    if j - base < len(H) * N: m[i] += 1; c[i] += y == [H[i]["tok"]]
        bad = [i for i, h in enumerate(H) if m[i] and ((h["side"] == "outside" and c[i]) or (h["side"] == "inside" and not c[i]))]
        R[comp] = dict(wrong=len(bad), of=len(H), which={k: n for k in sorted({f"{h['knob']} {h['side']}" for h in H}) if (n := sum(f"{H[i]['knob']} {H[i]['side']}" == k for i in bad))}, least_inside=min(c[i] for i, h in enumerate(H) if h["side"] == "inside"), most_outside=max(c[i] for i, h in enumerate(H) if h["side"] == "outside"))
    return R


def main():
    import torch, edge as X, fgate as G; from safetensors.torch import load_file
    OUT = E["OUT"]; DIR = E["FR_DIR"]; CK = OUT + "/ckpt"; os.makedirs(CK, exist_ok=True); T0 = time.time(); lk = threading.Lock(); G.SGL = X.KIND == "rank"; ENG = "sglang" if G.SGL else "vllm"
    def say(**r):
        with lk: print("RESULT " + json.dumps(r), flush=True); open(OUT + "/heavy.jsonl", "a").write(json.dumps(r) + "\n")
    for f in ("model.safetensors", "config.json"): os.path.exists(CK + "/" + f) or os.symlink(DIR + "/" + f, CK + "/" + f)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"): shutil.copy("MODELS/Qwen3-0.6B/" + f, CK + "/" + f)
    S = load_file(DIR + "/rows.st")["S"].cuda(); H = requests(S, random.Random(12)); Q, W = waves(H, 0); del S; torch.cuda.empty_cache(); job = OUT + "/job.json"; json.dump(dict(ckpt=CK, requests=Q, waves=W), open(job, "w")); say(what="computed", settings=len(H), requests=len(H) * N, shares=sorted(h["share"] for h in H)[:4])
    B = ["clean", "clean2"] + [f"{f}*{v}" for f in ("topp", "minp") for v in (1.01, .999)] + ["topk*1"]; q = queue.Queue(); [q.put(x) for x in enumerate(B)]; done = [0]
    def worker(k):
        time.sleep(10 * k)
        while True:
            try: i, sp = q.get_nowait()
            except queue.Empty: return
            o = f"{OUT}/h{i}.json"; ov = ""
            if "*" in sp: src = os.path.dirname(importlib.util.find_spec(ENG).origin); ov = f"/tmp/ov/h{i}"; shutil.copytree(src, ov + "/" + ENG, symlinks=True, ignore=shutil.ignore_patterns("__pycache__")); X.plant(ov, sp)
            p = subprocess.Popen([sys.executable, HERE + "/recall.py", job, o, "default", str(31000 + 400 * k + 20 * i)], env=dict(E, CERT_ENGINE=ENG, RC_ROLE="ask", PYTHONPATH=":".join(x for x in (ov, E.get("PYTHONPATH", "")) if x), PYTHONDONTWRITEBYTECODE="1"), stdout=open(f"{OUT}/h{i}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd="/tmp")
            try: p.wait(400)
            except subprocess.TimeoutExpired: pass
            try: os.killpg(p.pid, signal.SIGKILL)
            except Exception: pass
            A = json.load(open(o)) if os.path.exists(o) else dict(error="died: " + open(f"{OUT}/h{i}.log", errors="ignore").read()[-400:]); log = open(f"{OUT}/h{i}.log", errors="ignore").read()
            say(what="build", build=sp, **(dict(error=A["error"][-400:]) if A["error"] else dict(judge(H, 0, W, A["answers"]), seconds=round(sum(A["seconds"]), 1), flashinfer_line="Using FlashInfer for top-p" in log)))
            with lk: done[0] += 1; print("::progress:: " + json.dumps(dict(phase="builds", step=done[0], of=len(B), unit="parts", t=round(time.time() - T0))), flush=True)
    T = [threading.Thread(target=worker, args=(k,)) for k in range(3)]; [t.start() for t in T]; [t.join() for t in T]; say(what="end", minutes=round((time.time() - T0) / 60, 1))


if __name__ == "__main__": main()
