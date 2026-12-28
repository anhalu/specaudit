"""Set maker's driver in a GPU pod: several servers side by side, each with its own copy of the package and its own caches. B5_MODE = ref | cov | mut; B5_GROUP; B5_N servers; B5_TASKS = file with positions of the order."""
import glob, json, os, shutil, signal, subprocess, sys, threading, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cmp
E = os.environ; G = E["B5_GROUP"]; N = int(E.get("B5_N", 5)); MODE = E["B5_MODE"]; R = "MODELS"; MEM = E.get("B5_MEM", ".12" if G == "plain" else ".2"); py = sys.executable; RES = H + "/" + E.get("B5_RES", "res"); REF = f"{H}/ref/{G}"; os.makedirs(RES, exist_ok=True); os.makedirs(REF, exist_ok=True); T0 = time.time(); LK = threading.Lock(); ROUNDS = 0; TAG = E.get("CERT_TAG", "x")
S = subprocess.run([py, "-c", "import importlib.util as u; print(u.find_spec('vllm').submodule_search_locations[0])"], capture_output=True, text=True, cwd="/").stdout.split()[-1]
SERVED = '{"temperature":0.9,"top_p":0.85,"top_k":40,"min_p":0.04,"presence_penalty":0.6,"frequency_penalty":0.4,"repetition_penalty":1.15}'
KC = f"DATA/{'blind4-cache' if G == 'plain' else 'blind4-cache-drafter'}.tar"
def say(*a):
    with LK: print(round(time.time() - T0), *a, flush=True)
class W:
    def __init__(s, i):
        s.i = i; s.d = f"/tmp/w_{MODE}_{i}"; s.port = 8100 + i; os.makedirs(s.d); shutil.copytree(S, s.d + "/p/vllm"); shutil.copy(H + "/cov.py", s.d + "/p/sitecustomize.py"); s.p = None; s.f = None
    def patch(s, m):   # m = None: stock back
        def put(f, b):
            q = f"{s.d}/p/{f}"; open(q, "wb").write(b)
            for c in glob.glob(os.path.join(os.path.dirname(q), "__pycache__", os.path.basename(q)[:-3] + ".*.pyc")): os.remove(c)
        if s.f: put(s.f, open(os.path.dirname(S) + "/" + s.f, "rb").read()); s.f = None
        for f in getattr(s, "fs", []): put(f, open(os.path.dirname(S) + "/" + f, "rb").read())
        s.fs = []
        if isinstance(m, int): import harmless; f = harmless.H[m][1]; s.fs = [f]; put(f, harmless.text(m, open(os.path.dirname(S) + "/" + f).read()).encode()); return
        if m:
            b = open(os.path.dirname(S) + "/" + m["file"], "rb").read(); assert b[m["a"]:m["z"]].decode() == m["old"], "other source than listed"; s.f = m["file"]; put(m["file"], b[:m["a"]] + m["new"].encode() + b[m["z"]:])
    def up(s, log, cache=True, cov=None, limit=300):
        c = s.d + "/c"; shutil.rmtree(c, ignore_errors=True); os.makedirs(c)
        if cache: subprocess.run(["tar", "-xf", KC, "-C", c], check=True)
        e = dict(E, PYTHONPATH=s.d + "/p", HOME=c + "/root", TRITON_CACHE_DIR=c + "/root/.triton/cache", VLLM_CACHE_ROOT=c + "/root/.cache/vllm", TORCHINDUCTOR_CACHE_DIR=c + "/tmp/torchinductor_root", TMPDIR=c + "/t", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VLLM_USE_RUST_FRONTEND="0", VLLM_DISABLE_COMPILE_CACHE="1", PYTHONHASHSEED="0"); os.makedirs(c + "/t"); os.makedirs(c + "/root", exist_ok=True)
        if cov: os.makedirs(cov, exist_ok=True); e["B5COV"] = cov
        x = [f"{R}/Qwen3-1.7B", "--speculative-config", json.dumps(dict(method="draft_model", model=R + "/Qwen3-0.6B", num_speculative_tokens=3, draft_sample_method="probabilistic")), "--compilation-config", '{"cudagraph_mode":"PIECEWISE"}'] if G == "drafter" else [f"{R}/Qwen3-0.6B"]
        s.p = subprocess.Popen(["vllm", "serve", x[0], "--port", str(s.port), "--gpu-memory-utilization", MEM, "--kv-cache-memory-bytes", E.get("B5_KV", "5368709120" if G == "plain" else "9663676416"), "--override-generation-config", SERVED, *x[1:]], env=e, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True); t = time.time()
        while time.time() - t < limit:
            if s.p.poll() is not None: return "ended"
            if s.ok(): return ""
            time.sleep(1)
        return "not up in time"
    def ok(s):
        try: return urllib.request.urlopen(f"http://127.0.0.1:{s.port}/health", timeout=15).status == 200
        except Exception: return False
    def down(s):
        if s.p:
            for sg, w in ((signal.SIGTERM, 12), (signal.SIGKILL, 5)):
                try: os.killpg(s.p.pid, sg)
                except ProcessLookupError: break
                for _ in range(w * 2):
                    time.sleep(.5)
                    try: os.killpg(s.p.pid, 0); s.p.poll()
                    except ProcessLookupError: break
            s.p.poll(); s.p = None
    def bat(s, out, seed=0, only="-", fx=1, limit=420):
        try: r = subprocess.run([py, H + "/bat.py", f"http://127.0.0.1:{s.port}", G, out, str(seed), only, str(fx)], capture_output=True, text=True, timeout=limit, env=dict(E, OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")); return r.stdout.strip()[-600:] if r.returncode == 0 else "FAILED " + r.stderr[-600:]
        except subprocess.TimeoutExpired: return "FAILED timeout"
        finally:
            global ROUNDS; ROUNDS += 1; say("round of requests ended"); print('::progress:: ' + json.dumps(dict(phase="rounds", step=ROUNDS, of=100000, unit="rounds")), flush=True)
def refs(seed): return sorted(glob.glob(f"{REF}/s{seed}-*.json.gz"))
LAW = "d_t1,d_served,d_topk5,d_topp8,d_rep"; WK = "w_t1,w_topk5,w_topp8,w_t07"
def mutant(w, pos, m):
    o = f"{RES}/{pos:05d}"; r = dict(pos=pos, group=G); t = time.time()
    try:
        w.patch(m); u = w.up(o + ".log"); r["up"] = round(time.time() - t)
        if u: w.down(); r["first"] = u; os.replace(o + ".log", o + ".first.log"); u = w.up(o + ".log")   # once more, as neighbours share the card
        if u: r["drop"] = "does not start"; r["why"] = u; return r
        r["bat"] = w.bat(o + ".s0.gz"); h = w.ok()
        if r["bat"].startswith("FAILED") or not h: r["drop"] = "crashes"; return r
        j = cmp.judge(o + ".s0.gz", refs(0)); r["screen"] = j
        if j["server_errors"] or j["no_answer"]: r["drop"] = "crashes"; return r
        if not j["kinds"]: r["drop"] = "no effect"; return r
        K = set(j["kinds"]); one = [k for k in K if not k.startswith(("d_", "w_"))]; many = len([k for k in one if "hazard" in j["kinds"][k]]) >= 8 or "t1" in one; law = many or K - set(one)
        r["confirm"] = []
        for sd in (1, 2):
            c = {}
            if one: f = f"{o}.s{sd}.gz"; r[f"bat{sd}"] = w.bat(f, sd, ",".join(sorted(one)), 2); c["seeded"] = cmp.judge(f, refs(sd)) if os.path.exists(f) else None
            if law: f = f"{o}.l{sd}.gz"; w.bat(f, 10 + sd, LAW + "," + WK, 6); c["law"] = cmp.judge(f, refs(10 + sd)) if os.path.exists(f) else None
            r["confirm"].append(c)
        if not w.ok(): r["drop"] = "crashes"
        return r
    except Exception as x: r["maker_error"] = repr(x)[:300]; return r
    finally:
        w.down(); r["seconds"] = round(time.time() - t); json.dump(r, open(o + ".json", "w")); print('::progress:: ' + json.dumps(dict(phase="tests", step=len(glob.glob(RES + "/*.json")), of=len(json.load(open(H + "/" + E["B5_TASKS"]))), unit="entries")), flush=True); say("done", len(glob.glob(RES + "/*.json")), "up", r.get("up"), "s", r["seconds"], "maker error" if "maker_error" in r else "")
def copy(w, i, HD):   # one harmless copy: every kind of request twice with other seeds, the draws and the law twice, then the first seeds once more on the same server
    o = f"{HD}/h{i}"; r = dict(copy=i); t = time.time()
    try:
        w.patch(i); u = w.up(o + ".log") and w.up(o + ".log"); r["start"] = u or "ok"
        if u: return
        for nm, sd, only, fx in (("s1", 1, "-", 2), ("s2", 2, "-", 2), ("l1", 11, LAW + "," + WK, 6), ("l2", 12, LAW + "," + WK, 6), ("s1b", 1, "-", 2)):
            r["bat_" + nm] = w.bat(f"{o}.{nm}.gz", sd, only, fx, 900)
            if nm != "s1b": r[nm] = cmp.judge(f"{o}.{nm}.gz", refs(sd))
        r["own"] = cmp.judge(o + ".s1b.gz", [o + ".s1.gz"] * 2); r["healthy"] = w.ok()
    except Exception as x: r["maker_error"] = repr(x)[:300]
    finally: w.down(); r["seconds"] = round(time.time() - t); json.dump(r, open(o + ".json", "w")); say("one more done", r["seconds"], "maker error" if "maker_error" in r else "")
def done(p, L):   # 8 kept in a row without a gap, by the rules of the walk
    import pick; st = set(); fn = {}; n = 0; OV = json.load(open(H + "/final/drops.json"))   # dropped in the final starts
    for x in L:
        m = ORDER[x]
        if m["place"] != p: continue
        a = (m["file"], *m["st"]); q = (m["file"], m["fn"])
        if a in st or fn.get(q, 0) >= 2: continue
        try: k = str(x) not in OV and pick.decide(json.load(open(f"{RES}/{x:05d}.json")))[0]
        except (OSError, ValueError): return False
        if k is None: return False
        if k: n += 1; st.add(a); fn[q] = fn.get(q, 0) + 1
        if n >= int(E.get("B5_KEEP", 8)): return True
    return False
def loop(w):
    try:
        if MODE == "cov":
            say("start", w.up(f"{H}/cov/{G}.log", cache=False, cov=f"{H}/cov/{G}", limit=600)); say(w.bat(f"{H}/cov/{G}.gz")); time.sleep(6); subprocess.run(f"find {w.d}/c -name '*.ptx' | sed 's#.*/##' | sort -u > {H}/cov/{G}.kernels", shell=True); w.down(); return
        if MODE == "ref":
            u = w.up(f"{REF}/{TAG}-{w.i}.log"); say("start", w.i, u)
            for sd, only, fx in ((0, "-", 1), (1, "-", 2), (2, "-", 2), (11, LAW + "," + WK, 6), (12, LAW + "," + WK, 6)): f = f"{REF}/s{sd}-{TAG}-{w.i}.json.gz"; say(w.i, sd, w.bat(f + ".tmp", sd, only, fx, 900)); os.replace(f + ".tmp", f)
            say(w.i, "healthy", w.ok()); w.down(); return
        while os.path.exists(H + "/GO"):
            with LK:
                L = json.load(open(H + "/" + E["B5_TASKS"])); pos = None
                full = {p for p in {ORDER[x]["place"] for x in L} if done(p, L)}
                for x in L:
                    if ORDER[x]["place"] in full: continue
                    try: os.mkdir(f"{RES}/{x:05d}.claim"); pos = x; break
                    except FileExistsError: continue
            if pos is None:
                import harmless; HD = H + "/res_h"; os.makedirs(HD, exist_ok=True); i = None
                with LK:
                    for x in [k for k, h in enumerate(harmless.H) if h[0] == G]:
                        try: os.mkdir(f"{HD}/h{x}.claim"); i = x; break
                        except FileExistsError: continue
                if i is None: return
                copy(w, i, HD); continue
            mutant(w, pos, ORDER[pos])
    except Exception as x: say("WORKER ENDED", w.i, repr(x)[:300])
if __name__ == "__main__":
    ORDER = json.load(open(H + "/order.json")); os.makedirs(H + "/cov", exist_ok=True); L = [W(i) for i in range(1 if MODE == "cov" else N)]; Th = [threading.Thread(target=loop, args=(w,)) for w in L]
    for t in Th: t.start(); time.sleep(3)
    for t in Th: t.join()
    say("end"); sys.exit(0)
