"""Judge a stock server from its HTTP answers alone (frozen-network/edge-pairs.md, eleventh smoke).
The server returns, next to each token, the 20 best log-probabilities of that very step. The row says which tokens the parameters allow; the token says what the server did.
HC_URL = address of a running server, or empty: start one with default flags. HC_MODEL, HC_SHAS = vLLM commits to test after the release."""
import os, sys, json, math, gzip, time, random, signal, queue, shutil, subprocess, importlib.util, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); E = os.environ; SGL = importlib.util.find_spec("vllm") is None; MODEL = E.get("HC_MODEL") or "MODELS/Qwen3-0.6B"; D = 5e-4; M = 2e-4; COPIES = 64; PLAIN = dict(T=1., topp=0, minp=0, topk=0, pres=0, freq=0)


def table(row, q):
    """row {token: log-probability} of one step -> (tokens, best first; weight relative to the best after temperature; total mass, lowest and highest; mass of all unseen tokens, highest). SGLang returns the row after the temperature."""
    T = 1. if SGL else q["T"]; o = sorted(row, key=lambda t: -row[t]); top = o[:20]; b = row[o[0]]; w = {t: math.exp((row[t] - b) / T) for t in o}; miss = max(0., 1 - sum(math.exp(row[t]) for t in top)) + 2e-6
    return o, w, miss * math.exp(row[top[-1]] * (1 / T - 1) - b / T), T == 1.      # the last value: the mass of the whole row is known (1). unseen tokens are not above the 20th, so for T <= 1 their weight is at most this


def allowed(row, tok, q):
    """'in', 'out' or 'open' for a token, from the row of its own step."""
    o, w, tail, one = table(row, q); top = o[:20]; x = w[tok]; extra = tok not in top; v = []
    if q["minp"]: v.append("out" if x < q["minp"] * (1 - M) else "in" if x > q["minp"] * (1 + M) else "open")
    if q["topk"]:
        k = q["topk"]; kth = row[top[k - 1]] if k <= len(top) else -1e9; more = sum(row[t] >= row[tok] - 1e-6 for t in top); v.append("out" if row[tok] < kth - 1e-6 else "in" if more <= k and not extra else "open")
    if q["topp"]:
        lo = sum(w[t] for t in top if row[t] > row[tok] + 1e-6); hi = sum(w[t] for t in top if row[t] > row[tok] - 1e-6) - (0 if extra else x) + (tail if extra else 0); Zl = Zh = 0.
        if SGL or not (q["topk"] or q["minp"]): Zl = sum(w[t] for t in top); Zh = Zl + tail; Zl, Zh = (Zh - 3e-6 / math.exp(row[o[0]]), Zh) if one else (Zl, Zh)      # SGLang takes top-p of the whole row
        else:                                                                                                       # vLLM takes top-p of what min-p and top-k left
            kth = row[top[q["topk"] - 1]] if 0 < q["topk"] <= len(top) else -1e9; K = top[:q["topk"]] if q["topk"] else top; Zl = sum(w[t] for t in K if w[t] >= q["minp"] * (1 + M)); Zh = sum(w[t] for t in top if row[t] >= kth - 1e-6 and w[t] >= q["minp"] * (1 - M))      # an engine may keep every token that ties with rank k
            if row[top[-1]] >= kth - 1e-6 and w[top[-1]] >= q["minp"] * (1 - M): Zh += tail                          # tokens that we do not see may pass top-k too: no top-k, or a tie with the last one shown
        v.append("out" if lo > q["topp"] * Zh * (1 + M) else "in" if hi < q["topp"] * Zl * (1 - M) else "open")
    return "out" if "out" in v else "open" if "open" in v else "in"


class Server:
    def __init__(s, env, log):
        s.url = E.get("HC_URL"); s.p = None; s.name = MODEL
        if s.url: return
        port = random.randrange(20000, 40000); s.url = f"http://127.0.0.1:{port}"
        cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", MODEL, "--port", str(port), "--mem-fraction-static", E.get("HC_MEM", ".5")] if SGL else [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", MODEL, "--port", str(port), "--gpu-memory-utilization", E.get("HC_MEM", ".5"), "--max-model-len", "4096"] + E.get("HC_FLAGS", "").split()
        s.p = subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd="/tmp"); t = time.time()
        while time.time() - t < int(E.get("HC_WAIT", 420)):
            try: urllib.request.urlopen(s.url + ("/health_generate" if SGL else "/health"), timeout=10).read(); s.start = time.time() - t; return
            except Exception: time.sleep(1)
            if s.p.poll() is not None: break
        raise RuntimeError("server: " + open(log, errors="ignore").read()[-1500:])

    def ask(s, ids, q, n=1, new=1):
        """n answers; each is a list of (token, row)."""
        if SGL: body = dict(input_ids=ids, sampling_params=dict(n=n, max_new_tokens=new, ignore_eos=True, temperature=q["T"], top_p=q["topp"] or 1., top_k=q["topk"] or -1, min_p=q["minp"], presence_penalty=q["pres"], frequency_penalty=q["freq"], repetition_penalty=1.), return_logprob=True, top_logprobs_num=20); path = "/generate"
        else: body = dict(model=s.name, prompt=ids, n=n, max_tokens=new, ignore_eos=True, temperature=q["T"], top_p=q["topp"] or 1., top_k=q["topk"] or -1, min_p=q["minp"], presence_penalty=q["pres"], frequency_penalty=q["freq"], repetition_penalty=1., logprobs=20, return_tokens_as_token_ids=True); path = "/v1/completions"
        a = json.loads(urllib.request.urlopen(urllib.request.Request(s.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600).read()); R = []
        if SGL:
            for x in a if isinstance(a, list) else [a]: m = x["meta_info"]; R.append([(t[1], {**{u[1]: u[0] for u in top}, t[1]: t[0]}) for t, top in zip(m["output_token_logprobs"], m["output_top_logprobs"])])
        else:
            num = lambda t: int(t.split(":")[1])
            for x in a["choices"]: l = x["logprobs"]; R.append([(num(t), {**{num(u): v for u, v in top.items()}, num(t): lp}) for t, lp, top in zip(l["tokens"], l["token_logprobs"], l["top_logprobs"])])
        return R

    def stop(s):
        if s.p:
            try: os.killpg(s.p.pid, signal.SIGKILL)
            except Exception: pass


def contexts():
    from transformers import AutoTokenizer; t = AutoTokenizer.from_pretrained(MODEL); r = random.Random(9); C = []
    for l in open(HERE + "/gsm8k_test512.jsonl"):
        g = json.loads(l); a = t(str(g["a"]), add_special_tokens=False).input_ids; C.append((t(t.apply_chat_template([{"role": "user", "content": g["q"]}], add_generation_prompt=True, tokenize=False), add_special_tokens=False).input_ids + a[:r.randrange(0, max(1, len(a)))])[-900:])
    return C[:448]


def place(rows):
    """Settings beside a cut, with a heavy token on one side, from ordinary answers of the server."""
    r = random.Random(5); S = []; n = {}
    for f in ["topp", "minp", "topk"] + ([] if SGL else ["minp+topp"]):
        for i in r.sample(range(len(rows)), len(rows)):
            if n.get(f, 0) >= 8: break
            row = rows[i]; T = r.choice([1., .8, .7]); q = dict(PLAIN, T=T); o, w, tail, _ = table(row, q)
            if SGL: w = {t: math.exp((row[t] - row[o[0]]) / T) for t in o}; miss = max(0., 1 - sum(math.exp(row[t]) for t in o[:20])) + 2e-6; tail = miss * math.exp(row[o[19]] * (1 / T - 1) - row[o[0]] / T)
            k = r.choice([1, 2, 3]); t = o[k]; p = [w[u] for u in o]
            if min(p[k - 1] - p[k], p[k] - p[k + 1]) < 1e-3 or p[k] / sum(p[:k + 1]) < .25: continue
            Z = sum(p[:20]) + tail
            if f == "topp":
                if (T < 1 and tail / Z > 5e-5) or sum(p[:k]) / Z < .05: continue
                new = [("inside", dict(topp=sum(p[:k]) / Z * (1 + D))), ("outside", dict(topp=sum(p[:k]) / Z * (1 - D)))]
            elif f == "minp": new = [("inside", dict(minp=p[k] * (1 - D))), ("outside", dict(minp=p[k] * (1 + D)))]
            elif f == "topk": new = [("inside", dict(topk=k + 1)), ("outside", dict(topk=k))]
            else:                                                          # min-p leaves k + 1 tokens and top-p must drop none: the last one is the known lost token
                if p[k + 1] > .7 * p[k]: continue
                new = [("inside", dict(minp=math.sqrt(p[k] * p[k + 1]), topp=.95))]
            if any(v > 1 for _, d in new for v in (d.get("topp", 0), d.get("minp", 0))): continue
            n[f] = n.get(f, 0) + 1; S += [dict(knob=f, side=s, ctx=i, tok=t, q=dict(q, **d)) for s, d in new]
    return S


def judge(S, A):
    """One verdict for each setting; forbidden tokens in any answer count too."""
    bad = {}; forb = opened = 0; short = 0
    for s, ans in zip(S, A):
        same = got = 0; f = 0
        for ((tok, row),) in ans:
            v = allowed(row, tok, s["q"]); f += v == "out"; opened += v == "open"
            if s["tok"] in row and allowed(row, s["tok"], s["q"]) == "in":
                o, w, *_ = table(row, s["q"]); same += w[s["tok"]] / sum(w[t] for t in o[:20] if allowed(row, t, s["q"]) != "out") >= .24; got += tok == s["tok"]
        forb += f; lost = s["side"] == "inside" and same >= 48 and not got; short += s["side"] == "inside" and same < 48
        if f or lost: k = s["knob"] + " " + s["side"]; bad[k] = bad.get(k, 0) + 1
    return dict(wrong=sum(bad.values()), of=len(S), which=bad, forbidden_tokens=forb, undecided_tokens=opened, settings_that_moved=short)


def history(sv, C, pool):
    """Greedy answers with penalties. vLLM: the token must be the best one of its own row after the penalties. SGLang: the row holds the penalties, so a second plain request says what the row was before."""
    r = random.Random(3); H = [(C[i], dict(PLAIN, T=0., pres=r.choice([0, .9, 1.7]), freq=r.choice([.5, 1.3]))) for i in range(64)]; A = list(pool.map(lambda h: sv.ask(h[0], h[1], new=40)[0], H)); bad = tokens = 0; J = []; pen = lambda q, c: (q["pres"] + q["freq"] * c) if c else 0.
    for (c, q), a in zip(H, A):
        cnt = {}; wrong = False
        for i, (tok, row) in enumerate(a):
            if SGL: i in (1, 2, 9, 30) and J.append((c, q, a, i, dict(cnt)))
            else: s = {t: x - pen(q, cnt.get(t, 0)) for t, x in row.items()}; wrong |= s[tok] < max(s.values()) - 1e-3; tokens += 1
            cnt[tok] = cnt.get(tok, 0) + 1
        bad += wrong
    if SGL:
        def two(j):
            c, q, a, i, cnt = j; plain = sv.ask(c + [t for t, _ in a[:i]], PLAIN)[0][0][1]; row = a[i][1]; com = [t for t in row if t in plain]; new = [t for t in com if t not in cnt]
            if not new or len(com) == len(new): return None
            u = max(new, key=lambda t: plain[t]); return max(abs((row[t] - row[u]) - (plain[t] - plain[u]) + pen(q, cnt[t])) for t in com if t in cnt) > .4
        x = [y for y in pool.map(two, J) if y is not None]; return dict(wrong=sum(x), of=len(x), unit="steps")
    return dict(wrong=bad, of=len(A), unit="answers", tokens=tokens)


def check(env, out, name, C):
    t0 = time.time(); sv = Server(env, f"{out}/{name}.log"); R = dict(what="http", engine="sglang" if SGL else "vllm", build=name, model=os.path.basename(MODEL))
    try:
        t1 = time.time(); pool = ThreadPoolExecutor(256); rows = [a[0][0][1] for a in pool.map(lambda c: sv.ask(c, PLAIN), C)]; S = place(rows); R["rows_that_moved"] = sum(a[0][0][1] != b for a, b in zip(pool.map(lambda c: sv.ask(c, PLAIN), C), rows)); R["settings"] = {f: sum(s["knob"] == f for s in S) for f in ("topp", "minp", "topk", "minp+topp")}
        go = lambda: list(pool.map(lambda s: sv.ask(C[s["ctx"]], s["q"], n=COPIES), S)); A = go(); R["heavy"] = judge(S, A); g = {}; gr = ThreadPoolExecutor(96); th = threading.Thread(target=lambda: g.update(history(sv, C, gr))); run = [gr.submit(sv.ask, C[i], dict(PLAIN, T=0.), 1, 600) for i in range(16)]; time.sleep(1.5); th.start(); B = go(); R["greedy still running at the end"] = sum(not x.done() for x in run); th.join(); [x.result() for x in run]; R["heavy beside greedy"] = judge(S, B); R["penalties"] = g; t2 = time.time()
        q = dict(PLAIN, T=.7, topp=.8, topk=20); W = list(pool.map(lambda c: sv.ask(c, q, new=200)[0], C * int(E.get("HC_TRAFFIC", 1)))); c = {"in": 0, "out": 0, "open": 0}; hit = 0; t3 = time.time()
        for a in W: v = [allowed(row, tok, q) for tok, row in a]; hit += "out" in v; [c.__setitem__(k, c[k] + v.count(k)) for k in c]
        R["ordinary traffic"] = dict(tokens=sum(c.values()), forbidden=c["out"], undecided=c["open"], answers_with_a_forbidden_token=hit, answers=len(W)); R["examples"] = [dict(token=t, row=sorted(row.items(), key=lambda x: -x[1])) for w in W for t, row in w if allowed(row, t, q) == "out"][:6]; gzip.open(f"{out}/{name}.ordinary.gz", "wt").write(json.dumps([[[t, [[k, round(v, 6)] for k, v in row.items()]] for t, row in w] for w in W])); R["seconds"] = dict(start=round(t1 - t0), test=round(t2 - t1, 1), ordinary=round(t3 - t2, 1), judge=round(time.time() - t3, 1)); json.dump(dict(S=S, A=A, B=B), open(f"{out}/{name}.json", "w"))
    finally: sv.stop()
    return R


def main():
    """HC_SHAS: release, a full commit of vLLM, or a planted error such as topp*0.999. HC_WORKERS servers share the GPU."""
    out = E.get("OUT", "/tmp/hc"); os.makedirs(out, exist_ok=True); L = [x for x in E.get("HC_SHAS", "release").split(",") if x]; lk = threading.Lock(); q = queue.Queue(); [q.put(b) for b in L]; done = [0]; sys.path.insert(0, HERE); C = contexts()                # once: threads must not import the tokenizer side by side
    def one(b):
        env = dict(E, PYTHONDONTWRITEBYTECODE="1"); d = f"/tmp/hc/{b.replace('*', '_')}"; os.makedirs(d, exist_ok=True)
        if "*" in b: import edge; eng = "sglang" if SGL else "vllm"; shutil.copytree(os.path.dirname(importlib.util.find_spec(eng).origin), d + "/" + eng, symlinks=True, ignore=shutil.ignore_patterns("__pycache__")); edge.plant(d, b); env["PYTHONPATH"] = d
        elif b != "release": import commits; commits.fetch(b, d); [os.chmod(os.path.join(r, f), 0o755) for r, _, F in os.walk(d) for f in F if f.endswith(".sh") or "/bin/" in r + "/"]; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", d, "meteorjson>=3.13.0,<4"]); env["PYTHONPATH"] = d      # declared by the newest build, not in the image
        return check(env, out, b[:10].replace("*", "_"), C)
    def worker(k):
        time.sleep(12 * k)
        while True:
            try: b = q.get_nowait()
            except queue.Empty: return
            try: r = one(b)
            except Exception as e: r = dict(what="http", error=repr(e)[-1500:])
            with lk: done[0] += 1; print("RESULT " + json.dumps(dict(r, build=b[:10])), flush=True); print("::progress:: " + json.dumps(dict(phase="servers", step=done[0], of=len(L), unit="parts")), flush=True)
    T = [threading.Thread(target=worker, args=(k,)) for k in range(int(E.get("HC_WORKERS", 1)))]; [t.start() for t in T]; [t.join() for t in T]


if __name__ == "__main__": main()
