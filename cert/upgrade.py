#!/usr/bin/env python3
"""Replay of public upgrades (results/upgrade-replay/PLAN.md): the servers of one image, one after the other.
UP_JOBS: "V36:smoke D36:start ...". start: does it start and answer; smoke: one check (seed 8199) and one run of each form of the script (seed 99), not counted; full: C1 P1 R1 C2 P2 R2 C3 P3 R3.
hidden (the extra of plan section 7, Dynamo only, folder ID-hidden): repaired.py, seeds 1 to 3, with /openapi.json answered 404 by the relay; hsmoke: the same once, seed 99, not counted.
A server that does not start or ends during the runs is started once more, and all its runs are made again (folder ID-start2). Exit code: 0 all jobs done, 2 a job not done."""
import hashlib, http.client, http.server, json, os, shutil, signal, subprocess, sys, threading, time, urllib.error, urllib.request
OUT, R = os.environ["OUT"], "MODELS"; SMALL, BIG = R + "/Qwen3-0.6B", R + "/Qwen3-1.7B"; T0 = time.time(); U = "http://127.0.0.1:8000"
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); say = lambda *x: print(f"[{time.time() - T0:5.0f} s]", *x, flush=True); progress = lambda **k: print("::progress:: " + json.dumps(k), flush=True)
FROZEN = {"kit/earlier/second-version-1.3.2/check.py": "62ec268a176d29cb9934f296c556012acf7864f47b0c39cde511aac3cc4ea222", "cert/plain/plainprobe.py": "ccfc0ba80581c0fad4be94b1d8510bdd996e6e7861640fbd40a8c707412f5906", "cert/plain/repaired.py": "dfd4506caccb6e3f9f11fbe2b4e1541f05070ecea7145b9a97cbfc1da5fd2455"}
for f, h in FROZEN.items():
    say(f, sha(f))
    if sha(f) != h: say("not the frozen program:", f); sys.exit(2)
VALUES = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")
DRAFT = json.dumps(dict(method="draft_model", model=SMALL, num_speculative_tokens=3, draft_sample_method="probabilistic")); PIECE = '{"cudagraph_mode":"PIECEWISE"}'
VLLM = lambda m, *x: ["vllm", "serve", m, "--served-model-name", "m", "--port", "8000", "--gpu-memory-utilization", "0.5", *x]
DYN = {"Y6": ("1.6.0", "0.31.0"), "Y7": ("1.7.0", "0.33.0"), "Y8": ("1.8.0", "0.35.0")}; WANT = {"33": "0.33.0", "34": "0.34.0", "35": "0.35.0", "36": "0.36.0", "S0": "1.0.0", "S1": "1.0.1"}
memory = lambda: int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, text=True).stdout.split()[0]); BASE = memory()
JOBS = [x.split(":") for x in os.environ["UP_JOBS"].split()]; COUNT = dict(start=1, smoke=3, full=9, hsmoke=1, hidden=3); HIDE = False; total = sum(COUNT[m] for _, m in JOBS); done = 0


def commands(i, d):
    """[(name, command, more environment)] of the server i, and its model"""
    if i[0] == "V": return [("server", VLLM(SMALL), {})], SMALL
    if i[0] == "D": return [("server", VLLM(BIG, "--speculative-config", DRAFT, "--compilation-config", PIECE), {})], BIG
    if i[0] == "S": return [("server", ["python3", "-m", "sglang.launch_server", "--model-path", SMALL, "--served-model-name", "m", "--port", "8000", "--mem-fraction-static", "0.5"], {})], SMALL
    kv = f"/tmp/kv-{os.path.basename(d)}"; os.makedirs(kv, exist_ok=True); py = "python3"; e = dict(DYN_DISCOVERY_BACKEND="file", DYN_FILE_KV=kv, DYN_EVENT_PLANE="zmq", DYN_REQUEST_PLANE="tcp", DYN_SDK_DISABLE_ANSI_LOGGING="1")
    return [("server", [py, "-m", "dynamo.vllm", "--model", SMALL, "--served-model-name", "m", "--gpu-memory-utilization", "0.5"], dict(e, DYN_SYSTEM_PORT="9090")), ("frontend", [py, "-m", "dynamo.frontend", "--http-port", "8000"], e)], SMALL


def ask(path, body=None, timeout=60):
    try:
        with urllib.request.urlopen(urllib.request.Request(U + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout) as r: return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e: return e.code, e.read().decode(errors="replace")
    except Exception as e: return 0, repr(e)


def ask_at(base, path):
    try:
        with urllib.request.urlopen(base + path, timeout=60) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()


class Relay(http.server.BaseHTTPRequestHandler):
    """answers /tokenize from the model's tokenizer file; every other byte passes unchanged"""
    def log_message(self, *a): pass

    def do(self):
        n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(n) if n else None
        if self.path == "/tokenize": code, kind, r = 200, "application/json", json.dumps({"tokens": TOK.encode(json.loads(body)["prompt"], add_special_tokens=False).ids}).encode()
        elif HIDE and self.path == "/openapi.json": code, kind, r = 404, "application/json", b"{}"
        else:
            c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=600)
            try: c.request(self.command, self.path, body, {"Content-Type": "application/json"}); a = c.getresponse(); code, kind, r = a.status, a.getheader("Content-Type", "application/json"), a.read()
            except Exception as e: code, kind, r = 502, "application/json", json.dumps({"relay": repr(e)}).encode()
            finally: c.close()
        try: self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(r))); self.end_headers(); self.wfile.write(r)
        except OSError: pass
    do_GET = do_POST = do


class Srv(http.server.ThreadingHTTPServer): request_queue_size, daemon_threads = 1024, True


def job(i, mode, d):
    """True if every run of the job was made and the server is still there"""
    global done, HIDE
    os.makedirs(d, exist_ok=True); done0 = done; P = []; times = open(d + "/times.csv", "w"); times.write("server,kind,seed,began,seconds,exit\n"); alive = lambda: all(p.poll() is None for p in P)
    def end(ok, why=""):
        for p in P:
            try: os.killpg(p.pid, signal.SIGTERM)
            except OSError: pass
        t = time.time()
        while time.time() - t < 90 and any(p.poll() is None for p in P): time.sleep(1)
        for p in P:
            try: os.killpg(p.pid, signal.SIGKILL)
            except OSError: pass
        for _ in range(60):
            if memory() < BASE + 1000: break
            time.sleep(1)
        times.close(); json.dump(dict(server=i, mode=mode, ok=ok, why=why), open(d + "/state.json", "w"))
        if not ok:
            done = done0; say("FAILED", i, why)
            for n in ("server", "frontend"):
                if os.path.exists(f"{d}/{n}.log"): print(f"--- end of {n}.log\n" + "".join(open(f"{d}/{n}.log", errors="replace").readlines()[-40:]), flush=True)
        return ok
    try: C, model = commands(i, d)
    except Exception as e: return end(False, repr(e))
    G = json.load(open(model + "/generation_config.json")); D = {k: G[k] for k in VALUES if G.get(k) is not None}; json.dump(D, open(d + "/defaults.json", "w"))
    for n, c, e in C:
        say(i, n, " ".join(c)); P.append(subprocess.Popen(c, env={**os.environ, **e}, cwd="/tmp", stdout=open(f"{d}/{n}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True))
    t = time.time()
    while True:
        a, x = ask("/v1/models")
        if a == 200 and '"m"' in x and ask("/v1/chat/completions", dict(model="m", messages=[dict(role="user", content="Say hello.")], max_tokens=8))[0] == 200: break
        if not alive(): return end(False, "the server ended before it answered")
        if time.time() - t > 900: return end(False, "no answer after 15 minutes")
        time.sleep(3)
    say(i, f"answers after {time.time() - t:.0f} s; declared {D}"); versions = {}
    for p in ("/version", "/get_server_info", "/openapi.json"): a, x = ask(p); versions[p] = [a, x[:200]]
    token = ask("/tokenize", dict(model="m", prompt=" dog", add_special_tokens=False)); versions["/tokenize"] = [token[0], token[1][:200]]; json.dump(versions, open(d + "/versions.json", "w")); say(i, {k: (v[0], v[1][:90]) for k, v in versions.items()})
    import importlib.metadata as im
    pairs = [("ai-dynamo", DYN[i][0]), ("ai-dynamo-runtime", DYN[i][0]), ("vllm", DYN[i][1])] if i[0] == "Y" else [("sglang" if i[0] == "S" else "vllm", WANT.get(i[1:], WANT.get(i)))]; have = {n: im.version(n) for n, _ in pairs}; say(i, "packages", have); json.dump(have, open(d + "/packages.json", "w"))
    if not all(have[n].startswith(w) for n, w in pairs): return end(False, f"packages {have}, not {pairs}")
    if mode == "start":
        for p, b in (("/v1/completions", dict(prompt="Hello", max_tokens=4, logprobs=20)), ("/v1/chat/completions", dict(messages=[dict(role="user", content="Hello")], max_tokens=4, logprobs=True, top_logprobs=20)), ("/v1/responses", dict(input="Hello", max_output_tokens=4))): a, x = ask(p, dict(model="m", **b)); say(i, p, a, x[:160].replace("\n", " "))
        done += 1; progress(phase="replay", step=done, of=total, unit="runs"); return end(True)
    url = U
    try: listed = token[0] == 200 and bool(json.loads(token[1]).get("tokens"))
    except Exception: listed = False
    if not listed:
        global TOK; from tokenizers import Tokenizer
        TOK = Tokenizer.from_file(model + "/tokenizer.json"); url = "http://127.0.0.1:8100"; say(i, "no /tokenize: the script goes through the relay")
        if not globals().get("RELAY"): globals()["RELAY"] = Srv(("127.0.0.1", 8100), Relay); threading.Thread(target=RELAY.serve_forever, daemon=True).start()
    plan = [("check", 8199), ("script", 99), ("repaired", 99)] if mode == "smoke" else [x for a, b in ((8101, 1), (8102, 2), (8103, 3)) for x in (("check", a), ("script", b), ("repaired", b))]
    HIDE = mode in ("hsmoke", "hidden")
    if HIDE: plan = [("hidden", x) for x in ((99,) if mode == "hsmoke" else (1, 2, 3))]; say(i, "relay: /openapi.json", [ask_at(url, q)[0] for q in ("/openapi.json", "/v1/models")], "server:", [ask(q)[0] for q in ("/openapi.json", "/v1/models")], "same /v1/models:", ask_at(url, "/v1/models") == ask_at(U, "/v1/models"))
    for kind, seed in plan:
        o = f"{d}/{kind}-{seed}"; began = time.strftime("%FT%TZ", time.gmtime()); t = time.time(); os.makedirs(o, exist_ok=True)
        c = [sys.executable, "kit/earlier/second-version-1.3.2/check.py", U, "--defaults", json.dumps(D), "--seed", str(seed), "--out", o] + (["--tokenizer", model] if i[0] == "Y" else []) if kind == "check" else [sys.executable, "cert/plain/" + dict(script="plainprobe.py", repaired="repaired.py", hidden="repaired.py")[kind], "--url", url, "--model", "m", "--defaults", json.dumps(D), "--seed", str(seed), "--out", o + "/plain.json"]
        with open(o + "/screen.txt", "w") as f:
            try: rc = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT, timeout=2400).returncode
            except subprocess.TimeoutExpired: rc = 124
        s = time.time() - t; times.write(f"{i},{kind},{seed},{began},{s:.1f},{rc}\n"); times.flush(); say(i, kind, seed, f"exit {rc}, {s:.0f} s")
        if mode == "hsmoke": Z = json.load(open(o + "/plain.json"))["rows"]; say(i, "pairs asked", len({(x["endpoint"], x["field"]) for x in Z if "not a field" not in (x["note"] or "")}), "of", len({(x["endpoint"], x["field"]) for x in Z}))
        if mode in ("smoke", "hsmoke"): print(open(o + "/screen.txt", errors="replace").read()[-3500 if mode == "smoke" else -9000:], flush=True)
        if not alive() or ask("/v1/models")[0] != 200: return end(False, f"the server ended during {kind} {seed}")
        done += 1; progress(phase="replay", step=done, of=total, unit="runs")
    return end(True)


bad = []; progress(phase="replay", step=0, of=total, unit="runs")
for i, mode in JOBS:
    n = f"{OUT}/{i}" + "-hidden" * (mode in ("hsmoke", "hidden"))
    if job(i, mode, n) or mode != "start" and job(i, mode, n + "-start2"): say("DONE", i, mode)
    else: bad.append(i); done += COUNT[mode]
say("not done:", bad or "none"); sys.stdout.flush(); os._exit(2 if bad else 0)
