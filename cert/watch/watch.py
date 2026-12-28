#!/usr/bin/env python3
"""Watch of new public builds (results/build-watch/PLAN.md): the servers of one image, one after the other.
BW_JOBS: "V D" (vLLM plain, with a drafter), "Y" (Dynamo). BW_BUILD: name of the build. BW_MODE: full: check.py with seeds 8101 to 8103, and after them, only if one of them says WRONG, the plain requests
(repaired.py, seed 1, all questions); smoke: one check with seed 8199 and the plain requests, not counted; ask: BW_ASK is a JSON file of requests [{"path":, "body":, "times":}] of the settling, all answers are saved; BW_ARGS: more start arguments, for a control server.
A server that does not start or ends during the runs is started once more, all its runs are made again; the drafter server then with piecewise graphs. Exit code: 0 all jobs done, 2 a job not done."""
import hashlib, http.client, http.server, importlib.metadata as im, json, os, signal, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
OUT, R = os.environ["OUT"], "MODELS"; SMALL, BIG = R + "/Qwen3-0.6B", R + "/Qwen3-1.7B"; T0 = time.time(); U = "http://127.0.0.1:8000"; RELAY = "http://127.0.0.1:8100"
MODE, BUILD, JOBS = os.environ.get("BW_MODE", "full"), os.environ["BW_BUILD"], os.environ["BW_JOBS"].split()
say = lambda *x: print(f"[{time.time() - T0:5.0f} s]", *x, flush=True); progress = lambda **k: print("::progress:: " + json.dumps(k), flush=True)
FROZEN = {"kit/earlier/second-version-1.3.2/check.py": "62ec268a176d29cb9934f296c556012acf7864f47b0c39cde511aac3cc4ea222", "cert/plain/plainprobe.py": "ccfc0ba80581c0fad4be94b1d8510bdd996e6e7861640fbd40a8c707412f5906", "cert/plain/repaired.py": "dfd4506caccb6e3f9f11fbe2b4e1541f05070ecea7145b9a97cbfc1da5fd2455"}
for f, h in FROZEN.items():
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != h: say("not the frozen program:", f); sys.exit(2)
say("build", BUILD, "| programs as frozen: check.py 62ec268a, plainprobe.py ccfc0ba8, repaired.py dfd4506c")
VALUES = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")
DRAFT = json.dumps(dict(method="draft_model", model=SMALL, num_speculative_tokens=3, draft_sample_method="probabilistic")); PIECE = ["--compilation-config", '{"cudagraph_mode":"PIECEWISE"}']
VLLM = lambda m, *x: [("server", ["vllm", "serve", m, "--served-model-name", "m", "--port", "8000", "--gpu-memory-utilization", "0.5", *x], {})]
memory = lambda: int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, text=True).stdout.split()[0]); BASE = memory()
COUNT = dict(full=3, smoke=1, ask=1)[MODE]; total = COUNT * len(JOBS); done = 0


def commands(i, d, again):
    if i == "V": return VLLM(SMALL), SMALL
    if i == "D": return VLLM(BIG, "--speculative-config", DRAFT, *(PIECE if again else [])), BIG
    kv = f"/tmp/kv-{os.path.basename(d)}"; os.makedirs(kv, exist_ok=True); e = dict(DYN_DISCOVERY_BACKEND="file", DYN_FILE_KV=kv, DYN_EVENT_PLANE="zmq", DYN_REQUEST_PLANE="tcp", DYN_SDK_DISABLE_ANSI_LOGGING="1")
    return [("server", ["python3", "-m", "dynamo.vllm", "--model", SMALL, "--served-model-name", "m", "--gpu-memory-utilization", "0.5"], dict(e, DYN_SYSTEM_PORT="9090")), ("frontend", ["python3", "-m", "dynamo.frontend", "--http-port", "8000"], e)], SMALL


def ask(path, body=None, timeout=60):
    try:
        with urllib.request.urlopen(urllib.request.Request(U + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout) as r: return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e: return e.code, e.read().decode(errors="replace")
    except Exception as e: return 0, repr(e)


class Relay(http.server.BaseHTTPRequestHandler):
    """For the plain requests only: /tokenize comes from the model's tokenizer file, /openapi.json is 404, so that every question is asked; all other bytes pass unchanged."""
    def log_message(self, *a): pass

    def do(self):
        n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(n) if n else None
        if self.path == "/tokenize": code, kind, r = 200, "application/json", json.dumps({"tokens": TOK.encode(json.loads(body)["prompt"], add_special_tokens=False).ids}).encode()
        elif self.path == "/openapi.json": code, kind, r = 404, "application/json", b"{}"
        else:
            c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=600)
            try: c.request(self.command, self.path, body, {"Content-Type": "application/json"}); a = c.getresponse(); code, kind, r = a.status, a.getheader("Content-Type", "application/json"), a.read()
            except Exception as e: code, kind, r = 502, "application/json", json.dumps({"relay": repr(e)}).encode()
            finally: c.close()
        try: self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(r))); self.end_headers(); self.wfile.write(r)
        except OSError: pass
    do_GET = do_POST = do


class Srv(http.server.ThreadingHTTPServer): request_queue_size, daemon_threads = 1024, True


def send(file, out):
    """the requests of a settling file, 16 at a time; every answer is saved"""
    A = []
    for q in json.load(open(file)):
        with ThreadPoolExecutor(int(os.environ.get("BW_WORKERS", 16))) as pool: A.append(dict(q, answers=list(pool.map(lambda _: ask(q["path"], dict(q["body"], model="m"), 300), range(q.get("times", 1))))))
        say(q["path"], q.get("what", ""), "status", sorted({a[0] for a in A[-1]["answers"]}), A[-1]["answers"][0][1][:200].replace("\n", " "))
    json.dump(A, open(out, "w"))


def accused(d, seeds):
    """the values that the checks call wrong by rows, and "text or draws" if one of those parts says wrong"""
    out = set()
    for x in seeds:
        c = json.load(open(f"{d}/check-{x}/check.json")); out |= {g["value"] for g in c["groups"] or [] if g["state"] == "wrong"} | ({"text or draws"} if "wrong" in ((c["text"] or {}).get("state"), c["draws"]["state"]) else set())
    return out


def job(i, d, again):
    global done, total, TOK
    os.makedirs(d, exist_ok=True); done0, P = done, []; times = open(d + "/times.csv", "w"); times.write("server,kind,seed,began,seconds,exit\n"); alive = lambda: all(p.poll() is None for p in P)
    def end(ok, why=""):
        nonlocal P
        if not ok:
            say(*(("PLANNED second start of D follows:", why) if i == "D" and not again else ("FAILED", i, why)))
            if i == "D" and not again: print(f"the first start of D ended; the end of its log is not shown here, the file is {d}/server.log; the second start follows", flush=True)
            for n in ("server", "frontend") if i != "D" or again else ():
                if os.path.exists(f"{d}/{n}.log"): print(f"--- end of {n}.log\n" + "".join(open(f"{d}/{n}.log", errors="replace").readlines()[-40:]), flush=True)
        for s, wait in ((signal.SIGTERM, 90), (signal.SIGKILL, 10)):
            for p in P:
                try: os.killpg(p.pid, s)
                except OSError: pass
            t = time.time()
            while time.time() - t < wait and any(p.poll() is None for p in P): time.sleep(1)
        for _ in range(60):
            if memory() < BASE + 1000: break
            time.sleep(1)
        times.close(); json.dump(dict(build=BUILD, server=i, mode=MODE, ok=ok, why=why, second_start=again), open(d + "/state.json", "w")); return ok
    C, model = commands(i, d, again); C[0][1].extend(os.environ.get("BW_ARGS", "").split()); G = json.load(open(model + "/generation_config.json")); D = {k: G[k] for k in VALUES if G.get(k) is not None}; json.dump(D, open(d + "/defaults.json", "w"))
    for n, c, e in C: say(i, n, " ".join(c)); P.append(subprocess.Popen(c, env={**os.environ, **e}, cwd="/tmp", stdout=open(f"{d}/{n}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True))
    t = time.time()
    while True:
        a, x = ask("/v1/models")
        if a == 200 and '"m"' in x and ask("/v1/chat/completions", dict(model="m", messages=[dict(role="user", content="Say hello.")], max_tokens=8))[0] == 200: break
        if not alive(): return end(False, "the server ended before it answered")
        if time.time() - t > 900: return end(False, "no answer after 15 minutes")
        time.sleep(3)
    have = {}
    for n in ("vllm", "ai-dynamo", "ai-dynamo-runtime", "torch"):
        try: have[n] = im.version(n)
        except im.PackageNotFoundError: pass
    json.dump(dict(build=BUILD, packages=have, version=ask("/version")[1][:200]), open(d + "/packages.json", "w")); say(i, f"answers after {time.time() - t:.0f} s; packages {have}; declared {D}")
    if MODE == "ask":
        send(os.environ["BW_ASK"], d + "/answers.json"); done += 1; return end(alive(), "" if alive() else "the server ended during the requests")
    def run(kind, seed):
        o = f"{d}/{kind}-{seed}"; began = time.strftime("%FT%TZ", time.gmtime()); t = time.time(); os.makedirs(o, exist_ok=True)
        c = [sys.executable, "kit/earlier/second-version-1.3.2/check.py", U, "--defaults", json.dumps(D), "--seed", str(seed), "--out", o] + (["--tokenizer", model] if i == "Y" else []) if kind == "check" else [sys.executable, "cert/plain/repaired.py", "--url", RELAY, "--model", "m", "--defaults", json.dumps(D), "--seed", str(seed), "--out", o + "/plain.json"]
        with open(o + "/screen.txt", "w") as f:
            try: rc = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT, timeout=2400).returncode
            except subprocess.TimeoutExpired: rc = 124
        s = time.time() - t; times.write(f"{i},{kind},{seed},{began},{s:.1f},{rc}\n"); times.flush(); X = open(o + "/screen.txt", errors="replace").read(); say(i, kind, seed, f"exit {rc}, {s:.0f} s"); print(f"(the server was gone; the screen of this check is in {o}/screen.txt)" if kind == "check" and rc == 2 and ("URLError" in X or not alive()) else X[:1500] if kind == "check" else X[-3000:], flush=True); return rc
    codes = []; seeds = (8199,) if MODE == "smoke" else (8101, 8102, 8103)
    for seed in seeds:
        codes.append(run("check", seed)); done += 1; progress(phase="watch", step=done, of=total, unit="checks")
        if not alive() or ask("/v1/models")[0] != 200: total += done - done0; return end(False, f"the server ended during check {seed}")
    if any(c not in (0, 1) for c in codes): say(i, "a check did not judge:", codes)
    if 1 in codes or MODE == "smoke":
        from tokenizers import Tokenizer
        TOK = Tokenizer.from_file(model + "/tokenizer.json"); wrong = accused(d, [x for x, c in zip(seeds, codes) if c == 1]); say(i, "accused by the checks:", sorted(wrong))
        if "thinking_token_budget" in wrong: send("cert/watch/budget.json", d + "/budget.json")
        if i == "Y" and MODE == "full" and wrong & {"temperature", "top_p", "min_p"}: send("cert/watch/dynamo.json", d + "/dynamo.json")
        if wrong != {"thinking_token_budget"}: run("plain", 1)
        else: say(i, "the plain script has no question about this value: not run")
        if not alive(): say(i, "the server ended during the plain requests; the checks stay")
    say("VERDICT", BUILD, i, "piecewise" if i == "D" and again else "", "exits", codes, "ACCUSED" if 1 in codes else "not accused"); return end(True)


threading.Thread(target=Srv(("127.0.0.1", 8100), Relay).serve_forever, daemon=True).start(); bad = []; progress(phase="watch", step=0, of=total, unit="checks")
for i in JOBS:
    if job(i, f"{OUT}/{i}", False) or job(i, f"{OUT}/{i}-start2", True): say("DONE", i)
    else: bad.append(i); done += COUNT
say("not done:", bad or "none"); sys.stdout.flush(); os._exit(2 if bad else 0)
