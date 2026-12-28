#!/usr/bin/env python3
"""kit/check.py as a command, over HTTP, against the toy server of test_pathself2.py: servers without log-probabilities, without /tokenize, and SGLang, which lacks fields and silently ignores them. Exit codes, and no accusation for a missing field.
usage: test_final.py [name ...]"""
import json, os, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import pathself as S, test_pathself2 as T
DEEP = dict(temperature=0.6, top_p=0.95, top_k=20)
# name: (kind of server, fault, more arguments, exit code expected, words that the page must have)
CASES = {"vLLM without log-probabilities, right": ("vllm", "right", [], 0, ["rows      not judged", "returns no log-probabilities"]), "vLLM, --text-only, right": ("vllm", "right", ["--text-only"], 0, ["not asked (--text-only)", "at most about once in 1,000"]),
    "vLLM, --text-only, top_k keeps one more": ("vllm", "top_k keeps one more", ["--text-only"], 1, ["top_k", "[text]"]), "vLLM, --text-only, another seed, right": ("vllm", "right", ["--text-only", "--seed", "5"], 0, []),
    "vLLM, neutral defaults, right": ("vllm", "right", ["--text-only", "--defaults", "{}"], 0, []), "vLLM without /tokenize, right": ("no tokenizer", "right", ["--text-only"], 0, ["does not give the token numbers"]), "vLLM without /tokenize, top_p lost at chat": ("no tokenizer", "top_p lost at chat", ["--text-only"], 1, ["top_p"]),
    "vLLM without /tokenize and without --tokenizer": ("no tokenizer", "right", [], 0, ["Give --tokenizer", "rows      not judged"]),
    "SGLang, right": ("sglang", "right", [], 0, ["lacks allowed_token_ids", "SGLang returns its log-probabilities after"]), "SGLang, other seed, right": ("sglang", "right", ["--seed", "3"], 0, []), "SGLang without fixed seeds, right": ("sglang, no seeds", "right", [], 0, []), "SGLang, top_k lost at chat": ("sglang", "top_k lost at chat", [], 1, ["top_k"]),
    "Responses gives empty answers, right": ("empty responses", "right", ["--text-only"], 0, ["NOTHING WRONG (not judged: responses)", "responses: not judged at this endpoint: the answers were empty (", "Nothing is known about responses"]),
    "Responses gives empty answers, top_k keeps one more": ("empty responses", "top_k keeps one more", ["--text-only"], 1, ["top_k", "responses: not judged at this endpoint"]),
    "without numpy": ("vllm", "right", ["--text-only"], 2, ["numpy is missing"]), "nobody there": (None, "right", [], 2, [])}


class Toy(T.Toy):
    def __init__(self, kind, fault, seed): super().__init__(DEEP if "neutral" not in kind else {}, fault, seed); self.kind = kind

    def post(self, path, b):
        k = self.kind
        if k == "no tokenizer" and path == "/tokenize": raise S.Refused("404")
        if k.startswith("sglang"):
            if path.endswith("/batch"): raise S.Refused("404")
            b = {x: v for x, v in b.items() if x not in ("allowed_token_ids", "logit_bias", "bad_words")}      # taken without a word, and ignored
            if path == "/v1/completions": b = {**{n: v for n, v in S.API.items()}, **b}                         # its other endpoints do not fill in the model's defaults
            if path == "/v1/responses" or "no seeds" in k: b.pop("seed", None)
        x = super().post(path, b)
        if k == "empty responses" and path == "/v1/responses": x = dict(x, output=[dict(o, content=[dict(c, text="") for c in o.get("content") or []]) for o in x["output"]])      # a model that always thinks: the thinking is not returned
        return x


def serve(kind, fault, neutral):
    toy = Toy(kind + (" neutral" if neutral else ""), fault, 7); toy.kind = kind; lock = threading.Lock()

    class Door(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def reply(self, x, code=200): d = json.dumps(x).encode(); self.send_response(code); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
        def do_GET(self): x = {"/v1/models": dict(data=[dict(id="toy", root="/nowhere", owned_by=kind.split(",")[0])]), **({"/server_info": dict(version="1.0", mem_fraction_static=0.8)} if kind.startswith("sglang") else {"/version": dict(version="0.0")})}.get(self.path); self.reply(x or {}, 200 if x else 404)
        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                with lock: x = toy.post(self.path, b)
                self.reply(x)
            except S.Refused as e: self.reply(dict(error=str(e)), 404 if "404" in str(e) else 400)
            except (KeyError, StopIteration) as e: self.reply(dict(error=repr(e)), 404)
    ThreadingHTTPServer.request_queue_size = 512; web = ThreadingHTTPServer(("127.0.0.1", 0), Door); threading.Thread(target=web.serve_forever, daemon=True).start(); return web.server_port


def one(name):
    kind, fault, more, want, words = CASES[name]; t = time.time()
    with tempfile.TemporaryDirectory() as d:
        port = serve(kind, fault, "{}" in more) if kind else 9; env = dict(os.environ)
        if name == "without numpy": open(d + "/numpy.py", "w").write("raise ModuleNotFoundError(\"No module named 'numpy'\", name='numpy')"); env["PYTHONPATH"] = d
        r = subprocess.run([sys.executable, H + "/../kit/check.py", f"http://127.0.0.1:{port}", "--out", d, *([] if "--defaults" in more else ["--defaults", json.dumps(DEEP)]), *more], capture_output=True, text=True, env=env); page = r.stdout; ok = r.returncode == want and all(w in page for w in words)
    return name, ok, r.returncode, want, [w for w in words if w not in page], time.time() - t, page if not ok or "SGLang, right" in name or "one more" in name else "", r.stderr[-1500:] if not ok else ""


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES); bad = 0
    if len(names) == 1: x = one(names[0]); print(f"{'ok ' if x[1] else 'BAD'} | {x[0]} | exit code {x[2]}, expected {x[3]} | not on the page: {x[4]} | {x[5]:.0f} s\n{x[6]}{x[7]}"); sys.exit(not x[1])
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 4))) as pool:                             # each in its own process: the toy network is slow in one
        for n, r in zip(names, pool.map(lambda n: subprocess.run([sys.executable, __file__, n], capture_output=True, text=True), names)): print(r.stdout.strip() or r.stderr[-800:], flush=True); bad += r.returncode != 0
    print(f"{len(names) - bad} of {len(names)} as expected"); sys.exit(bool(bad))
