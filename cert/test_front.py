#!/usr/bin/env python3
"""kit/check.py on another front end than vLLM's own, without a GPU. A door stands in front of a stand-in server (cert/test_halves.py: vLLM's real request classes, a made-up network) and behaves like NVIDIA Dynamo 1.4 or 1.8, as seen
in its source : no /tokenize, /detokenize, batch chat or /version; 400 for fields it does not know; at 1.4 at most 5 log-probabilities at /v1/completions, as a list, and /v1/responses gets another prompt.
    test_front.py door BACKEND PORT KIND [FAULT]      KIND: 1.4, 1.8, or plain (passes everything on). FAULT: "responses drop top_k", "chat drops penalties",
                                                      "completions drop top_p", "wrong count" (another chat template). RECORD=FILE keeps every request with its answer
    test_front.py replay FILE PORT                    a server that gives the recorded answers again, each once (/tokenize and /detokenize, which always answer the same, as often as asked). A request that was not recorded gets a 500 and is printed. So a program that asks anything else is found out
    test_front.py run BACKEND [arguments of check.py]     check.py, whose --tokenizer folder answers as the stand-in's own tokenizer, because the made-up vocabulary has no files; the rest of the way is real
    test_front.py tokenizer FOLDER...                 are the answers of --tokenizer those of vLLM's own /tokenize and /detokenize? Calls the handlers of the installed vLLM
    test_front.py encoding FOLDER FILE                --chat-encoding FILE against vLLM's own tokenizer mode for DeepSeek-V4
    test_front.py pages A B                           two folders of check.py: the same verdicts, evidence, groups, tests and page, apart from times?"""
import json, os, random, re, sys, threading, urllib.error, urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
H = os.path.dirname(os.path.abspath(__file__)); KIT = os.environ.get("KIT", H + "/../kit"); sys.path.insert(0, KIT)
UNKNOWN = "request_id return_token_ids bad_words use_beam_search thinking_token_budget".split(); CHAT = "/v1/chat/completions"


def send(url, body=None): return json.loads(urllib.request.urlopen(urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600).read())


def door(back, port, kind, fault=""):
    record = open(os.environ["RECORD"], "a") if "RECORD" in os.environ else None; lock = threading.Lock(); other = kind != "plain"; size = {}

    def count(words, think=False):
        key = words, think
        if key not in size: size[key] = len(send(back + "/tokenize", dict(messages=[dict(role="user", content=words)], chat_template_kwargs=dict(enable_thinking=think)))["tokens"])
        return size[key]

    class Door(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def reply(self, x, code=200): d = x if isinstance(x, bytes) else json.dumps(x).encode(); self.send_response(code); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
        def no(self, code, text): self.reply(dict(message=text, type="Bad Request" if code == 400 else "Not Found", code=code), code)

        def do_GET(self):
            if other and self.path != "/v1/models": return self.no(404, f"Route not found: GET {self.path}")
            if other: return self.reply(dict(object="list", data=[dict(id="fake", object="model", owned_by="nvidia")]))
            try: self.reply(urllib.request.urlopen(back + self.path, timeout=60).read())
            except urllib.error.HTTPError as e: self.reply(e.read(), e.code)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"])); b = json.loads(raw); p = self.path; responses = p == "/v1/responses"
            if other:
                if p not in ("/v1/completions", CHAT, "/v1/responses"): return self.no(404, f"Route not found: POST {p}")
                bad = [k for k in UNKNOWN if k in b]; most = 5 if kind == "1.4" else 20
                if bad: return self.no(400, "Validation: Unsupported parameter(s): " + ", ".join(f"`{k}`" for k in bad))
                if p == "/v1/completions" and (b.get("logprobs") or 0) > most: return self.no(400, f"Validation: Logprobs must be between 0 and {most}, got {b['logprobs']}")
                if responses: b.pop("allowed_token_ids", None); b.pop("min_tokens", None)
            prompt = b.get("prompt"); words = b["messages"][0]["content"] if p == CHAT else b.get("input")
            if fault == "responses drop top_k" and responses or fault == "completions drop top_p" and p == "/v1/completions": b.pop("top_k" if responses else "top_p", None)
            if fault == "chat drops penalties" and p == CHAT: [b.pop(k, None) for k in ("presence_penalty", "frequency_penalty", "repetition_penalty")]
            if kind == "1.4" and responses: b["chat_template_kwargs"] = dict(enable_thinking=True); b["input"] = "Think first. " + b["input"]
            try: r = send(back + p, b)
            except urllib.error.HTTPError as e:
                x = e.read()
                if record:
                    with lock: record.write(json.dumps([p, raw.decode(), e.code, json.loads(x)]) + "\n"); record.flush()
                return self.reply(x, e.code)
            if record:
                with lock: record.write(json.dumps([p, raw.decode(), 200, r]) + "\n"); record.flush()
            if not other or p not in ("/v1/completions", CHAT, "/v1/responses"): return self.reply(r)
            u = r.setdefault("usage", {})
            if responses: u["input_tokens"] = count(words) + (40 if kind == "1.4" else 0)
            else: u["prompt_tokens"] = (len(prompt) if isinstance(prompt, list) else len(send(back + "/tokenize", dict(prompt=prompt))["tokens"])) if words is None else count(words) + (fault == "wrong count")
            for c in r.get("choices", []):
                c.pop("token_ids", None); L = c.get("logprobs")
                if L and p == "/v1/completions" and not b.get("logprobs"): c["logprobs"] = None
                elif L and p == "/v1/completions":
                    rows = [sorted(x.items(), key=lambda z: -z[1])[:b["logprobs"]] for x in L["top_logprobs"]]; rows = [x + [(t, y)] * (t not in dict(x)) for x, t, y in zip(rows, L["tokens"], L["token_logprobs"])]
                    L["top_logprobs"] = [[dict(token=t, logprob=x, bytes=[]) for t, x in row] for row in rows] if kind == "1.4" else [dict(x) for x in rows]
                elif L and not b.get("logprobs"): c["logprobs"] = None
                elif L: [x.update(top_logprobs=x["top_logprobs"][:max(b.get("top_logprobs", 0), 1)]) for x in L["content"]]
            self.reply(r)
    ThreadingHTTPServer.request_queue_size = 512; ThreadingHTTPServer(("127.0.0.1", int(port)), Door).serve_forever()


def run(back, *args):
    import check
    def local(self, path, body): return send(back + path, body)
    check.Front.local = local; sys.argv = ["check.py", *args]; sys.exit(check.main())


def tokenizer(folders):
    """The answers of the folder against those of vLLM's own code for these routes."""
    import check, asyncio
    from vllm.tokenizers import get_tokenizer
    from vllm.renderers.hf import safe_apply_chat_template
    from vllm.config import ModelConfig
    prompts = [l.strip() for l in open(KIT + "/prompts.txt", encoding="utf-8") if l.strip()]; bad = 0
    for f in folders:
        front = check.Front(f); tok = get_tokenizer(f); config = ModelConfig(model=f); n = wrong = 0
        for q in prompts + [check.__doc__, "Tiếng Việt có dấu; 日本語; 🙂 \u2042"]:
            for s in (True, False): n += 1; wrong += front.local("/tokenize", dict(prompt=q, add_special_tokens=s))["tokens"] != list(tok.encode(q, add_special_tokens=s))
            for think in (True, False):
                M = [dict(role="user", content=q)]; mine = front.local("/tokenize", dict(messages=M, chat_template_kwargs=dict(enable_thinking=think)))["tokens"]; own = safe_apply_chat_template(config, tok, M, tools=None, chat_template=None, tokenize=True, add_generation_prompt=True, enable_thinking=think)
                n += 1; wrong += mine != list(own)
        r = random.Random(1)
        for _ in range(3000): x = [r.randrange(len(tok)) for _ in range(r.choice((1, 1, 1, 5)))]; n += 1; wrong += front.local("/detokenize", dict(tokens=x))["prompt"] != tok.decode(x)
        print(f"{f}: {n:,} answers, {wrong} differ"); bad += wrong
    sys.exit(bool(bad))


def encoding(folder, file):
    """--chat-encoding against vLLM's own tokenizer mode for DeepSeek-V4."""
    import check
    from vllm.tokenizers import get_tokenizer
    tok = get_tokenizer(folder, tokenizer_mode="deepseek_v4"); front = check.Front(folder, file); n = bad = 0; ids = lambda x: list(x["input_ids"] if hasattr(x, "keys") else x)
    def once(more): return lambda path, b: dict(usage=dict(prompt_tokens=more * b.get("chat_template_kwargs", {}).get("enable_thinking", False) + len(tok.encode(b["prompt"]) if "prompt" in b else ids(tok.apply_chat_template(b["messages"], tokenize=True, add_generation_prompt=True, **b["chat_template_kwargs"])))))
    front.wiring(once(0), "m"); print("reasoning effort found:", front.effort)
    try: check.Front(folder, file).wiring(once(3), "m"); stops = False
    except RuntimeError as e: stops = "does not fit" in str(e)
    for q in [l.strip() for l in open(KIT + "/prompts.txt", encoding="utf-8") if l.strip()] + [check.__doc__, "Tiếng Việt có dấu; 日本語; 🙂 \u2042"]:
        for think in (True, False):
            M = [dict(role="user", content=q)]; mine = front.local("/tokenize", dict(messages=M, chat_template_kwargs=dict(enable_thinking=think)))["tokens"]; own = tok.apply_chat_template(M, tokenize=True, add_generation_prompt=True, enable_thinking=think); n += 1; bad += mine != ids(own)
    try: check.Front(folder).local("/tokenize", dict(messages=M)); said = False
    except RuntimeError as e: said = "--chat-encoding" in str(e)
    print(f"{folder}: {n} conversations, {bad} differ; without the option the error names it: {said}; a server with 3 more tokens under thinking stops the check: {stops}"); sys.exit(bool(bad or not said or not stops))


def replay(file, port):
    X = {}; lock = threading.Lock(); new = [0]
    for l in open(file): p, raw, code, r = json.loads(l); X.setdefault((p, raw), deque()).append((code, r))
    whole = sum(map(len, X.values()))

    class Door(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def reply(self, x, code=200): d = json.dumps(x).encode(); self.send_response(code); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
        def do_GET(self): x = {"/v1/models": dict(data=[dict(id="fake", root="/nowhere", owned_by="vllm")]), "/version": dict(version="replay"), "/left": dict(recorded=whole, not_asked=sum(len(q) for (p, _), q in X.items() if "tokenize" not in p), new=new[0])}.get(self.path); self.reply(x or {}, 200 if x else 404)
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"])).decode()
            with lock:
                q = X.get((self.path, raw)); code, r = (q[0] if "tokenize" in self.path else q.popleft()) if q else (500, "not recorded"); new[0] += not isinstance(r, dict)
                if r == "not recorded": print("NEW", self.path, raw[:300], flush=True)
            self.reply(r, code)
    ThreadingHTTPServer.request_queue_size = 512; ThreadingHTTPServer(("127.0.0.1", int(port)), Door).serve_forever()


def pages(a, b):
    X = [json.load(open(d + "/check.json")) for d in (a, b)]; drop = lambda x: {k: v for k, v in x.items() if k not in ("first", "asked", "seconds", "silent", "version", "table")} | dict(text=x["text"] and {k: v for k, v in x["text"].items() if k != "seconds"}, table=[l for l in x["table"] if "seconds" not in l[0]])
    x, y = map(drop, X); far = [k for k in {**x, **y} if x.get(k) != y.get(k)]; P = [[l for l in open(d + "/report.md").read().split("\n")[2:] if not re.match(r"text |rows |draws |evidence |value |seconds|For \\d", l)] for d in (a, b)]
    print(f"{a} and {b}: {X[0]['evidence']} and {X[1]['evidence']}, {len(x['groups'])} groups, {len(x['text']['tests'])} comparisons; fields of check.json that differ: {far or 'none'}; lines of the page that differ: {sum(u != v for u, v in zip(*P)) + abs(len(P[0]) - len(P[1]))}")
    for k in far: print("  ", k, str([z for z in (zip(x[k], y[k]) if isinstance(x[k], list) else [(x[k], y[k])]) if z[0] != z[1]][:2])[:700])
    sys.exit(bool(far))


if __name__ == "__main__": what, *rest = sys.argv[1:]; {"door": lambda: door(*rest), "run": lambda: run(*rest), "tokenizer": lambda: tokenizer(rest), "encoding": lambda: encoding(*rest), "replay": lambda: replay(*rest), "pages": lambda: pages(*rest)}[what]()
