#!/usr/bin/env python3
"""A stand-in for `vllm serve`, to rehearse cert/halves.sh without a GPU: HALVES_SERVE="python3 cert/test_halves.py". Real: vLLM's request classes, server defaults, the label patches, and the draw of the sealed samplers (alt_draw.draw of the patched package).
Made up: the network (kit/test_pathcheck.py), rounding noise, one request at a time in several processes. So faults that need a batch (1E, X) cannot show here. Release 0.35.0 loses the last token that min_p and top_p allow."""
import json, os, random, socket, sys, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import Value
import numpy as np, torch, vllm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../kit"); import test_pathcheck as T, pathcheck as pc
from vllm.config.model import ModelConfig
from vllm.entrypoints.openai.chat_completion.protocol import BatchChatCompletionRequest, ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
try: import vllm.path_state as state
except ImportError: state = None
try: from vllm.v1.worker.gpu.sample import alt_draw
except ImportError: alt_draw = None
a = sys.argv; after = lambda f: a[a.index(f) + 1] if f in a else None; torch.set_num_threads(1); RUST = os.environ.get("VLLM_USE_RUST_FRONTEND") == "1"; OLD = vllm.__version__.startswith("0.35.0"); PARSER = after("--reasoning-parser")
new = json.loads(after("--override-generation-config") or "{}"); new = state.arguments({"override_generation_config": new})["override_generation_config"] if RUST and state else new
config = ModelConfig(model=a[1], override_generation_config=new); CLASS = dict(completions=CompletionRequest, chat=ChatCompletionRequest, batch=BatchChatCompletionRequest, responses=ResponsesRequest); made = Value("q", 0); MOVES = "MOVES" in os.environ


class Net(T.Fake):
    def values(self, e, b, j=0):
        D = config.get_diff_sampling_param(); r = CLASS[e](**b); r = r.to_chat_completion_request(b["messages"][j]) if e == "batch" else r; p = super().values(e, b, j); room = b.get("max_tokens") or b.get("max_completion_tokens") or b.get("max_output_tokens") or 16
        if b.get("use_beam_search"): p["allowed"] = b["allowed_token_ids"] = r.to_beam_search_params(room, D).allowed_token_ids; return p
        s = r.to_sampling_params(room, D); p.update({k: getattr(s, k) for k in pc.API}, allowed=s.allowed_token_ids, min_tokens=s.min_tokens, bias={int(t): x for t, x in (s.logit_bias or {}).items()}, seed=s.seed); p["top_k"] = max(p["top_k"], 0)
        if not PARSER: p["budget"] = None                                       # the Rust frontend takes a thinking budget without a parser and ignores it (#70098)
        return p

    moved = property(lambda self: self.__dict__.setdefault("_moved", int(self.r.integers(3)) if hasattr(self.r, "integers") else 0))      # MOVES: which of three versions of the network this request meets

    def scores(self, q):
        t = (q.prompt + q.out)[-2:]; k = t[1] * 31 + t[0] * 17; x = super().scores(q) + T.NOISE[k % 4096] - T.NOISE[(k + len(q.out)) % 4096]; x = np.round(x * 8) / 8      # a network knows the text, not which part of it was the prompt
        if MOVES: x = x + 2.5 * (np.random.default_rng([k, self.moved]).random(T.V) < 0.03)      # the same prompt, other scores in other requests
        return np.round((x + self.r.normal(0, 0.03, T.V)) * 8) / 8 if self.r.random() < 0.05 else x      # another batch

    def token(self, q, x, p, beside):
        kind = alt_draw._KIND.get(alt_draw.label()) if alt_draw else None; t = p["temperature"]; seed = p.get("seed"); i = len(q.out)
        if t == 0 or p["budget"] is not None and T.THINK in q.out and T.UNTHINK not in q.out: return super().token(q, x, p, beside)
        self.fault = "the last allowed token is lost" if OLD and p["min_p"] else ""
        if kind is None: old, self.r = self.r, random.Random(f"{seed} {i}") if seed is not None else self.r; y = super().token(q, x, p, beside); self.r = old; return y
        x = x.copy(); on = q.count > 0; r = p["repetition_penalty"]                # as the made-up server does, up to the draw
        if p["allowed"]: y = np.full(T.V, -np.inf, np.float32); y[p["allowed"]] = x[p["allowed"]]; x = y
        for k, v in p["bias"].items(): x[k] += v
        if i < p["min_tokens"]: x[[T.EOS, T.EOS2]] = -np.inf
        x = np.where(on | q.inp, np.where(x > 0, x / r, x * r), x) - p["frequency_penalty"] * q.count - p["presence_penalty"] * on
        for w in p["bad"]:
            if len(w) == 1 or q.out[-(len(w) - 1):] == w[:-1]: x[w[-1]] = -np.inf
        f = lambda v, d=torch.float32: torch.tensor([v], dtype=d); own = (f(seed or 0, torch.int64), f(i, torch.int64), f(seed is not None, torch.bool))
        return int(alt_draw.draw(kind, torch.tensor(x, dtype=torch.float32)[None], f(t), f(p["top_k"] or T.V, torch.int64), f(p["top_p"]), f(p["min_p"]), *own)[0])

    def play(self, jobs):                                                       # n answers of one request: n requests with seeds one apart, as vLLM's parallel sampling
        (at, path, b), = jobs; n = b.get("n") or 1
        if n == 1 or b.get("use_beam_search"): return super().play(jobs)
        A = [super(Net, self).play([(at, path, dict(b, n=1, **({} if b.get("seed") is None else dict(seed=b["seed"] + i))))])[0] for i in range(n)]; bad = [a for a in A if isinstance(a, Exception)]
        return bad[:1] or [dict(choices=[dict(a["choices"][0], index=i) for i, a in enumerate(A)], usage=dict(completion_tokens=sum(a["usage"]["completion_tokens"] for a in A)))]

    def answer(self, e, A):
        r = super().answer(e, A); text = lambda s: "".join(T.TEXT[t] for t, *_ in s)
        with made.get_lock(): made.value += sum(len(s) for s, _ in A)
        if e == "responses": r["output"][0]["content"][0]["text"] = text(A[0][0])
        else:
            for c, (s, _) in zip(r["choices"], A): c.update(token_ids=[t for t, *_ in s], text=text(s), message=dict(content=text(s)))
        return r


class Door(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def reply(self, x, code=200): d = x if isinstance(x, bytes) else json.dumps(x).encode(); self.send_response(code); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self): x = {"/health": {}, "/v1/models": dict(data=[dict(id="fake", root="/nowhere", owned_by="vllm")]), "/version": dict(version=vllm.__version__), "/metrics": f'vllm:generation_tokens_total{{engine="0"}} {made.value}.0\n'.encode()}.get(self.path); self.reply(x if x is not None else {}, 200 if x is not None else 404)
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); no = lambda c, x: self.reply(dict(error=x), c)
        if RUST and self.path.endswith("/batch"): return no(501, "not supported by the Rust frontend yet")
        if RUST and OLD and b.get("include"): return no(400, "only reasoning.encrypted_content is accepted")
        if RUST and b.get("use_beam_search") and (OLD or b.get("allowed_token_ids")): return no(400, "not supported with beam search")
        if not RUST and not PARSER and b.get("thinking_token_budget") is not None: return no(400, "no reasoning parser")
        if isinstance(b.get("prompt"), str) and self.path == "/v1/completions": b["prompt"] = T.tokens(b["prompt"])
        try: self.reply(Net(zlib.crc32(os.urandom(8)), defaults={}).post(self.path, b))
        except (ValueError, T.Refused) as x: no(400, str(x)[:200])


if __name__ == "__main__":
    ThreadingHTTPServer.request_queue_size = 512; web = ThreadingHTTPServer(("127.0.0.1", int(after("--port"))), Door)
    for _ in range(int(os.environ.get("REHEARSAL", 12)) - 1):
        if os.fork() == 0: break
    web.serve_forever()
