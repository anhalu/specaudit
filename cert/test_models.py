#!/usr/bin/env python3
"""A stand-in for `vllm serve`, to rehearse cert/models.sh without a GPU: MODELS_SERVE="python3 cert/test_models.py". Real: vLLM's request class of /v1/completions and the defaults of the real model folder, for whichever vLLM is on the path.
Made up: a network over 900 tokens that ends its answers by itself, one request at a time in several processes. Release 0.35.0 loses the last token that min_p and top_p allow, beside any other request (the real one only beside greedy or seeded ones)."""
import json, os, random, sys, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, vllm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../kit"); import test_pathcheck as T, pathcheck as pc
from vllm.config.model import ModelConfig
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
a = sys.argv; config = ModelConfig(model=a[1], max_model_len=4096); OLD = vllm.__version__.startswith("0.35.0")


class Net(T.Fake):
    def values(self, e, b, j=0):
        s = CompletionRequest(**b).to_sampling_params(b["max_tokens"], config.get_diff_sampling_param()); p = {k: getattr(s, k) for k in pc.API}; p.update(top_k=max(p["top_k"], 0), allowed=None, bias={}, min_tokens=0, budget=None, bad=[])
        self.fault = "the last allowed token is lost" if OLD and p["min_p"] else ""; self.r = np.random.default_rng(s.seed) if s.seed is not None else self.r; return p

    def scores(self, q): x = super().scores(q); x[T.EOS] = x.max() - 8 + len(q.out) / 30; return x


class Door(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def reply(self, x, code=200): d = x if isinstance(x, bytes) else json.dumps(x).encode(); self.send_response(code); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self): self.reply({"/health": {}, "/v1/models": dict(data=[dict(id="fake")]), "/version": dict(version=vllm.__version__), "/metrics": b'vllm:num_requests_running{engine="0"} 1.0\n'}.get(self.path, {}))
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            if self.path == "/tokenize": return self.reply(dict(tokens=T.tokens(b["messages"][0]["content"])[:300]))
            r = Net(zlib.crc32(os.urandom(8)), defaults={}).post(self.path, b); r["choices"][0].update(text=""); self.reply(r if b.get("logprobs") else dict(choices=[dict(text="")]))
        except (ValueError, T.Refused) as x: self.reply(dict(error=str(x)[:200]), 400)


if __name__ == "__main__":
    ThreadingHTTPServer.request_queue_size = 512; web = ThreadingHTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), Door)
    for _ in range(int(os.environ.get("REHEARSAL", 12)) - 1):
        if os.fork() == 0: break
    web.serve_forever()
