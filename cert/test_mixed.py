"""cert/mixed.py against a made-up server of 16 processes. Rows are real ones (Qwen3-0.6B, 20 best scores, scaled to a sum of 1); a context always gives the same row. No GPU.
    test_mixed.py FILE.ordinary.gz [case ...]
right: no defect. cold: more than 64 rows, T below 0.5, no top_k: 1 token of 900 is a forbidden one, the rate measured on 0.35.0. skip: the same, but in 1 step of 900 top_p is only off, so that most draws are still allowed (must not be missed or found, only shown). lost: more than 64 rows: min_p + top_p loses the last allowed token whenever top_p drops nothing. late (SGLang): a penalty counts one token late."""
import gzip, http.server, itertools, json, math, multiprocessing, os, random, socket, subprocess, sys, tempfile, time, zlib
SRC = sys.argv[1]; STEP = .006; HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"right": ("vllm", ""), "cold": ("vllm", "cold"), "skip": ("vllm", "skip"), "lost": ("vllm", "lost"), "right-sglang": ("sglang", ""), "late": ("sglang", "late")}


def steps(h, p, engine, D, running, R, r):
    """Without end: (token, row returned)."""
    seen = {}; prev = None; T = p["temperature"]
    while True:
        row = list(R[h % len(R)])
        if prev is not None and all(t != prev for t, _ in row): row[3] = (prev, row[3][1])       # the last token stays in sight, so that a late penalty matters
        count = dict(seen)
        if D == "late" and prev is not None: count[prev] -= 1
        after = [(t, x - ((p["presence_penalty"] + p["frequency_penalty"] * count[t]) if count.get(t) else 0)) for t, x in row]
        if engine == "sglang": z = math.log(sum(math.exp(x / (T or 1)) for _, x in after)); after = sorted(((t, x / (T or 1) - z) for t, x in after), key=lambda y: -y[1]); row = after
        big = running.value > 64
        if T == 0: t = max(after, key=lambda y: y[1])[0]
        else:
            w = [math.exp((x - after[0][1]) / (T if engine == "vllm" else 1)) for _, x in after]; k = p["top_k"] if p["top_k"] > 0 else len(w); m = min(k, sum(y >= p["min_p"] for y in w)); Z = sum(w[:m]) if engine == "vllm" else sum(w); cut = p["top_p"]
            hit = D in ("cold", "skip") and big and T < .5 and k == len(w) and r.random() < 1 / 900
            if hit and D == "skip": cut = 1
            j = 0; acc = 0.
            while j < m and (cut >= 1 or acc < cut * Z): acc += w[j]; j += 1
            if D == "lost" and big and p["min_p"] and cut < 1 and j == m > 1: j -= 1
            if hit and D == "cold" and j < len(w): after, w, j = after[j:], w[j:], len(w) - j      # one of the forbidden tokens
            t = r.choices(after[:j], w[:j])[0][0]
        yield t, row; seen[t] = seen.get(t, 0) + 1; prev = t; h = (h * 1000003 + t) % (2 ** 61 - 1)


def serve(sock, running, state, R):
    r = random.Random(os.getpid())

    class Web(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *x): pass
        def send(self, x): b = x if isinstance(x, bytes) else json.dumps(x).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.send_header("Connection", "close"); self.end_headers(); self.wfile.write(b); self.close_connection = True
        def do_GET(self):
            engine, D = list(CASES.values())[state.value]
            if self.path == "/metrics": return self.send(f'vllm:num_requests_running{{engine="0"}} {running.value}\n'.encode())
            if self.path == "/server_info" and engine == "vllm": return self.send_error(404)
            self.send({"/v1/models": dict(data=[dict(id="made-up", owned_by=engine)])}.get(self.path, dict(version="made-up " + (D or "right"))))
        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); engine, D = list(CASES.values())[state.value]; p = q if engine == "vllm" else q["sampling_params"]; text = q.get("prompt") or q.get("text"); ids = q.get("input_ids") or [zlib.crc32(text.encode())]
            if "logprob_start_len" in q: return self.send(dict(meta_info=dict(input_token_logprobs=[[None, ids[0], None]])))
            h = 0
            for t in ids: h = (h * 1000003 + t) % (2 ** 61 - 1)
            n = p["max_tokens" if engine == "vllm" else "max_new_tokens"]; t0 = time.time()
            with running: running.value += 1
            out = []; more = steps(h, p, engine, D, running, R, r)
            for j in range(0, n, 25): out += itertools.islice(more, min(25, n - j)); time.sleep(max(0, t0 + len(out) * STEP - time.time()))
            with running: running.value -= 1
            if engine == "sglang": return self.send(dict(meta_info=dict(output_token_logprobs=[[dict(row)[t], t, None] for t, row in out], output_top_logprobs=[[[x, t, None] for t, x in row] for _, row in out])))
            self.send(dict(choices=[dict(logprobs=dict(tokens=[f"token_id:{t}" for t, _ in out], token_logprobs=[dict(row)[t] for t, row in out], top_logprobs=[{f"token_id:{t}": x for t, x in row} for _, row in out]))]))

    class Srv(http.server.ThreadingHTTPServer): daemon_threads = True
    s = Srv(sock.getsockname(), Web, bind_and_activate=False); s.socket = sock; s.serve_forever(poll_interval=60)


def main():
    R = []
    for answer in json.load(gzip.open(SRC)):
        for _, row in answer: z = math.log(sum(math.exp(x) for _, x in row)); R.append(sorted(((t, x - z) for t, x in row), key=lambda y: -y[1]))      # vLLM lists the returned token first
    ctx = multiprocessing.get_context("fork"); running, state = ctx.Value("i", 0), ctx.Value("i", 0); sock = socket.socket(); sock.bind(("127.0.0.1", 0)); sock.listen(1024); d = tempfile.mkdtemp(); log = d + "/server.log"; open(log, "w").close(); bad = 0
    for _ in range(16): ctx.Process(target=serve, args=(sock, running, state, R), daemon=True).start()

    def write():                                                            # the log line of SGLang
        while True: time.sleep(.24); print(f"[x] Decode batch, #running-req: {running.value}, #token: 1", file=open(log, "a"))
    ctx.Process(target=write, daemon=True).start()
    for name in sys.argv[2:] or CASES:
        state.value = list(CASES).index(name); out = f"{d}/{name}"; os.mkdir(out)
        c = subprocess.run([sys.executable, HERE + "/mixed.py"], env=dict(os.environ, OUT=out, MX_URL="http://127.0.0.1:%d" % sock.getsockname()[1], MX_LOG=log), capture_output=True, text=True); print(f"\n######## {name}: exit code {c.returncode}\n" + "\n".join(l for l in c.stdout.split("\n") if "::progress::" not in l) + c.stderr[-3000:], flush=True)
        if c.returncode: bad += 1; continue
        x = json.load(open(out + "/mixed.json"))["rates"]; low, high = ({c for c, g in x[k]["groups"].items() if g["accused"]} for k in list(x)[:2])
        want = dict(cold={"T 0.2, top_p 0.8"}, lost={"T 0.7, min_p 0.05, top_p 0.95"}, late={"greedy, penalties"}).get(name, set()); ok = name == "skip" or high == want and low == (want if name == "late" else set()); bad += not ok; print("ok " if ok else "BAD", name, "accused:", low or "none", high or "none", "size of the results:", sum(os.path.getsize(out + "/" + f) for f in os.listdir(out)) >> 20, "MB", flush=True)
    return bad


if __name__ == "__main__": sys.exit(1 if main() else 0)
