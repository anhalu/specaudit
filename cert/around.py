"""Diagnosis: do the judged requests beside greedy fillers really run in a mixed batch of more than 64 rows? Uses the functions of kit/answercheck.py.
Five rounds in changing order. A: beside 96 greedy requests, as the kit does. B: no fillers, each judged request has its own seed. C: as B without seeds.
Each wave: ordinary traffic at temperature 0.2, top_p 0.8 (150 requests of 200 tokens at once), and the 16 settings with min_p + top_p (A: 64 copies, all at once; B, C: one request at a time, n = 128 and n = 56).
Note: own_only (no more running than our own requests) does not show that the fillers were missing, because at most that many running can also be a mix."""
import itertools, json, multiprocessing, os, re, statistics, sys, threading, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../kit"); import answercheck as a

URL = os.environ.get("AR_URL", "http://127.0.0.1:8000"); OUT = os.environ["OUT"]; ROUNDS = ("ABC", "BCA", "CAB", "ACB", "BAC"); MANY = 96
COLD = dict(a.OFF, temperature=0.2, top_p=0.8); N, K = "min_p + top_p", "min_p + top_p + top_k"


class Server(a.Server):
    seeds = None; fillers = []

    def body(self, prompt, p, n, length):
        path, x = super().body(prompt, p, n, length)
        return path, dict(x, seed=1000 * next(self.seeds)) if self.seeds else x      # copy i of a request gets seed + i, so requests stay 1000 apart

    def ask(self, prompt, p, n=1, length=1):
        out = super().ask(prompt, p, n, length)
        if p["temperature"] == 0: self.fillers.append(time.time())
        return out


def bad(answer): return [step for step, (token, lp) in enumerate(answer) if a.judge(a.Row(lp, COLD["temperature"]), token, COLD, "vllm")[0] == "forbidden"]


def metrics():
    """Running and waiting requests; engine steps so far: all, with at most 64 tokens, and the sum of tokens (one per row, plus prompts)."""
    x = {}
    for line in urllib.request.urlopen(URL + "/metrics", timeout=60).read().decode().split("\n"):
        m = re.match(r"vllm:(num_requests_running|num_requests_waiting|iteration_tokens_total_(?:count|sum|bucket))\{(.*)\} (\S+)$", line)
        if m and (m[1][-6:] != "bucket" or 'le="64.0"' in m[2]): x[m[1]] = x.get(m[1], 0) + float(m[3])
    return [x.get(k, 0) for k in ("num_requests_running", "num_requests_waiting", "iteration_tokens_total_count", "iteration_tokens_total_bucket", "iteration_tokens_total_sum")]


def together(ends):
    """How often all fillers ended within the same 100 ms."""
    ends = sorted(ends); i = n = 0
    while i + MANY <= len(ends):
        if ends[i + MANY - 1] - ends[i] <= .1: n += 1; i += MANY
        else: i += 1
    return n


def with_greedy(server, prompts, pool, many, wave, length=100):
    """Run the wave while `many` greedy requests are always in the batch, because engines choose the sampling kernel by the batch. vLLM can use
    a fused kernel if no request is greedy or has a seed; else one kernel for up to 64 rows and another one above. A fast server ends a long request before the wave, so new ones follow until the wave is over."""
    stop = threading.Event(); tokens = []

    def keep_busy(i):
        while not stop.is_set(): tokens.append(len(server.ask(prompts[i], dict(a.OFF, temperature=0.0), length=length)[0])); i = (i + many) % len(prompts)
    t = time.time(); server.ask(prompts[0], a.OFF); t = time.time() - t       # a slow server needs longer until the greedy requests are in the batch
    busy = [pool.submit(keep_busy, i) for i in range(many)]; time.sleep(max(1.5, 5 * t))
    try: out = wave()
    finally: stop.set()
    for b in busy: b.result()
    return sum(tokens), out


def wave(name, work, own=None):
    """Runs the work; with fillers also watches /metrics every 50 ms. Returns the answers and what is known about the batch."""
    seen = []; stop = threading.Event(); fill = own is not None

    def watch():
        while not stop.is_set(): t = time.time(); seen.append((t, *metrics()[:2])); stop.wait(max(0, .05 - time.time() + t))

    def inside():
        before = metrics(); t = threading.Thread(target=watch); fill and t.start(); t0 = time.time()
        try: out = work()
        finally: t1 = time.time(); stop.set(); fill and t.join()
        return out, t0, t1, [y - x for x, y in zip(before, metrics())]
    server.fillers = []; out, t0, t1, d = with_greedy(server, prompts, more, MANY, inside)[1] if fill else inside()
    x = dict(wave=name, seconds=round(t1 - t0, 1), steps=int(d[2]), steps_to_64=int(d[3]), tokens_per_step=round(d[4] / max(d[2], 1)))
    if fill:
        run = [r for _, r, _ in seen]; ends = [t for t in server.fillers if t0 <= t <= t1]; share = lambda n: round(sum(r <= n for r in run) / len(run), 2)
        x.update(running=[min(run), statistics.median(run), max(run)], to_64=share(64), own_only=share(own) if own else None, waiting_max=max(w for _, _, w in seen), samples=len(run), longest_gap=round(max([q[0] - p[0] for p, q in zip(seen, seen[1:])] or [0]), 2), fillers=len(ends), together=together(ends))
    return out, x


def main():
    global server, prompts, more
    prompts = [l.rstrip("\n") for l in open(os.path.dirname(a.__file__) + "/prompts.txt", encoding="utf-8") if l.strip()]; server = Server(URL); log = []; t = time.time()
    pool = ThreadPoolExecutor(256); more = ThreadPoolExecutor(MANY); judges = ProcessPoolExecutor(min(16, os.cpu_count()), mp_context=multiprocessing.get_context("spawn"))
    S = [s for s in a.beside_cuts(server, prompts, [x[0][0][1] for x in pool.map(lambda x: server.ask(x, a.OFF), prompts)]) if s["name"] in (N, K)]; which = range(0, len(prompts), 3); print(f"vllm {server.version}, {len(S)} settings, {len(which)} requests of traffic, prepared in {time.time() - t:.0f} s", flush=True)

    def say(r, x):
        x["round"] = r; log.append(x); json.dump(log, open(OUT + "/around.json", "w"))
        what = f"{x['forbidden']} forbidden tokens" if "forbidden" in x else f"lost {x['lost'][0]} + {x['lost'][1]} of 8 + 8, came {x['came'][0]} of {x['due'][0]} and {x['came'][1]} of {x['due'][1]}"
        print(f"round {r} {x['wave']}: {what}, {x['seconds']} s | {x['steps']} steps, {x['steps_to_64']} with up to 64 tokens, mean {x['tokens_per_step']}" + (f" | running min {x['running'][0]:.0f} median {x['running'][1]:.0f} max {x['running'][2]:.0f}, share up to 64: {x['to_64']}, only our own: {x['own_only']}, waiting up to {x['waiting_max']:.0f} ({x['samples']} samples, longest gap {x['longest_gap']} s) | {x['fillers']} fillers ended, all {MANY} together {x['together']} times" if "running" in x else ""), flush=True)

    def traffic(name, own=None):
        out, x = wave(name, lambda: list(pool.map(lambda i: server.ask(prompts[i], COLD, length=200)[0], which)), own); steps = list(judges.map(bad, out, chunksize=4)); return dict(x, forbidden=sum(map(len, steps)), forbidden_steps=sorted(s for y in steps for s in y))

    def cuts(name, n, own=None):
        ask = lambda s: server.ask(prompts[s["prompt"]], s["p"], n=n); out, x = wave(name, lambda: list((pool.map if own is not None else map)(ask, S)), own); c, found, _ = a.judge_beside(server, S, out)
        return dict(x, lost=[sum(f["name"] == k and "lost" in f for f in found) for k in (N, K)], came=[c["placed"][k]["came"] for k in (N, K)], due=[round(c["placed"][k]["due"]) for k in (N, K)])
    for r, order in enumerate(ROUNDS, 1):
        print(f'::progress:: {{"phase":"rounds","step":{r - 1},"of":{len(ROUNDS)},"unit":"rounds"}}', flush=True)
        for kind in order:
            if kind == "A": say(r, traffic("A traffic", len(which))); say(r, cuts("A settings, n 64", 64, 0)); continue
            server.seeds = itertools.count(1 + 10 ** 6 * r) if kind == "B" else None
            say(r, traffic(kind + " traffic")); say(r, cuts(kind + " settings, n 128", 128)); say(r, cuts(kind + " settings, n 56", 56)); server.seeds = None
    print("\nALL ROUNDS")
    for w in dict.fromkeys(x["wave"] for x in log): print(f"{w}: " + ", ".join(str(x["forbidden"]) if "forbidden" in x else "+".join(map(str, x["lost"])) for x in log if x["wave"] == w))
    print(f"{time.time() - t:.0f} s without the start of the server")


if __name__ == "__main__": main()
