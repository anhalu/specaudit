"""What do 20 log-probabilities a token cost? The same requests, at once COST_ROWS, with log-probabilities on a share of them: output tokens a second. Two rounds, the second in reverse order."""
import json, os, random, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
U = "http://127.0.0.1:8000"; M = json.load(urllib.request.urlopen(U + "/v1/models"))["data"][0]["id"]; P = [l.rstrip("\n") for l in open("kit/prompts.txt", encoding="utf-8") if l.strip()]
ROWS = int(os.environ.get("COST_ROWS", 128)); N = int(os.environ.get("COST_REQUESTS", 512)); L = 200


def ask(i, with_rows):
    b = dict(model=M, prompt=P[i % len(P)], max_tokens=L, ignore_eos=True, temperature=.7, top_p=.8, top_k=20, **({"logprobs": 20} if with_rows else {}))
    with urllib.request.urlopen(urllib.request.Request(U + "/v1/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600) as r: return len(r.read())      # not parsed, so the client is not the limit


def wave(share):
    pick = set(random.Random(1).sample(range(N), round(share * N))); t = time.time()
    with ThreadPoolExecutor(ROWS) as pool: size = sum(pool.map(lambda i: ask(i, i in pick), range(N)))
    return N * L / (time.time() - t), size


wave(0); S = [0, .01, .03, .1, 1]; out = {s: [] for s in S}
for s in S + S[::-1]: v, size = wave(s); out[s].append(round(v)); print(f"share {s:.0%}: {v:,.0f} tokens/s, {size / 1e6:.1f} MB", flush=True)
base = statistics.mean(out[0]); print("COST " + json.dumps(dict(model=os.path.basename(M), rows=ROWS, requests=N, tokens_per_s=out, relative={s: round(statistics.mean(v) / base, 3) for s, v in out.items()})), flush=True)
