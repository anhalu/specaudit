"""The same conversations through every endpoint of one vLLM server, sampling values left out. OUT/doors-<name>.json: rows for cert/joint.py, answers in the order in which their requests start. Nothing about the values is told to the reader."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ["kit"]; import answercheck as a
s = a.Server("http://127.0.0.1:8000"); prompts = [l.rstrip("\n") for l in open("kit/prompts.txt", encoding="utf-8") if l.strip()][:150]; talk = lambda x: [dict(role="user", content=x)]; ids = {}; N = 200
def number(t): return int(t["token"][9:]) if t["token"].startswith("token_id:") else ids.setdefault((t["token"], tuple(t.get("bytes") or ())), len(ids))      # Responses gives text only: a number for each different text
def chat(c):
    out = []
    for x in c:
        row = {number(t): t["logprob"] for t in x["top_logprobs"]}; tok = number(x)
        if len(row) == len(x["top_logprobs"]): out.append((tok, list({**row, tok: x["logprob"]}.items())))      # two shown tokens with the same text: the row cannot be read (decided by the row alone)
    return out
def completions(i): return [[(t, list(lp.items())) for t, lp in s.ask(prompts[i], a.OFF, length=N)[0]]]
def one(i): r = s.post("/v1/chat/completions", dict(model=s.model, messages=talk(prompts[i]), max_completion_tokens=N, logprobs=True, top_logprobs=20, return_tokens_as_token_ids=True)); return [chat(r["choices"][0]["logprobs"]["content"])]
def batch(i): r = s.post("/v1/chat/completions/batch", dict(model=s.model, messages=[talk(x) for x in prompts[i:i + 10]], max_completion_tokens=N, logprobs=True, top_logprobs=20, return_tokens_as_token_ids=True, return_token_ids=True)); return [chat(c["logprobs"]["content"]) for c in sorted(r["choices"], key=lambda c: c["index"])]
def responses(i): r = s.post("/v1/responses", dict(model=s.model, input=prompts[i], max_output_tokens=N, top_logprobs=20, include=["message.output_text.logprobs"], store=False)); return [chat([x for o in r["output"] for c in o.get("content") or [] for x in c.get("logprobs") or []])]
VALUES = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"); body = s.body; s.body = lambda *x: (lambda q, b: (q, {k: v for k, v in b.items() if k not in VALUES}))(*body(*x))
print("vllm", s.version, s.model, flush=True)
for name, f, step in (("completions", completions, 1), ("chat", one, 1), ("batch-chat", batch, 10), ("responses", responses, 1)):
    t = time.time()
    try:
        with ThreadPoolExecutor(150) as pool: X = [x for y in pool.map(f, range(0, 150, step)) for x in y]
        rows = [r for x in X for r in x]; assert rows, "no log-probabilities returned"
        json.dump({name: rows}, open(f"{os.environ['OUT']}/doors-{name}.json", "w")); print(f"{name}: {len(X)} answers, {len(rows):,} tokens, {time.time() - t:.0f} s; first row {rows[0][0]} {rows[0][1][:3]}", flush=True)
    except Exception as e: print(f"{name}: not read: {type(e).__name__} {str(e)[:300]}", flush=True)
