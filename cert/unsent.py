"""Clients that leave out the sampling values. vLLM then takes them from the model's generation_config.json, unless it was started with --generation-config vllm. OUT/<arm>.json: rows for cert/joint.py."""
import json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ["kit", "cert"]; import answercheck as a
s = a.Server("http://127.0.0.1:8000"); prompts = [l.rstrip("\n") for l in open("kit/prompts.txt", encoding="utf-8") if l.strip()]; VALUES = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")
PLAIN = dict(a.OFF); MODEL = dict(a.OFF, temperature=.6, top_p=.95, top_k=20)
def hidden():
    """12 settings nobody has seen: 8 points of the grid of cert/joint.py, 4 between its points. They are saved next to the rows and shown only after the reading."""
    import joint as J; r = random.Random(os.environ["HIDE_SEED"]); S = []
    while len(S) < 8:
        t, p, k, m = r.choice(J.T), r.choice(J.P), r.choice(J.K), r.choice(J.M)
        if k != 1: S.append((t, p, k, m))                                     # top_k 1 is greedy: every other value fits, too
    for _ in range(4): S.append((round(r.uniform(.3, 1.3), 3), round(r.uniform(.6, .99), 3), r.choice([0, 4, 7, 12, 17]), r.choice([0., round(r.uniform(.01, .15), 3)])))
    json.dump(S, open(os.environ["OUT"] + "/hidden.json", "w")); return {f"setting {i + 1}": dict(a.OFF, temperature=t, top_p=p, top_k=k, min_p=m) for i, (t, p, k, m) in enumerate(S)}
ARMS = {"default server, values left out": None, "default server, sent T 1 and no filter": PLAIN, "default server, sent the model's values": MODEL} if sys.argv[1] == "default" else hidden() if sys.argv[1] == "hidden" else {"--generation-config vllm, values left out": None}
body = s.body
for name, p in ARMS.items():
    s.body = body if p else lambda *x: (lambda q, b: (q, {k: v for k, v in b.items() if k not in VALUES}))(*body(*x))
    if not p: print("request without values:", s.body("...", a.OFF, 1, 200)[1])
    t = time.time()
    with ThreadPoolExecutor(150) as pool: X = list(pool.map(lambda i: s.ask(prompts[i], p or a.OFF, length=200)[0], range(150)))
    print(f"{name}: {sum(map(len, X)):,} tokens, {time.time() - t:.0f} s", flush=True)
    json.dump({name: [(tok, list(lp.items())) for x in X for tok, lp in x]}, open(f"{os.environ['OUT']}/{list(ARMS).index(name):02d}-{sys.argv[1]}.json", "w"))
    if sys.argv[1] == "hidden": continue
    q = p or PLAIN; T = a.tries(q, "vllm"); parts = [a.examine(x, q, "vllm", T)[2] for x in X]     # the program as it is: told that nothing was switched on
    E = a.rule_out(parts, T); print("   the frozen program says:", a.in_words(a.measure([None] * len(parts), q, "vllm", None, parts), q, "vllm")[0] if any(n == 0 and e < 3 for n, e in E) else "ruled out, no tried value fits")
