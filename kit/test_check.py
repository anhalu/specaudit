#!/usr/bin/env python3
"""check.py against made-up answers; needs numpy, no GPU.
    test_check.py path [right runs] [runs of each broken variant]     test_pathcheck.py with check.py in the place of pathcheck.py     test_check.py path --http: over real HTTP
    test_check.py log [right logs, default 100]                       logs of real traffic: endpoints, text tokens, answers that end by themselves; right ones, ones with a fault, ones that cannot be judged
    test_check.py draws                                               every ratio of the third reading has the mean 1 for an independent draw, computed exactly over all tokens of 150 rows; needs only the standard library
    test_check.py seeds [logs of each kind, default 3]                logs of a right server whose clients use one seed again and again: not accused; the same with a fault: accused
    test_check.py fit [clean streams, default 100000]                 the goodness of fit of saved answers: silent below FLOOR, heard above it, and how often it accuses clean streams in which one token nearly always wins
    test_check.py workers                                             a process that ends early or cannot be started: the same result, no crash
    test_check.py shim FOLDER                                         only writes the folder in which check.py stands for pathcheck.py and answercheck.py (for cert/path_again.py --kit)"""
import gzip, json, os, shutil, subprocess, sys, tempfile
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
SHIM = """import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import check
if __name__ == "__main__": x = sys.argv[1:]; x.remove("--url"); sys.argv[1:] = x; sys.exit(check.main())
sys.modules[__name__] = check
"""


def shim(d):
    os.makedirs(d, exist_ok=True); [shutil.copy(os.path.join(H, f), d) for f in ("check.py", "pathself.py", "pathself2.py", "more.py", "prompts.txt", "test_pathcheck.py")]
    for f in ("pathcheck.py", "answercheck.py"): open(os.path.join(d, f), "w").write(SHIM)


def draws():
    import math, random, time, check as c
    r = random.Random(1); worst = spent = n = 0
    def row():
        k = r.randint(2, 20); ids = r.sample(range(151936), k)
        if r.random() < 0.5: ids[-1] = (ids[0] + 1024 * r.randint(1, 100)) % 151936      # two tokens with the same last bits
        w = sorted((math.exp(r.gauss(0, 1.5)) for _ in ids), reverse=True); return ids, [x / sum(w) for x in w]
    for _ in range(150):
        ids, q = row(); was = c.dependent(ids, q, r.choices(range(len(q)), q)[0], 1.0, 151936, None)[1]; ids, q = row(); f = r.random(); t = time.time(); L = [c.dependent(ids, q, j, f, 151936, was)[0] for j in range(len(q))]; spent += time.time() - t; n += len(q)
        worst = max(worst, max(abs(sum(p * math.exp(x[k]) for p, x in zip(q, L)) - 1) for k in range(len(L[0]))))
    print(f"{len(L[0])} ratios ({sum(k for _, k in c.DRAWS)} planned); largest distance of a mean from 1: {worst:.1g}; {spent / n * 1000:.2f} ms a token"); return worst > 1e-6 or len(L[0]) != sum(k for _, k in c.DRAWS)


def log(a):
    """One made-up log and what check.py says: (seed, name, exit code, first lines)."""
    seed, name, fault, text, engine = a; import numpy as np, check as c
    r = np.random.default_rng(seed); V = 900; W = (20, 10, 5)[seed // 2 % 3]; noise = np.random.default_rng(5).normal(0, 2.0, (512, V)); pop = -1.1 * np.log(1 + np.random.default_rng(6).permutation(V)); word = [f"w{i % 880}" for i in range(V)]; L = []       # 20 texts belong to two tokens each
    kinds = [("completions", dict(temperature=0)), ("completions", dict(temperature=0, presence_penalty=0.9, frequency_penalty=0.3)), ("completions", dict(temperature=0.7, top_p=0.8, top_k=20)), ("chat", dict(temperature=0.7, top_p=0.8, top_k=20)), ("chat", dict(temperature=1.0, top_p=0.95)), ("chat", dict(temperature=0.6, min_p=0.08)), ("batch", dict(temperature=0.3, top_p=0.9)), ("responses", dict(temperature=0.7, top_p=0.9)),
             ("completions", dict(temperature=0.8, top_p=0.9, presence_penalty=0.9, frequency_penalty=0.3)), ("chat", dict(temperature=0.7, top_k=15, frequency_penalty=0.5))]
    if engine == "sglang": kinds = [("generate", p) for _, p in kinds]
    for i in range(300):
        e, p = kinds[i % len(kinds)]; full = {**c.OFF, **p}; q = dict(full)
        if fault == "chat ignores top_p" and e == "chat": q["top_p"] = 1.0
        if fault == "temperature 10% higher": q["temperature"] *= 1.1
        if fault == "penalties ignored" or fault == "penalties ignored in sampled answers" and q["temperature"]: q.update(presence_penalty=0, frequency_penalty=0)
        def answer():
            s = int(r.integers(V)); n = np.zeros(V); out = []
            for k in range(int(r.integers(30, 90))):
                x = np.round((noise[(s * 31 + k) % 512] + pop) * 8) / 8; y = x - q["presence_penalty"] * (n > 0) - q["frequency_penalty"] * n; T = q["temperature"]
                if engine == "sglang": x = y = y / (T or 1); T = T and 1.0
                lp = x - np.log(np.exp(x).sum()); o = np.argsort(-y, kind="stable")
                if T:
                    w = np.exp((y[o] - y[o[0]]) / T); full_ = w.sum(); w[q["top_k"] or V:] = 0; w[w < q["min_p"]] = 0; S = full_ if engine == "sglang" else w.sum(); C = np.cumsum(w); w[1:][C[:-1] > q["top_p"] * S] = 0; t = int(o[min(np.searchsorted(np.cumsum(w), r.random() * w.sum(), side="right"), V - 1)])
                else: t = int(o[0])
                top = np.argsort(-lp, kind="stable")[:W]; out.append((t, float(lp[t]), [(int(u), float(lp[u])) for u in top])); n[t] += 1; s = t
                if t % 97 == 5: break                                       # the answer ends by itself
            return out
        N = (lambda t: word[t]) if text or e == "responses" else (lambda t: f"token_id:{t}"); row = lambda t, x, top: [(t, x)] + [(u, y) for u, y in top if u != t]; A = [answer() for _ in range(3 if e == "batch" else 1)]; b = dict(model="m", **full)
        rows = [[dict(token=N(t), logprob=x, top_logprobs=[dict(token=N(u), logprob=y) for u, y in row(t, x, top)[:W]]) for t, x, top in a] for a in A]; use = sum(map(len, A)) + (fault == "rows missing" and e == "chat")
        if e == "completions": b.update(prompt="x", logprobs=W); z = dict(choices=[dict(index=0, finish_reason="stop", logprobs=dict(tokens=[N(t) for t, _, _ in A[0]], token_logprobs=[x for _, x, _ in A[0]], top_logprobs=[{N(u): y for u, y in row(*s)} for s in A[0]]))], usage=dict(completion_tokens=use))
        elif e == "generate": b = dict(text="x", sampling_params=dict(full, max_new_tokens=9), return_logprob=True, top_logprobs_num=W); z = dict(meta_info=dict(completion_tokens=use, output_token_logprobs=[[x, t, None] for t, x, _ in A[0]], output_top_logprobs=[[[y, u, None] for u, y in top] for _, _, top in A[0]]))
        elif e == "responses": b.update(input="x", top_logprobs=W); [b.pop(k) for k in ("top_k", "min_p")]; b.update(top_k=0, min_p=0.0); z = dict(status="completed", output=[dict(content=[dict(logprobs=rows[0])])], usage=dict(output_tokens=use))
        else: m = [dict(role="user", content="x")]; b.update(messages=[m] * 3 if e == "batch" else m, logprobs=True, top_logprobs=W); z = dict(choices=[dict(index=j, finish_reason="stop", logprobs=dict(content=x)) for j, x in enumerate(rows)], usage=dict(completion_tokens=use))
        if fault == "values left out": [b.pop(k, None) for k in c.OFF]
        if fault == "a repetition penalty": b["repetition_penalty"] = 1.1
        if fault == "a grammar": b["structured_outputs"] = dict(regex="a+")
        L.append(dict(request=b, response=z, start=i * 0.1, end=i * 0.1 + 1) if seed % 2 else dict(request=b, response=z))
    with tempfile.TemporaryDirectory() as d:
        f = d + ("/log.jsonl.gz" if seed % 3 else "/log.json"); o = (gzip.open if f.endswith("gz") else open)(f, "wt")
        with o: o.write("\n".join(map(json.dumps, L)) if seed % 3 else json.dumps(L))
        x = subprocess.run([sys.executable, H + "/check.py", "--log", f, "--out", d, "--processes", "1", "--engine", engine], capture_output=True, text=True); return seed, name, x.returncode, (x.stdout.strip() or x.stderr[-500:])


def logs(right):
    jobs = [(i, "right", "", i % 4 == 3, "sglang" if i % 5 == 4 else "vllm") for i in range(right)]; wrong = [("chat ignores top_p", False, "vllm"), ("temperature 10% higher", False, "vllm"), ("penalties ignored", False, "vllm"), ("penalties ignored in sampled answers", False, "vllm")]; blind = [("values left out", False, "vllm"), ("a repetition penalty", False, "vllm"), ("a grammar", False, "vllm")]
    jobs += [(1000 + k, f, f, t, e) for f, t, e in wrong + blind for k in range(6)] + [(2000, "rows missing", "rows missing", False, "vllm")]; want = {**{f: 1 for f, _, _ in wrong}, **{f: 2 for f, _, _ in blind}, "right": 0, "rows missing": 0}; n = {}; shown = set(); bad = 0
    with Pool(int(os.environ.get("JOBS", os.cpu_count()))) as pool:
        for seed, name, rc, text in pool.imap_unordered(log, jobs):
            n.setdefault(name, []).append(rc); bad += rc != want[name]
            if name not in shown or rc != want[name]: shown.add(name); print(f"\n=== {name}, seed {seed}, {(20, 10, 5)[seed // 2 % 3]} log-probabilities: exit code {rc}, expected {want[name]}\n{text}", flush=True)
    print(); [print(f"{name}: {sum(x == want[name] for x in X)} of {len(X)} with exit code {want[name]}") for name, X in n.items()]; false = sum(n["right"]); some = false <= 0.0088 * right + 3 * (0.0088 * right) ** 0.5      # each log has at most eight sampled kinds, each accused with a chance of at most 1.1 in 1,000
    print(f"right logs accused: {false} of {right}; the bound allows {0.0088 * right:.1f} on average; rows of 20, 10 and 5 log-probabilities in turn"); return bool(bad - false or not some)


def seeded_log(a):
    """One log of a made-up server that draws the noise of a step from (seed, step) only, as an engine with seeded requests does: (kind of clients, number of the log, exit code, first lines)."""
    how, number, top_p = a; import numpy as np; V = 200; r = np.random.default_rng(1000 + number); pop = -1.5 * np.log(1 + np.random.default_rng(6).permutation(V)); L = []; first = None
    for i in range(30):
        seed = 7 if how != "a seed for each request" else 1000 * number + i; g = np.random.default_rng([seed, number]); answer = []
        for k in range(40):
            x = (np.random.default_rng([number, k]) if how == "one seed, same beginning" and k < 8 else r).normal(0, 3.5, V) + pop; lp = x - np.log(np.exp(x).sum()); o = np.argsort(-lp, kind="stable"); w = np.exp((lp[o] - lp[o[0]]) / 0.7); w /= w.sum(); C = np.cumsum(w); w[1:][C[:-1] > top_p] = 0; w /= w.sum()
            t = int(o[min(np.searchsorted(np.cumsum(w), g.random(), side="right"), V - 1)]); top = {int(u): float(lp[u]) for u in o[:20]}; top[t] = float(lp[t]); answer.append([t, list(top.items())])
        first = first or answer; L.append([how, "x", dict(temperature=0.7, top_p=0.9, seed=seed), float(i), i + 1.0, first if how == "the same request again" else answer])
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/log.json", "w") as f: json.dump(L, f)
        x = subprocess.run([sys.executable, H + "/check.py", "--log", d + "/log.json", "--out", d, "--processes", "1", "--defaults", "{}"], capture_output=True, text=True, encoding="utf-8"); return how, number, x.returncode, x.stdout.strip() or x.stderr[-500:]


def seeds(each):
    bad = 0; hows = ["a seed for each request", "one seed, other prompts", "one seed, same beginning", "the same request again"]
    jobs = [(h, k, 0.9) for h in hows for k in range(each)] + [(hows[0], 999, 1.0), (hows[1], 999, 1.0)]       # the last two servers ignore top_p: tokens that cannot come, with any seed
    with Pool(min(int(os.environ.get("JOBS", os.cpu_count())), 4)) as pool:
        for (how, number, top_p), (_, _, rc, text) in zip(jobs, pool.map(seeded_log, jobs)):
            want = int(top_p == 1.0); note = "same noise" in text; wrong = rc != want or note != (how != hows[0]); bad += wrong
            print(f"{'BAD' if wrong else 'ok '} {how}, log {number}, {'top_p ignored' if want else 'right server'}: exit code {rc}, expected {want}; the page {'tells' if note else 'does not tell'} of repeated seeds" + (f"\n{text}" if wrong else ""), flush=True)
    return bad


def fit(streams):
    import math, numpy as np, check as c
    p = dict(temperature=0.7, top_p=1.0, top_k=0, min_p=0.0); T = c.tries(p, "vllm"); bad = 0
    def verdict(variance, z):                                               # a log whose rows fit, but for the mean log-chance of its tokens
        row = {i: math.log(x) for i, x in enumerate((0.5, 0.3, 0.2))}; S = c.examine_traffic([[0, row]], p, "vllm", T)[2]; S["fit"] = [z * variance ** 0.5, variance]; return c.measure(None, p, "vllm", None, [S])
    for variance, z, want in ((c.FLOOR - 1, -9, False), (c.FLOOR + 1, -9, True), (c.FLOOR + 1, 9, True), (c.FLOOR + 1, -3, False)):
        m = verdict(variance, z); ok = m["misfit"] == want and m["only_fit"] == want and m["fits"] != want and m["thin"] == (variance < c.FLOOR); bad += not ok; print(f"{'ok ' if ok else 'BAD'} total variance {variance}, {z} standard deviations: {'accused' if m['misfit'] else 'not accused'}")
    r = np.random.default_rng(1); K = 400; best = 1 - 10 ** r.uniform(-5, -1, K); rest = r.dirichlet(np.ones(5) * 0.5, K) * (1 - best)[:, None] + 1e-12; q = np.c_[best, rest]; q /= q.sum(1, keepdims=True); L = np.log(q); mean = (q * L).sum(1); var = (q * L * L).sum(1) - mean ** 2; per = var.mean(); z0 = 3.8906
    for name, times in (("about 1,000 tokens", 2.5), ("just enough for FLOOR", math.ceil(c.FLOOR / (per * K) * 2) / 2)):
        n = int(times * K) // K; extra = np.arange(K) < (times * K) % K; D = np.zeros(streams); V = 0.0
        for i in range(K):
            N = n + int(extra[i]); V += N * var[i]; D += r.multinomial(N, q[i], size=streams) @ L[i] - N * mean[i]
        x = int((np.abs(D) > z0 * V ** 0.5).sum()); heard = V >= c.FLOOR; rate = x / streams * 1e4; print(f"{name}: {int(times * K):,} tokens, total variance {V:.0f}: beyond the bar in {rate:.1f} of 10,000 clean streams; the check {'accuses these' if heard else 'accuses none'}"); bad += heard and rate > 4
    return bad


def dies(x, y, flag, always):
    """x + y; the first time (or always) the process that computes it is gone instead, unless it is the main one."""
    from multiprocessing import parent_process
    if parent_process() and x == 3 and (always or not os.path.exists(flag)): open(flag, "w").close(); os._exit(1)
    return x + y


def workers():
    import threading, check as c
    bad = 0
    for how in ("nothing happens", "a process ends early once", "a process ends early every time", "a process cannot be started once"):
        with tempfile.TemporaryDirectory() as d, c.Workers(3) as w:
            if how == "nothing happens": open(d + "/f", "w").close()
            if how == "a process cannot be started once":
                open(d + "/f", "w").close()
                def broken(*x): raise BrokenPipeError(32, "Broken pipe")
                w.pool.map = broken
            got = {}; T = [threading.Thread(target=lambda k: got.__setitem__(k, w.map(dies, range(9), [k] * 9, [d + "/f"] * 9, [how.endswith("every time")] * 9)), args=(k,)) for k in (10, 20)]; [t.start() for t in T]; [t.join(60) for t in T]      # two threads use the processes at the same time, as in a check
            ok = got == {k: [x + k for x in range(9)] for k in (10, 20)}; bad += not ok; print("ok " if ok else "BAD", how, "" if ok else got)
    return bad


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "seeds": sys.exit(bool(seeds(int((rest + ["3"])[0]))))
    if what == "fit": sys.exit(bool(fit(int((rest + ["100000"])[0]))))
    if what == "shim": shim(rest[0]); sys.exit()
    if what == "draws": sys.exit(draws())
    if what == "workers": sys.exit(bool(workers()))
    if what == "log": sys.exit(logs(int((rest + ["100"])[0])))
    with tempfile.TemporaryDirectory() as d: shim(d); sys.exit(subprocess.run([sys.executable, d + "/test_pathcheck.py", *rest]).returncode)
