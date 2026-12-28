#!/usr/bin/env python3
"""pathself2.py against stand-in servers in this process: a toy language model with scores in steps of 1/8, other batches that round differently, seeded noise keyed by seed, position and token; right, and with faults of its author's own
(not the sealed ones: their keys were not read). Counts false accusations and catches, by family.
usage: test_pathself2.py [right runs] [runs per fault] [names of faults ...]"""
import json, math, os, random, sys, time, zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pathself as S, pathself2 as S2
D1 = dict(temperature=0.9, top_p=0.85, top_k=40, min_p=0.04, presence_penalty=0.6, frequency_penalty=0.4, repetition_penalty=1.15); D2 = dict(temperature=0.6, top_k=20, top_p=0.95); SIZE = 400; M64 = (1 << 64) - 1
FAULTS = ["right", "right, without batch chat", "top_k keeps one more", "top_k keeps one less", "top_p leaves out the token that crosses", "top_p keeps one more", "top_p of all tokens, not of what is left", "min_p against 1, not the best", "min_p before the temperature", "top_p before the temperature", "temperature 10% too high",
    "temperature 25% too high", "temperature 3% too high", "min_p ignored beside top_p", "last token lost when top_p drops nothing", "last token lost beside min_p", "top_k ignored above 32", "seeds cut to 32 bits", "seeds 2i and 2i+1 share their noise", "noise without the position", "uniform instead of Gumbel noise", "1 draw in 50 uniform over the kept",
    "no seed: top_p ignored", "seed ignored in 1 of 8 requests", "values of the first request beside others", "best token lost in 1 of 20 draws", "scores above 25 cut", "min_p compares with the second best", "filter on when a group is above 100 tokens", "logit_bias ignored", "top_p lost at chat", "min_p lost at batch chat", "presence_penalty lost at batch chat", "frequency_penalty lost at completions", "repetition_penalty lost at chat", "allowed list ignored when greedy"]


def noise(seed, pos, ids):
    """Gumbel noise from a hash of seed, position and token (splitmix64)."""
    z = (np.asarray(ids, np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64((seed * 0xD6E8FEB86659FD93 + pos * 0xCA5A826395121157 + 0x1234567) & M64)
    with np.errstate(over="ignore"): z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(float) * 2.0 ** -53 + 1e-17


ROUGH = float(os.environ.get("ROUGH", 0.10))


class Toy:
    def __init__(self, D, fault, seed): self.D, self.f, self.r, self.g, self.rows, self.moves, self.seed, self.n = {**S.API, **D}, fault, random.Random(seed), np.random.default_rng(seed), {}, {}, seed, 0

    def words(self, s): return [zlib.crc32(w.encode()) % SIZE for w in s.replace(",", " ").split()]

    def row(self, tail):
        if tail not in self.rows: g = np.random.default_rng(zlib.crc32(repr(tail).encode())); self.rows[tail] = np.round((g.normal(0, 2.4, SIZE) + 14) * 8) / 8
        return self.rows[tail]

    def shape(self, key):
        """How another batch shape moves all scores, for good: on Qwen3-0.6B in bf16 the std is 0.07 (median) to 0.10 (largest of 240 comparisons), the largest single move 0.44."""
        if key not in self.moves: self.moves[key] = np.random.default_rng([self.seed, zlib.crc32(repr(key).encode())]).normal(0, ROUGH, SIZE)
        return self.moves[key]

    def post(self, path, b):
        if path == "/tokenize": return dict(tokens=self.words(b["prompt"] if "prompt" in b else b["messages"][0]["content"]))
        e = next(k for k, v in S.PATHS.items() if v == path); p = {**self.D, **{k: b[k] for k in S.API if b.get(k) is not None}}
        if self.f == "right, without batch chat" and e == "batch": raise S.Refused("501 not supported")
        if " lost at " in self.f and self.f.split(" lost at ")[1].split()[0] == e: k = self.f.split()[0]; p[k] = b[k] if k in b else S.API[k]
        m = b.get("messages"); ids = b["prompt"] if e == "completions" else self.words(b["input"] if e == "responses" else (m[0] if e == "batch" else m)[0]["content"]); ids = self.words(ids) if isinstance(ids, str) else ids
        n = b.get("max_tokens") or b.get("max_completion_tokens") or b.get("max_output_tokens"); C = [self.text(ids, p, None if b.get("seed") is None else b["seed"] + j, n, b) for j in range(b.get("n") or 1)]; self.n += 1; t = ["".join(chr(200 + k) for k in c) for c in C]
        if e == "responses": return dict(output=[dict(content=[dict(text=t[0])])], usage=dict(output_tokens=n))
        return dict(choices=[dict(index=j, token_ids=c, text=x, message=dict(content=x)) for j, (c, x) in enumerate(zip(C, t))], usage=dict(completion_tokens=n * len(C)))

    def text(self, ids, p, seed, n, b):
        out = []; f, g = self.f, self.g; hurt = f == "seed ignored in 1 of 8 requests" and self.r.random() < .125; T, k, tp, mp = p["temperature"], p["top_k"], p["top_p"], p["min_p"]
        if f == "values of the first request beside others" and 100 < self.n and self.r.random() < .5 and T: T, k, tp, mp = 1.0, 0, 0.95, 0.0
        if seed is None and f == "no seed: top_p ignored": tp = 1.0
        if seed is None: seed = self.r.getrandbits(62)
        if f == "seeds cut to 32 bits": seed &= 0xFFFFFFFF
        if f == "seeds 2i and 2i+1 share their noise": seed &= ~1
        allowed = b.get("allowed_token_ids"); allowed = None if f == "allowed list ignored when greedy" and T == 0 and len(allowed or []) > 2 else allowed; bias = b.get("logit_bias") or {}; rep, pre, fre = p["repetition_penalty"], p["presence_penalty"], p["frequency_penalty"]
        for i in range(n):
            x = self.row(tuple((ids + out)[-2:]) + ((len(ids) + i) % 7,))
            x = x + self.shape((tuple((ids + out)[-2:]), len(ids) % 7, T == 0 and len(b.get("allowed_token_ids") or []) == 2, b.get("n") or 1, i if n > 2 else 0))      # requests of one kind run in one batch shape
            if g.random() < .25: x = x + np.round(g.normal(0, .06, SIZE) * 8) / 8          # another batch
            for t in set(out) if (rep, pre, fre) != (1, 0, 0) else (): x[t] = (x[t] / rep if x[t] > 0 else x[t] * rep) - pre - out.count(t) * fre
            if f != "logit_bias ignored":
                for t, v in bias.items(): x[int(t) % SIZE] += v
            if f == "scores above 25 cut": x = np.minimum(x, 25.0)
            tok = np.array(sorted(set(allowed))) if allowed else np.arange(SIZE); x = x[tok]
            if T == 0: out.append(int(tok[x.argmax()])); continue
            t = T * (1.1 if "10%" in f else 1.25 if "25%" in f else 1.03 if "3%" in f else 1); o = np.argsort(-x, kind="stable"); z = x[o] / t; z -= z[0]; z0 = x[o] - x[o[0]]; N = len(o); keep = N; all_ = np.exp(z)
            if mp > 0 and not (f == "min_p ignored beside top_p" and tp < 1):
                w = z0 if f == "min_p before the temperature" else z; best = 0.0 if f != "min_p compares with the second best" or N < 2 else w[1]; c = w >= best + math.log(mp)
                if f == "min_p against 1, not the best": c = all_ / all_.sum() >= mp
                keep = max(1, int(c.sum()))
            if k > 0 and not (f == "top_k ignored above 32" and k > 32): keep = max(1, min(keep, k + (f == "top_k keeps one more") - (f == "top_k keeps one less")))
            before = keep
            if tp < 1 and not (f == "filter on when a group is above 100 tokens" and keep > 100):
                q = np.exp(z0 if f == "top_p before the temperature" else z)[:keep]; q = q / (all_.sum() if f == "top_p of all tokens, not of what is left" else q.sum()); keep = max(1, int((np.cumsum(q) - q < tp).sum()))
                if f == "top_p leaves out the token that crosses" and keep < before: keep = max(1, keep - 1)
                if f == "top_p keeps one more": keep = min(before, keep + 1)
                if f == "last token lost when top_p drops nothing" and keep == before: keep = max(1, keep - 1)
            if f == "last token lost beside min_p" and mp > 0: keep = max(1, keep - 1)
            z = z[:keep]; ids_ = tok[o[:keep]]
            if f == "1 draw in 50 uniform over the kept" and g.random() < .02: out.append(int(ids_[g.integers(keep)])); continue
            if f == "best token lost in 1 of 20 draws" and keep > 1 and g.random() < .05: z = z[1:]; ids_ = ids_[1:]
            u = g.random(len(ids_)) if hurt else noise(seed, 0 if f == "noise without the position" else len(ids) + i, ids_); out.append(int(ids_[(z + (u if f == "uniform instead of Gumbel noise" else -np.log(-np.log(u)))).argmax()]))
        return out


WORDS = [x.strip() for x in open(os.path.dirname(os.path.abspath(__file__)) + "/../kit/prompts.txt", encoding="utf-8") if x.strip()]


def run(job):
    f, D, seed, tokens = job; t = time.time(); x, k = S2.check(Toy(D, f, seed).post, "toy", WORDS, D, tokens, 1, seed); y = None
    if seed % 40 == 0: k = json.loads(json.dumps(k)); y, _ = S2.check(None, "toy", WORDS, k["defaults"], k["tokens"], 1, k["seed"], k); y = all(json.loads(json.dumps(x[n])) == json.loads(json.dumps(y[n])) for n in ("accused", "names", "tests", "lists", "families"))
    return f, x["accused"], [a for a, v in x["families"].items() if v], x["names"], x["tokens"], x["measured"], min(z["p"] for z in x["tests"]), len(x["tests"]), y, x["not_asked"], round(time.time() - t, 1)


if __name__ == "__main__":
    a = sys.argv[1:]; right, each = [int(v) for v in (a + ["200", "4"][len(a):])[:2]]; J = [("right", D1 if i % 4 else D2, i, 100000 if i % 4 else 47000) for i in range(right)] + [(f, D1, 5000 + i, 100000) for f in FAULTS[1:] if not a[2:] or f in a[2:] for i in range(each)]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 12))) as pool: R = list(pool.map(run, J, chunksize=1))
    for f in FAULTS:
        x = [r for r in R if r[0] == f]; n = Counter(z for r in x for z in r[3]); fam = Counter(z for r in x for z in r[2])
        if x: print(f"{f}: accused {sum(r[1] for r in x)} of {len(x)} ({', '.join(f'{k} {v}' for k, v in fam.items()) or 'by none'}); tokens {max(r[4] for r in x):,}; tests {max(r[7] for r in x)}; not measured {sum(not r[5] for r in x)}; corrected p below 0.05 in {sum(r[6] < .05 for r in x)}, smallest {min(r[6] for r in x):.1g}; judged again equal {[r[8] for r in x].count(True)} of {sum(r[8] is not None for r in x)}; " + "; ".join(f"{k} {v}" for k, v in n.most_common(2)))
    for k, v in Counter(k for r in R for k in r[9]).most_common(8): print(f"  not asked, {v} times: {k}")
    sys.exit(int(any(r[1] for r in R if r[0].startswith("right"))))
