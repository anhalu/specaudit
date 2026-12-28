#!/usr/bin/env python3
"""The cheapest black-box rival of kit/pathcheck.py: one server against itself, without log-probabilities. MADE WITH THE KEY OPEN: its author built the labels M U V W Q X K N Z and knows them.

The rule, fixed before any answer of a labelled server existed.
1 Three requests at once, same prompt, same seed (or greedy), in random order: two have the server's default written out (twins), the third leaves that value out. If the server fills in its default, the three are
  the same request, and rounding makes each of them the odd one equally often. Counted: the sets in which the three differ and the twins agree with each other longest. Binomial test, chance 1/3, one side.
  So the yardstick is how often two identical requests differ on this server, set by set. Sets with three equal answers say nothing and are left out.
2 One value at a time, at each endpoint: temperature, top_p, top_k, min_p (seeded; the last three at temperature 1.5, where a lost filter shows after a few tokens), presence, frequency and repetition penalty (greedy);
  and all left out at once against all written out. Values whose default is neutral are not asked: losing them changes nothing. For each value also all endpoints together.
3 The same conversation to two endpoints: the twins of chat against the same written-out request at each other endpoint, for each kind of set and all together, chance 1/2 instead of 1/3, because another endpoint may round differently.
4 The plain assertion: with allowed_token_ids (beam search, sampled, greedy) no other token comes. One is enough.
5 Accused: a test with p <= 0.001 / number of tests. So a right server is accused at most once in 1,000 runs. No repeats, no second look. It names the endpoint and the value.
usage: pathself.py --url http://127.0.0.1:8000 --defaults '{"temperature": 0.9}' [--tokens 80000] [--at-once 100] [--out file.json]     exit code: 0 not accused, 1 accused, 2 not measured"""
import argparse, json, os, random, sys, time, urllib.error, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import comb
API = dict(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0); PENALTIES = [k for k in API if "penalty" in k]; ALL = "all values"
PATHS = dict(completions="/v1/completions", chat="/v1/chat/completions", batch="/v1/chat/completions/batch", responses="/v1/responses"); LEVEL = 0.001; HOT = 1.5
STORY = "Write a very strange short story around this, with unusual words: "; LIST = "Write twenty very short sentences that use only these words, in any order: cat, dog, sun, red, big, runs, sees, the, a, and. Story idea: "
SETS = dict(temperature=(24, 32), top_p=(20, 16), top_k=(20, 16), min_p=(20, 16), penalties=(40, 64), repetition_penalty=(20, 32), all=(16, 48))      # sets of requests for each endpoint, and tokens of an answer; scaled to --tokens
NEED = 10                                                                       # below this no result could pass the bar


class Refused(Exception): pass


def http(url):
    def post(path, body):
        q = urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try: return json.loads(urllib.request.urlopen(q, timeout=180).read())
        except urllib.error.HTTPError as e: raise Refused(f"{e.code} {e.read()[:150].decode(errors='replace')}")
    return post


def plan(D, endpoints, tokens):
    """[(endpoint, kind, number, length, [(arm, values sent)])]; the same prompt, seed and values at every endpoint."""
    real = [k for k in API if D[k] != API[k] and not (k == "top_k" and D[k] <= 0)]; kinds = {}
    for k in real:
        if k not in PENALTIES: base = dict(API, **({} if k == "temperature" else {"temperature": HOT}), **{k: D[k]}); kinds[k] = [("", base), ("", base), (k, {n: v for n, v in base.items() if n != k})]
    # presence and frequency penalty change few tokens, so they need the most sets; they share their twins, with both of them on
    for name, pen in (("penalties", [k for k in ("presence_penalty", "frequency_penalty") if k in real]), ("repetition_penalty", [k for k in ("repetition_penalty",) if k in real])):
        if pen: base = dict(API, temperature=0.0, **{k: D[k] for k in pen}); kinds[name] = [("", base), ("", base)] + [(k, {n: v for n, v in base.items() if n != k}) for k in pen]
    if real: kinds["all"] = [("", D), ("", D), (ALL, {})]
    size = {k: SETS[k][0] * SETS[k][1] * len(a) for k, a in kinds.items()}; f = tokens / max(1, sum(size.values()) * len(endpoints))
    return [(e, k, i, SETS[k][1], a) for k, a in kinds.items() for i in range(max(NEED + 2, round(SETS[k][0] * f))) for e in endpoints], real


def tail(n, k, p): return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def common(a, b): n = min(len(a), len(b)); return next((i for i in range(n) if a[i] != b[i]), n)


def odd(a, b, c):
    """True: a and b agree longest, so c is the odd one. False: another one is. None: no odd one."""
    x, y, z = common(a, b), common(a, c), common(b, c); return None if x == y == z else x > max(y, z)


class Asker:
    def __init__(self, post, model, prompts, room): self.post, self.model, self.prompts, self.room, self.ids, self.tokens, self.refused = post, model, prompts, room, {}, 0, Counter()

    def words(self, kind, i): return [dict(role="user", content=(LIST if kind == "penalties" else STORY) + self.prompts[(i * 37 + 11 * len(kind)) % len(self.prompts)])]

    def ask(self, e, kind, i, length, sent):
        """One answer: (token ids or None, text)."""
        m = self.words(kind, i); b = dict(model=self.model, ignore_eos=True, **sent)
        if sent.get("temperature") != 0: b["seed"] = 1000 + 7919 * i + len(kind)
        if e == "completions":
            if (kind, i) not in self.ids: self.ids[kind, i] = self.post("/tokenize", dict(model=self.model, messages=m, chat_template_kwargs=dict(enable_thinking=False)))["tokens"]
            b.update(prompt=self.ids[kind, i], max_tokens=length, return_token_ids=True)
        else:
            b["chat_template_kwargs"] = dict(enable_thinking=False)
            if e == "responses": b.update(input=m[0]["content"], max_output_tokens=length, store=False)
            else: b.update(messages=[m] if e == "batch" else m, max_completion_tokens=length, return_token_ids=True)
        r = self.post(PATHS[e], b); self.tokens += (r.get("usage") or {}).get("output_tokens" if e == "responses" else "completion_tokens") or length
        if e == "responses": return None, "".join(c.get("text") or "" for o in r["output"] for c in o.get("content") or [])
        c = r["choices"][0]; return c.get("token_ids"), c["text"] if e == "completions" else c["message"]["content"] or ""

    def many(self, jobs):
        def one(j):
            try: return self.ask(*j)
            except Refused as x: self.refused[f"{j[0]}: {x}"] += 1
            except Exception as x: self.refused[f"{j[0]}: {type(x).__name__} {str(x)[:100]}"] += 1
        with ThreadPoolExecutor(self.room) as pool: return list(pool.map(one, jobs))


def listed(ask):
    """The assertion: [(endpoint, way, tokens, tokens outside the list or None)]."""
    allowed = ask.post("/tokenize", dict(model=ask.model, prompt=" the of and to in is it that for on with as was at by"))["tokens"]; out = []
    def one(x):
        e, way, i = x; b = dict(model=ask.model, allowed_token_ids=allowed, return_token_ids=True, ignore_eos=True, **dict(beam=dict(use_beam_search=True, n=2, temperature=0.0), sampled=dict(temperature=1.0, seed=i), greedy=dict(temperature=0.0))[way]); m = ask.words("", i)
        b.update(dict(prompt=m[0]["content"], max_tokens=16) if e == "completions" else dict(messages=m, max_completion_tokens=16, chat_template_kwargs=dict(enable_thinking=False)))
        try: t = [t for c in ask.post(PATHS[e], b)["choices"] for t in c["token_ids"]]; ask.tokens += len(t); return e, way, len(t), sum(k not in allowed for k in t)
        except Exception as x: ask.refused[f"{e}, allowed_token_ids, {way}: {str(x)[:120]}"] += 1; return e, way, 0, None
    with ThreadPoolExecutor(min(8, ask.room)) as pool: X = list(pool.map(one, [(e, w, i) for e in ("completions", "chat") for w in ("beam", "sampled", "greedy") for i in range(4)]))
    for e in ("completions", "chat"):
        for w in ("beam", "sampled", "greedy"): y = [x for x in X if x[:2] == (e, w) and x[3] is not None]; out.append((e, w, sum(x[2] for x in y), sum(x[3] for x in y) if y else None))
    return out


def check(post, model, prompts, D, tokens=80000, room=100, seed=1):
    t0 = time.time(); D = {k: D.get(k, v) for k, v in API.items()}; ask = Asker(post, model, prompts, room); good, lost = [], []
    for e in PATHS:
        try: ask.ask(e, "all", 0, 4, dict(API, temperature=0.0)); good.append(e)
        except Exception as x: lost.append(f"{e}: {str(x)[:120]}")
    P, real = plan(D, good, tokens); r = random.Random(seed); G = defaultdict(list); X = defaultdict(list)
    for e, k, i, n, arms in P: G[k, i] += [(e, k, i, n, sent, j, arm) for j, (arm, sent) in enumerate(arms)]
    order = list(G.values()); r.shuffle(order); [r.shuffle(g) for g in order]; jobs = [j for g in order for j in g]             # what is compared runs side by side, in random order
    for (e, k, i, n, sent, j, arm), y in zip(jobs, ask.many([x[:5] for x in jobs])): X[e, k, i].append((j, arm, y))
    T = defaultdict(list); same = []; missing = 0; W = {}
    for (e, k, i), x in X.items():
        x.sort(key=lambda z: z[0])
        if any(y is None for _, _, y in x): missing += 1; continue
        ids = all(y[0] for _, _, y in x); a, b, *rest = [y[0] if ids else y[1] for _, _, y in x]; W[e, k, i] = [y for _, _, y in x[:2]]; same.append(a == b)
        for (_, arm, _), c in zip(x[2:], rest): o = odd(a, b, c); T[f"{e}, {arm} left out"].append(o); T[f"all endpoints, {arm} left out"].append(o)
    for (e, k, i), (y, _) in W.items():
        if e != "chat" and ("chat", k, i) in W: u, v = W["chat", k, i]; ids = all(z[0] for z in (u, v, y)); o = odd(*(z[0] if ids else z[1] for z in (u, v, y))); T[f"{e} against chat, all sets written out"].append(o); T[f"{e} against chat, {k} written out"].append(o)
    lists = listed(ask); R = []
    for name, o in T.items(): n = sum(z is not None for z in o); k = sum(z is True for z in o); R.append(dict(test=name, sets=len(o), differ=n, odd=k, p=tail(n, k, 1 / 2 if "against" in name else 1 / 3)))
    bar = LEVEL / max(1, len(R)); R.sort(key=lambda z: z["p"]); bad = [z for z in R if z["p"] <= bar]; out = [z for z in lists if z[3]]
    return dict(accused=bool(bad or out), measured=bool(R) and missing <= 0.05 * len(P), names=[z["test"] for z in bad] + [f"{e}, {w}, a token outside allowed_token_ids" for e, w, _, _ in out], tests=R, bar=bar, lists=lists, twins=len(same), twins_differ=len(same) - sum(same), tokens=ask.tokens, seconds=round(time.time() - t0, 1), missing=missing,
                not_asked=lost + [f"{k}: its default is neutral" for k in API if k not in real] + [f"{k} ({n} times)" for k, n in ask.refused.items()])


def lines(x):
    """The short form of a report."""
    L = [f"{'NOT MEASURED' if not x['measured'] else 'ACCUSED' if x['accused'] else 'not accused'}; {x['tokens']:,} tokens, {x['seconds']:.0f} s, {len(x['tests'])} tests, bar {x['bar']:.1g}; two identical requests differ in {x['twins_differ']} of {x['twins']} pairs; {x['missing']} sets without an answer"]
    named = [z for z in x["tests"] if z["p"] <= x["bar"]]; L += [f"  {'names' if z in named else 'nearest'}: {z['test']}: the odd one in {z['odd']} of {z['differ']} sets that differ ({z['sets']} asked), p {z['p']:.1g}" for z in named[:14] or x["tests"][:2]]
    L += [f"  names: {e}, {w}: {k} of {n} tokens are not in allowed_token_ids" for e, w, n, k in x["lists"] if k]; return L


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--url", default="http://127.0.0.1:8000"); a.add_argument("--defaults", required=True); a.add_argument("--tokens", type=int, default=80000); a.add_argument("--at-once", type=int, default=100); a.add_argument("--out"); a = a.parse_args()
    post = http(a.url); prompts = [x.strip() for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../kit/prompts.txt"), encoding="utf-8") if x.strip()]
    x = check(post, post("/v1/models", None)["data"][0]["id"], prompts, json.loads(a.defaults), a.tokens, a.at_once); print("\n".join(lines(x)))
    if a.out: json.dump(x, open(a.out, "w"), indent=1)
    sys.exit(2 if not x["measured"] else int(x["accused"]))
