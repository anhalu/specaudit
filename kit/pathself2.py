#!/usr/bin/env python3
"""Version 2 of the text-only rival of kit/pathcheck.py: one server, its answers and nothing else, no log-probabilities. Everything of version 1 (cert/pathself.py, unchanged) plus three families.
Written without the keys of the sealed sampler faults; its author knew the public lost token bug (vLLM #66792) and that one sealed fault hangs on row 0 of the batch (it stands in path-self-rival.md).

THE LAW it uses (vLLM's documentation of SamplingParams): scores plus logit_bias, only allowed_token_ids, divided by the temperature; min_p keeps chances of at least min_p times the best; then the best top_k; then the
smallest group of best tokens whose share of what is left reaches top_p; one draw from what is left, by the seed. So a value that drops nothing changes nothing, and with one seed two filters that keep the same tokens give the same token.

1 VERSION 1  left out against written out, endpoint against endpoint, allowed_token_ids. 46% of the tokens.
2 PAIRS      sets of three, side by side in random order: two twins and one request written another way that must mean the same. Counted: the sets that differ where the twins agree. Binomial test, chance 1/2 (not 1/3: another
             way of writing may take another path, which may round differently). On ordinary text (12 tokens, all tokens allowed) and on boards (below).
             Also the left-out sets of version 1 on boards, at three endpoints (chance 1/3).
3 CHANCES    a board is a prompt and 40 (some boards: 200) allowed tokens whose first-token chances are KNOWN from text alone: greedy answers between two tokens, one of them with a logit_bias, show the difference of their scores (halving, 11 steps);
             then logit_bias gives the scores any shape. The filters of a board cut at a step that rounding cannot move. That +-99 decides a greedy answer is a test by itself. Counted over many seeds: each token and the best 1, 2, 3 ... tokens together, against the law, for seeded and
             unseeded requests. The scores may be off by ROOM each: the chance of a test is the worst one over 300 such changes. The second token of two is tested the same way, given the first.
4 DRAWS      on a board with 16 nearly equal tokens: other seeds are other draws (neighbouring seeds, seeds 2^16, 2^31, 2^32 apart, no seed), the same seed is the same draw (again, alone against in a crowd, at another place in a batch).
Accused: a test with p <= 0.001 after correction for the number of tests (half of the risk for version 1, half for the rest: at most one false accusation in 1,000 runs); or one token outside allowed_token_ids. No repeats, no second look.
usage: pathself2.py --url http://127.0.0.1:8000 --defaults '{"temperature": 0.9}' [--tokens 100000] [--at-once 100] [--out file.json]     exit code: 0 not accused, 1 accused, 2 not measured"""
import argparse, json, math, os, random, sys, threading, time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pathself as S
LEVEL = 0.001; ROOM = 0.45; STEPS = 11; WINDOW = 48.0; FAN = 64; BLOCKS = 5; MANY = 100000; OFF = dict(S.API, top_k=0); V = lambda T=1.0, k=0, p=1.0, m=0.0: dict(OFF, temperature=T, top_k=k, top_p=p, min_p=m)
STARTS = [1000, 2 ** 31 + 12345, 2 ** 32 + 777, 50021, 2 ** 45 + 99, 2 ** 53 - 5000, 900001, 7]      # the first seeds of the blocks: small, around 32 bits, large


def steps(*groups):
    """Scores of a board from (tokens, step down before the group, step down at each token of the group)."""
    x = []; at = 0.0
    for n, jump, slope in groups:
        at -= jump
        for _ in range(n): x.append(at); at -= slope
        at += slope
    return x


# name: (list, values, target scores, other ways of writing at most). Each cut lies at a step that scores off by ROOM do not move (searched offline with the law; kept() checks it again). 0 other ways: twice as many draws instead
BOARDS = {"temperature 0.9": (0, V(0.9), steps((10, 0, .25), (30, .25, .05)), 0), "temperature 0.5": (1, V(0.5), steps((12, 0, .1), (28, .3, .03)), 0), "temperature 1.9": (2, V(1.9), steps((8, 0, 0), (32, 4.5, 0)), 0),
    "top_k": (0, V(1.0, k=8), steps((8, 0, 0), (32, 1.2, 0)), 3), "top_k 35": (3, V(1.0, k=35), steps((35, 0, 0), (165, 1.5, 0)), 1), "top_p": (1, V(1.0, p=.65), steps((2, 0, 0), (38, 4.8, 0)), 4), "min_p": (2, V(1.0, m=.1), steps((3, 0, .1), (37, 3.3, 0)), 4),
    "min_p, hot": (0, V(2.0, m=.1), steps((3, 0, 0), (6, 3.45, 0), (31, 2.3, 0)), 2), "min_p, one clear best": (1, V(1.0, m=.1), steps((1, 0, 0), (4, 1.25, 0), (35, 2.15, 0)), 2), "all three": (0, V(0.9, 40, .85, .04), steps((2, 0, .3), (38, 3.7, 0)), 3),
    "top_k and top_p, cold": (1, V(0.7, 20, .8), steps((2, 0, 0), (38, 3.5, 0)), 3), "top_k 20, top_p 0.95": (2, V(0.6, 20, .95), steps((11, 0, 0), (29, 2.2, 0)), 2), "top_p, hot": (0, V(1.5, p=.9), steps((21, 0, 0), (19, 3.45, 0)), 2),
    "min_p and top_p, hot": (1, V(2.0, p=.9, m=.05), steps((26, 0, 0), (14, 3.46, 0)), 2), "top_p of what min_p left": (3, V(1.0, p=.6, m=.06), steps((2, 0, 0), (3, 1.7, 0), (195, 2.25, 0)), 2),
    "top_p of what top_k left": (3, V(1.0, k=10, p=.55), steps((2, 0, 0), (8, 2.3, 0), (190, 1.2, 0)), 2), "top_k 150": (3, V(1.0, k=150), steps((150, 0, 0), (50, 1.2, 0)), 1), "top_p, 150 tokens": (3, V(1.0, p=.9), steps((150, 0, 0), (50, 1.4, 0)), 1), "one token left": (1, V(1.0, k=1), steps((1, 0, 0), (39, 1.2, 0)), 3)}
TWO = {"two": V(2.0), "two, filtered": V(1.8, 4, .9, .02)}; FLAT = (0, V(1.0), [0.0] * 16); SHARE = 0.46
# ordinary text: name: (values, {other way of writing: values changed})
WAYS = {"top_p": (V(1.2, p=.85), dict(k=("a top_k that drops nothing", dict(top_k=MANY)), m=("a tiny min_p", dict(min_p=1e-9)))), "min_p": (V(1.2, m=.06), dict(p=("a top_p that drops nothing", dict(top_p=.99999)), k=("a top_k that drops nothing", dict(top_k=MANY)))),
    "top_k": (V(1.5, k=12), dict(p=("a top_p that drops nothing", dict(top_p=.99999)), m=("a tiny min_p", dict(min_p=1e-9)))), "no filter": (V(1.0), dict(m=("a tiny min_p", dict(min_p=1e-9)), k=("a top_k that drops nothing", dict(top_k=MANY)), p=("a top_p that drops nothing", dict(top_p=.999999)))),
    "forms": (V(1.0, 20, .9), dict(a=("other forms of the same values", dict(temperature=1, n=1, logit_bias={"100": 0.0}, min_tokens=0, stop=[], presence_penalty=0, repetition_penalty=1)), b=("a longer answer", dict(max_tokens=20)), c=("bad words that cannot come", dict(bad_words=["\u2042\u2042\u2042 zq"]))))}
SETS, LONG = 20, 12


def law(x, v):
    """The chances of each token, for rows of scores: the declared law."""
    z = np.asarray(x, float) / v["temperature"]; z = z - z.max(-1, keepdims=True); o = np.argsort(-z, -1, kind="stable"); s = np.take_along_axis(z, o, -1); keep = np.ones(s.shape, bool)
    if v["min_p"] > 0: keep &= s >= math.log(v["min_p"])
    if v["top_k"] > 0: keep &= np.arange(s.shape[-1]) < v["top_k"]
    e = np.where(keep, np.exp(s), 0); e /= e.sum(-1, keepdims=True)
    if v["top_p"] < 1: e = np.where(np.cumsum(e, -1) - e < v["top_p"], e, 0); e /= e.sum(-1, keepdims=True)
    y = np.zeros_like(e); np.put_along_axis(y, o, e, -1); return y


def moved(x, room, seed=0): x = np.asarray(x, float); return np.concatenate([x[None], x + np.random.default_rng(seed).uniform(-room, room, (300, len(x)))])


def kept(x, v, room): u = law(moved(x, room), v) > 0; return u[0] if (u == u[0]).all() else None


LOG = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 200000)))])                         # log of i!


def above(n, k, q):
    """P(at least k of n) at chance q."""
    if k <= 0 or q >= 1: return 1.0
    if q <= 0: return 0.0
    i = np.arange(k, n + 1); return float(min(1.0, np.exp(LOG[n] - LOG[i] - LOG[n - i] + i * math.log(q) + (n - i) * math.log1p(-q)).sum()))


def outside(n, k, low, high): return min(1.0, 2 * min(above(n, k, high), above(n, n - k, 1 - low)))      # p of k hits in n draws when the chance may lie anywhere from low to high


def counted(got, q):
    """Counts of the tokens against rows of chances (row 0: as measured; the others: scores moved): (p corrected for the cells, the worst cell)."""
    n = int(sum(got)); o = [int(t) for t in np.argsort(-q[0], kind="stable")]; out = [t for t in o if q[:, t].max() == 0]; o = [t for t in o if t not in out]; w = []
    cells = [([t], f"token {i + 1}") for i, t in enumerate(o)] + [(o[:i], f"the best {i}") for i in range(2, len(o))] + ([(out, "tokens the filter drops")] if out else [])
    for t, name in cells: s = q[:, t].sum(1); k = int(sum(got[j] for j in t)); w.append((outside(n, k, max(0.0, s.min() * .98 - .001), min(1.0, s.max() * 1.02 + .001)), f"{name}: {k} of {n}, the law says {s.min():.1%} to {s.max():.1%}"))
    p, text = min(w); return min(1.0, p * len(w)), text


class Lost(Exception): pass


class Line:
    """Asks, many at once, and keeps the answers in the order asked. With saved answers it needs no server."""

    def __init__(self, post, model, room, saved=None): self.post, self.model, self.room, self.tokens, self.refused, self.log, self.saved = post, model, room, 0, Counter(), [], deque(saved) if saved is not None else None

    def many(self, bodies, room=None):
        def one(b):
            b = dict(b); e = b.pop("endpoint", "completions"); words = b.pop("words", None)
            if e != "completions": m = [dict(role="user", content=words)]; del b["prompt"]; b.update(messages=[m] if e == "batch" else m, max_completion_tokens=b.pop("max_tokens"), chat_template_kwargs=dict(enable_thinking=False))
            try: r = self.post(S.PATHS[e], dict(model=self.model, ignore_eos=True, return_token_ids=True, **b)); c = sorted(r["choices"], key=lambda c: c.get("index", 0)); return [list(x["token_ids"]) for x in c]
            except Exception as x: return f"{type(x).__name__}: {str(x)[:140]}"
        if self.saved is not None: out = self.saved.popleft()
        else:
            with ThreadPoolExecutor(room or self.room) as pool: out = list(pool.map(one, bodies))
        self.log.append(out); self.tokens += sum(len(t) for r in out if not isinstance(r, str) for t in r); self.refused.update(r for r in out if isinstance(r, str)); return [None if isinstance(r, str) or not all(r) else r for r in out]


def measure(line, places):
    """The scores of each place's tokens against its first token, from greedy text. places: [(prompt, tokens)]. Returns the scores and the share of tokens whose answers at the measured value +- ROOM were not as expected."""
    J = [(i, j) for i, (_, t) in enumerate(places) for j in range(1, len(t))]; low = np.full(len(J), -WINDOW); high = -low
    ask = lambda b: [None if r is None else r[0][0] == places[i][1][j] for (i, j), r in zip(J, line.many([dict(OFF, temperature=0.0, prompt=places[i][0], max_tokens=1, allowed_token_ids=[places[i][1][0], places[i][1][j]], logit_bias={str(places[i][1][j]): float(v)}) for (i, j), v in zip(J, b)]))]
    for _ in range(STEPS):
        mid = (low + high) / 2; won = ask(mid)
        if any(w is None for w in won): raise Lost("greedy requests with allowed_token_ids and logit_bias were refused")
        won = np.array(won); high = np.where(won, mid, high); low = np.where(won, low, mid)
    need = (low + high) / 2; a, b = ask(need - ROOM), ask(need + ROOM); wrong = [x is not False or y is not True for x, y in zip(a, b)]
    if sum(abs(need) > WINDOW - .5) > .1 * len(need): raise Lost("logit_bias does not move greedy answers, or the scores lie too far apart")
    x = [np.zeros(len(t)) for _, t in places]
    for (i, j), v in zip(J, need): x[i][j] = -v
    return x, sum(wrong) / len(wrong)


def steered(line, prompt, some, test):
    """The assertion about logit_bias: +-99 decides between two allowed tokens."""
    J = [(t, v) for t in some[1:] for v in (99.0, -99.0)]; Y = line.many([dict(OFF, temperature=0.0, prompt=prompt, max_tokens=1, allowed_token_ids=[some[0], t], logit_bias={str(t): v}) for t, v in J])
    if any(y is None for y in Y): raise Lost("greedy requests with allowed_token_ids and logit_bias were refused")
    k = sum(y[0][0] != (t if v > 0 else some[0]) for y, (t, v) in zip(Y, J)); test("logit_bias of 99 decides a greedy answer", "chances", above(len(J), k, .01), f"not in {k} of {len(J)}")
    if k: raise Lost("logit_bias does not decide greedy answers")


def majority(name, family, triples, chance=0.5):
    """triples: (twin, twin, other). One test."""
    o = [S.odd(a, b, c) for a, b, c in triples]; n = sum(z is not None for z in o); k = sum(z is True for z in o); return dict(test=name, family=family, p=above(n, k, chance), note=f"the other way of writing is the odd one in {k} of {n} sets that differ, {len(o)} asked")


def boards(line, words, prompts, contents, D, ends, scale, seed, not_asked):
    """Families 2 to 4. words: the model's own tokens to choose lists from; prompts: token ids."""
    r = random.Random(seed); R = []; blocks = max(3, round(BLOCKS * scale)); sets = max(14, round(SETS * scale)); test = lambda name, family, p, note: R.append(dict(test=name, family=family, p=p, note=note))
    pick = r.sample(words, 320); lists = [pick[:40], pick[40:80], pick[80:120], pick[120:]]; five = lists[2][:5]; places = list(zip(prompts, lists)) + [(prompts[2] + [t], five) for t in five]
    try: steered(line, prompts[0], lists[0], test); X, wrong = measure(line, places)
    except Lost as x: X = None; not_asked.append(f"boards: {x}")
    if X is not None and wrong > .15: X = None; not_asked.append(f"boards: scores are not steady ({wrong:.0%} of tokens)")
    jobs = []; room = ROOM                                                                     # (key, body); requests of one key are sent side by side

    def board(i, v, shape, up=0.0):                                                            # a request on list i with the scores of this shape; returns the body and the scores as measured
        t = lists[i][:len(shape)]; x = X[i][:len(shape)]; b = np.clip(np.array(shape) - x, -99, 99); b = np.round(b - (b.max() + b.min()) / 2 + up, 4); return dict(v, prompt=prompts[i], max_tokens=1, allowed_token_ids=t, logit_bias={str(a): float(c) for a, c in zip(t, b)}), x + b - (x + b).max()
    if X is not None:
        plan = {}
        for name, (i, v, shape, most) in BOARDS.items():
            body, x = board(i, v, shape); k = kept(x, v, room); arms = {}
            if v["top_k"] == 0: arms["a top_k that drops nothing"] = dict(v, top_k=MANY if len(plan) % 2 else len(shape))
            if v["top_p"] == 1: arms["a top_p that drops nothing"] = dict(v, top_p=.99999)
            if v["min_p"] == 0: arms["a tiny min_p"] = dict(v, min_p=1e-9)
            if k is not None and not k.all():                                                  # the same tokens kept by another filter
                n = int(k.sum()); e = np.sort(law(x, V(v["temperature"])))[::-1]; c = np.cumsum(e); T = v["temperature"]
                for what, w in (("the same tokens kept by top_k", V(T, k=n)), ("the same tokens kept by top_p", V(T, p=float((c[n - 1] + (c[n - 2] if n > 1 else 0)) / 2))), ("the same tokens kept by min_p", V(T, m=float(math.sqrt(e[n - 1] * e[n]) / e[0])))):
                    u = kept(x, w, room)
                    if w != v and u is not None and (u == k).all() and sum(a.startswith("the same") for a in arms) < 2: arms[what] = w
            names = list(arms); r.shuffle(names); names.sort(key=lambda a: not a.startswith("the same")); names = names[1:] + names[:1] if most == 1 else names; arms = {a: arms[a] for a in names[:most]}
            if name in ("top_p", "all three", "min_p"): arms["all scores moved up by 40"] = 40.0; arms["all scores moved down by 40"] = -40.0
            plan[name] = (body, x, v, arms); some = range(blocks * (1 if most else 2) if name != "one token left" else 1)
            for g in some:
                s = dict(n=FAN, seed=STARTS[(g + len(plan)) % len(STARTS)] + 100 * len(plan) + 10000 * (g // len(STARTS)))
                jobs += [((name, g), arm, dict(body, **s)) for arm in ("a", "b")[:2 if arms else 1]] + [((name, g), arm, {**body, **(w if isinstance(w, dict) else board(i, v, shape, w)[0]), **s}) for arm, w in arms.items()]
                if g < max(3, blocks - 2): jobs.append(((name, g, "u"), "no seed", dict(body, n=FAN)))
        body, flat = board(*FLAT)
        for g in range(blocks):
            s = STARTS[g] + 300000; put = lambda arm, **k: jobs.append((("flat", g), arm, dict(body, **{**dict(n=FAN, seed=s), **k})))
            put("a"); put("b"); put("place", seed=s + FAN // 2)
            if g < 2: put("2^16", seed=s + 2 ** 16); put("2^31", seed=s + 2 ** 31); put("2^32", seed=s + 2 ** 32); jobs += [(("flat", g, "u"), arm, dict(body, n=FAN)) for arm in ("u", "v")]
        # one bias for answers of two tokens: the five scores are about equal on average over the first step and the steps after each token
        b2 = -(X[2][:5] + np.mean(X[4:], 0)) / 2; b2 = np.round(b2 - (b2.max() + b2.min()) / 2, 4); second = {str(t): float(b) for t, b in zip(five, b2)}
        for g in range(blocks + 2): jobs += [(("two", g, kind), kind, dict(v, prompt=prompts[2], max_tokens=2, n=FAN, allowed_token_ids=five, logit_bias=second, seed=STARTS[g] + 400000)) for kind, v in TWO.items()]
        quiet = [("top_p", s) for s in range(24)] + [("top_p of what min_p left", s) for s in range(24)]
        for name, s in quiet: jobs += [(("quiet", name, s), arm, dict(plan[name][0], seed=600000 + s)) for arm in ("a", "b")]
        # left out against written out, as in version 1, where a lost default shows at once: 200 allowed tokens (filters), 8 nearly equal tokens and greedy (penalties)
        real = [k for k in S.API if D[k] != S.API[k] and not (k == "top_k" and D[k] <= 0)]; left = []; T = S.HOT
        for e in ends:
            for k in [k for k in ("top_p", "top_k", "min_p") if k in real]:
                if k == "top_k": n = min(int(D[k]), 150); shape = steps((n, 0, 0), (200 - n, 1.5, 0))
                if k == "top_p": M = D[k] + .3 * (1 - D[k]); n = max(1, min(150, int(.7 * M / (M - D[k])))) if M > D[k] else 1; shape = steps((n, 0, 0), (200 - n, float(np.clip(T * math.log((200 - n) * M / (n * (1 - M))), .6, 40)), 0))      # the best n hold the share M, a little more than top_p
                if k == "min_p": shape = steps((20, 0, 0), (180, min(40.0, -T * math.log(D[k]) + .6), 0))
                one = dict(board(3, V(), shape)[0], temperature=T, endpoint=e, words=contents[3], **{k: D[k]}); some = [dict(n=1, seed=800000 + 101 * j) for j in range(128)] if e == "batch" else [dict(n=FAN, seed=STARTS[j] + 810000) for j in range(4 if k == "top_p" else 3)]
                left.append((e, k, len(some))); jobs += [(("left", e, k, j), arm, dict({a: b for a, b in one.items() if arm != "out" or a != k}, **s)) for j, s in enumerate(some) for arm in ("a", "b", "out")]
            pen = [k for k in S.PENALTIES if k in real]
            for j in range(45 if pen else 0):
                one = dict(board(2, V(), [r.uniform(-1.5, 1.5) for _ in range(8)])[0], temperature=0.0, max_tokens=8, endpoint=e, words=contents[2], **{k: D[k] for k in pen}); jobs += [(("left", e, "penalties", j), arm, {a: b for a, b in one.items() if a != arm}) for arm in ("a", "b", *pen)]
            if pen: left.append((e, "penalties", 45))
    text = [(w, i) for w in WAYS for i in range(sets)]
    for w, i in text:
        v, other = WAYS[w]; q = dict(prompt=prompts[3 + (i * 7 + len(w)) % (len(prompts) - 3)], max_tokens=LONG, seed=700000 + 31 * i + len(w)); jobs += [(("text", w, i), arm, dict(v, **q)) for arm in ("a", "b")] + [(("text", w, i), what, {**v, **q, **c}) for what, c in other.values()]
    alone = {(a, b) for a, b, *_ in jobs if a[-1] == "u" and a[1] != 0}                         # without a seed: block 0 beside seeded requests, the others only among themselves
    H = defaultdict(dict)

    def go(some):
        G = defaultdict(list); [G[j[0]].append(j) for j in some]; order = list(G.values()); r.shuffle(order); [r.shuffle(g) for g in order]; flat_ = [j for g in order for j in g]
        for (key, arm, _), y in zip(flat_, line.many([j[2] for j in flat_])): H[key][arm] = y
    go([j for j in jobs if (j[0], j[1]) not in alone]); go([j for j in jobs if (j[0], j[1]) in alone]); asked = len(jobs); kinds = defaultdict(list)
    for key, x in H.items(): [kinds[key[0], key[1] if key[0] in ("left", "text") else "", arm].append(y is None) for arm, y in x.items()]
    lost = sum(sum(v) for v in kinds.values() if not all(v))                                  # a kind that is always refused is not asked; its tests say so
    if X is not None: calm = [line.many([dict(plan[name][0], seed=600000 + s)], 1)[0] for name, s in quiet]
    # 2 pairs
    P = defaultdict(list); cut = lambda y, n=LONG: y[0][:n]
    for w, i in text:
        h = H["text", w, i]
        for what, _ in WAYS[w][1].values():
            if h["a"] and h["b"] and h.get(what): z = (cut(h["a"]), cut(h["b"]), cut(h[what])); P[what, "ordinary text", w].append(z)
            elif h["a"] and h["b"]: P[what, "ordinary text", w] += []
    if X is not None:
        for name, (_, _, _, arms) in plan.items():
            for g in range(blocks):
                h = H.get((name, g), {})
                for what in arms:
                    if h.get("a") and h.get("b") and h.get(what): P[what, "board", name] += list(zip(h["a"], h["b"], h[what]))
    if X is not None:
        every = defaultdict(list); tell = lambda z, name: R.append(majority(name, "pairs", z, 1 / 3)) if z else not_asked.append(f"{name}: refused")      # chance 1/3, as in version 1: once the default is filled in, the three are the same request
        for e, what, n in left:
            for k, arm in ([(k, k) for k in pen] if what == "penalties" else [(what, "out")]):
                z = [t for j in range(n) for h in [H["left", e, what, j]] if h["a"] and h["b"] and h[arm] for t in zip(h["a"], h["b"], h[arm])]; every[k] += z; tell(z, f"{k} left out, board: {e}")
        for k, z in every.items(): tell(z, f"{k} left out, board: all endpoints")
    whole = defaultdict(list); [whole[what, where].extend(z) for (what, where, _), z in P.items()]
    for (what, where, w), z in P.items():
        if z: R.append(majority(f"{what}, {where}: {w}", "pairs", z))
        else: not_asked.append(f"{what}, {where}: refused")
    R.extend(majority(f"{what}, {where}: all together", "pairs", z) for (what, where), z in whole.items() if z)
    if X is None: return R, asked, lost
    # 3 chances
    tally = lambda t, ys: (lambda c: [c[a] for a in t])(Counter(ys))
    for name, (body, x, v, arms) in plan.items():
        q = {}; t = body["allowed_token_ids"]
        for arm in ["a", *arms, "no seed", "no seed, beside others"]:
            u = arm.startswith("no seed"); ys = [y[0] for g in range(3 * blocks) if (g == 0) == arm.endswith("others") or not u for y in (H.get((name, g, "u") if u else (name, g), {}).get("no seed" if u else arm) or [])]; w = arms[arm] if isinstance(arms.get(arm), dict) else v
            if ys: p, note = counted(tally(t, ys), law(moved(x, room), w)); stray = len(ys) - sum(tally(t, ys)); test(f"chances, board {name}: {'as written' if arm == 'a' else arm}", "chances", 0.0 if stray else p, f"{stray} tokens outside the list" if stray else note)
    for kind, v in TWO.items():
        ys = [y for g in range(blocks + 2) for y in (H["two", g, kind].get(kind) or [])]; w = []; again = 0; lo = hi = 0.0
        for j, t in enumerate(five):
            some = [y[1] for y in ys if y[0] == t]
            if len(some) >= 10: q = law(moved(X[4 + j] + b2, 1.5 * room), v); p, note = counted(tally(five, some), q); w.append((p, f"after token {j + 1}, {note}")); again += sum(y == t for y in some); lo += len(some) * q[:, j].min(); hi += len(some) * q[:, j].max()
        if w: p, note = min(w); test(f"chances of the second token, {kind}", "chances", min(1.0, p * len(w)), note); n = sum(len([y for y in ys if y[0] == t]) for t in five); test(f"the second token repeats the first, {kind}", "draws", outside(n, again, max(0.0, lo / n - .02), min(1.0, hi / n + .02)), f"{again} of {n}, the law says {lo / n:.0%} to {hi / n:.0%}")
    # 4 draws
    q = law(moved(flat, room), FLAT[1]); same = (q ** 2).sum(1); lo, hi = same.min() * .95, same.max() * 1.05; F = lambda arm, G=range(blocks): [(H["flat", g], H["flat", g][arm]) for g in G if H["flat", g].get("a") and H["flat", g].get(arm)]
    def equal(name, z): k = sum(a == b for a, b in z); z and test(name, "draws", outside(len(z), k, lo, hi), f"{k} of {len(z)} are the same token, the law says {lo:.1%} to {hi:.1%}")
    ys = [h["a"] for h, _ in F("a")]
    for d in (1, 2, 32): equal(f"seeds {d} apart are other draws", [(y[i], y[i + d]) for y in ys for i in range(FAN - d) if i // d % 2 == 0])
    for d in ("2^16", "2^31", "2^32"): equal(f"seeds {d} apart are other draws", [z for h, y in F(d, range(2)) for z in zip(h["a"], y)])
    equal("no seed: other draws in every request", [z for g in range(2) if H["flat", g, "u"].get("u") and H["flat", g, "u"].get("v") for z in zip(H["flat", g, "u"]["u"], H["flat", g, "u"]["v"])]); equal("no seed: other draws within a request", [(y[i], y[i + 1]) for g in range(2) for y in [H["flat", g, "u"].get("u") or []] for i in range(0, len(y) - 1, 2)])
    z = [z for h, y in F("b") for z in zip(h["a"], y)]
    if z: k = sum(a != b for a, b in z); test("the same seed is the same draw", "draws", above(len(z), k, .2), f"{k} of {len(z)} differ; rounding may change up to 20%")
    # a request that loses its seed loses it for all its draws: 64 of 64 in one request are clear, but few among 320 or 3,000. Rounding moves some draws of many requests, never most of one: at most 31% of the draws of a request in 18,500 requests to clean servers, 45 of 53 checks on one whose scores move
    one = [(FAN, sum(a != b for a, b in zip(h["a"], y)), "a board of 16 equal tokens") for h, y in F("b")]
    for name, (_, _, _, arms) in plan.items():
        for g in range(blocks):
            h = H.get((name, g), {}); ways = [h[x] for x in ("a", "b", *arms) if h.get(x)]
            for i, y in enumerate(ways) if len(ways) > 2 else ():
                rest = ways[:i] + ways[i + 1:]; pos = [j for j in range(min(map(len, ways))) if all(x[j] == rest[0][j] for x in rest)]; one.append((len(pos), sum(y[j] != rest[0][j] for j in pos), f"board {name}"))
    if one: p, n, k, where = min((above(n, k, .5), n, k, w) for n, k, w in one); test("one request draws unlike the same request beside it", "draws", min(1.0, p * len(one)), f"{k} of {n} draws differ in one of {len(one)} requests, {where}; rounding may change up to half")
    z = [z for h, y in F("place") if h.get("b") for z in zip(h["a"][FAN // 2:], h["b"][FAN // 2:], y)]
    if z and sum(a == c for a, _, c in z) > 3 * hi * len(z): R.append(majority("the same seed at another place in a batch", "draws", z))
    elif z: not_asked.append("place in a batch: request i of a group does not take seed + i on this server, which the documentation does not promise")
    for name in dict.fromkeys(n for n, _ in quiet):
        z = [(h["a"][0], h["b"][0], c[0]) for (n, s), c in zip(quiet, calm) for h in [H["quiet", n, s]] if n == name and h["a"] and h["b"] and c]
        if z: R.append(majority(f"alone against beside others, board {name}", "draws", z))
    return R, asked + len(quiet), lost


def check(post, model, prompts, D, tokens=100000, room=100, seed=1, saved=None):
    t0 = time.time(); own = saved or {}; log = []; answers = []; lock = threading.Lock(); whole = S.Asker.many; Q = defaultdict(deque); back = deque(own.get("answers", [])); key = lambda path, b: json.dumps([path, b], sort_keys=True)
    for p, b, r in own.get("exchanges", []): Q[key(p, b)].append(r)

    def kept_post(path, b):
        if saved: q = Q[key(path, b)]; r = q[0] if len(q) == 1 else q.popleft()
        else:
            try: r = post(path, b)
            except S.Refused as x: r = dict(refused=str(x))
            except Exception as x: r = dict(failed=str(x)[:300])
            with lock: log.append((path, b, r))
        if set(r) == {"refused"}: raise S.Refused(r["refused"])
        if set(r) == {"failed"}: raise RuntimeError(r["failed"])
        return r

    def many(self, jobs): x = back.popleft() if saved else whole(self, jobs); answers.append(x); return x
    S.Asker.many = many
    try: one = S.check(kept_post, model, prompts, D, int(tokens * SHARE), room, seed)
    finally: S.Asker.many = whole
    chat = lambda s: kept_post("/tokenize", dict(model=model, messages=[dict(role="user", content=s)], chat_template_kwargs=dict(enable_thinking=False)))["tokens"]; r = random.Random(seed); some = [prompts[(i * 13 + 5) % len(prompts)] for i in range(48)]
    C = [S.STORY + some[0], " ".join(some[1:4]), "Here is a list of questions. " + " ".join(some[4:16])] + [S.STORY + s for s in some[16:]]; P = [chat(c) for c in C]; words = sorted(set(kept_post("/tokenize", dict(model=model, prompt=" ".join(prompts[:160]), add_special_tokens=False))["tokens"]))
    line = Line(post, model, room, own.get("lines")); skipped = []; R, asked, lost = boards(line, words, P, C, {k: D.get(k, v) for k, v in S.API.items()}, [e for e in ("completions", "chat", "batch") if not any(n.startswith(e + ": ") and "times)" not in n for n in one["not_asked"])], tokens / 100000, seed, skipped)
    tests = [dict(test=z["test"], family="version 1", p=z["p"], note=f"the odd one in {z['odd']} of {z['differ']} sets that differ, {z['sets']} asked") for z in one["tests"]] + R; first = len(one["tests"]); [z.update(p=min(1.0, z["p"] * 2 * (first if z["family"] == "version 1" else len(R)))) for z in tests]      # corrected for the number of tests: half of the risk for version 1, half for the rest
    bar = LEVEL; tests.sort(key=lambda z: z["p"]); bad = [z for z in tests if z["p"] <= bar]; out = [z for z in one["lists"] if z[3]]
    fam = {f: any(z["family"] == f for z in bad) or f == "version 1" and bool(out) for f in ("version 1", "pairs", "chances", "draws")}; done = {f: any(z["family"] == f for z in tests) for f in fam}
    x = dict(accused=bool(bad or out), measured=one["measured"] and done["pairs"] and lost <= .1 * asked, names=[f"{z['test']}" for z in bad] + [f"{e}, {w}, a token outside allowed_token_ids" for e, w, _, _ in out], families=fam, measured_families=done, tests=tests, bar=bar, lists=one["lists"], tokens=one["tokens"] + line.tokens, seconds=round(time.time() - t0, 1), missing=one["missing"], lost=lost,
             not_asked=one["not_asked"] + skipped + [f"{k} ({n} times)" for k, n in line.refused.most_common(5)], version1=dict(accused=one["accused"], tokens=one["tokens"], seconds=one["seconds"], twins=one["twins"], twins_differ=one["twins_differ"]))
    return x, dict(defaults=D, tokens=tokens, room=room, seed=seed, model=model, answers=answers, exchanges=log, lines=line.log)


def lines(x):
    """The short form of a report."""
    named = [z for z in x["tests"] if z["p"] <= x["bar"]]; f = "; ".join(f"{k}: {'ACCUSED' if v else 'not accused' if x['measured_families'][k] else 'not measured'}" for k, v in x["families"].items())
    L = [f"{'NOT MEASURED' if not x['measured'] else 'ACCUSED' if x['accused'] else 'not accused'}; {x['tokens']:,} tokens, {x['seconds']:.0f} s, {len(x['tests'])} tests", f"  {f}"] + [f"  {'names' if named else 'nearest'}: {z['test']}: {z['note']}, corrected p {z['p']:.1g}" for z in named[:14] or x["tests"][:3]]
    return L + [f"  names: {e}, {w}: {k} of {n} tokens are not in allowed_token_ids" for e, w, n, k in x["lists"] if k] + [f"  not asked: {k}" for k in x["not_asked"]]


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--url", default="http://127.0.0.1:8000"); a.add_argument("--defaults", required=True); a.add_argument("--tokens", type=int, default=100000); a.add_argument("--at-once", type=int, default=100); a.add_argument("--out"); a = a.parse_args()
    post = S.http(a.url); prompts = [x.strip() for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../kit/prompts.txt"), encoding="utf-8") if x.strip()]
    x, _ = check(post, post("/v1/models", None)["data"][0]["id"], prompts, json.loads(a.defaults), a.tokens, a.at_once); print("\n".join(lines(x)))
    if a.out: json.dump(x, open(a.out, "w"), indent=1)
    sys.exit(2 if not x["measured"] else int(x["accused"]))
