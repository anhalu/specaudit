#!/usr/bin/env python3
"""Does every request of a running vLLM server get the sampling values it asked for, on the whole way from the request to the token?

    python3 pathcheck.py --url http://127.0.0.1:8000 [--defaults defaults.json] [--at-once 8] [--out folder]

answercheck.py tests the filters. This program tests the way to them: who sets a value (the request, or the server's default when it is left out), through which endpoint, for which value,
and beside which other requests. A plan covers every legal pair of these choices, and some triples (see goals()). Each answer is judged from its own rows: next to each token the server returns the 20 best log-probabilities
of that step, before bias, penalties and temperature, so the declared values say which tokens could come, and how often.

--defaults: the server's default sampling values as JSON, such as {"temperature": 0.6, "top_k": 20}; {} for a server started with --generation-config vllm. Without it: generation_config.json of the model, if
its folder can be read here. Only the Python standard library is used. Exit code: 0 nothing wrong, 1 something is wrong, 2 the check did not run.

A right server is accused at most about once in 1,000 runs:
- a forbidden token, or a greedy token that is not the best one after bias and penalties: never, up to rounding (rows beside a cut, or with equal scores at a cut, are not judged; the row alone decides that);
- sampled answers: three evidences, each a number that a right server pushes above x with a chance of at most 1 / x, whatever the number of tokens. Half of the weight: how much better other values explain the tokens of the group. A quarter each: whether the
  tokens come as often as their chances say at every place among the allowed ones (goodness of fit; no other value is needed), over all answers of the group, and in one answer alone. A group is accused when the weighted mean is at least 100,000 and at
  least 1,000 times the number of groups; above 10 it is undecided and asked again, up to three times in all, and the evidences are multiplied. So all groups together accuse a right server at most once in 1,000 runs;
- an allowed token that never comes: only when that has a chance below 1 in 10 million, divided by the number of groups.
Each accused group is asked once more with fresh requests; the report gives both results, and the first one stays.
One assumption: the repetition penalty works on scores before normalization, which no row shows. Their size is measured on this server (see scale()), with a factor of 3 on both sides, and 3 rows must agree."""
import argparse, gzip, json, math, multiprocessing, os, random, sys, time, urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import accumulate, combinations, product
from operator import add as plus
H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0)
from answercheck import FACTORS, POWERS, SHOWN, SPOTS, SURE, VOCABULARY, Refused, Server, kept, number      # the filters are read exactly as answercheck.py reads them

API = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)      # what vLLM applies when neither the request nor the server sets a value
PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty"); LISTS = ("allowed_token_ids", "bad_words", "logit_bias", "min_tokens", "thinking_token_budget")
NOTHING = dict(allowed=None, bad=(), bias={}, min_tokens=0, budget=None)        # the same for the lists, as the judge reads them
IGNORED = dict(allowed="allowed_token_ids was ignored", bad="bad_words was ignored", bias="logit_bias was ignored", min_tokens="min_tokens was ignored", budget="thinking_token_budget was ignored")
ENDPOINTS = dict(completions="/v1/completions", chat="/v1/chat/completions", batch="/v1/chat/completions/batch", responses="/v1/responses")
WHO = dict(request="set by the request, which also sends every other value", default="left out, so the server's default holds", differs="set by the request to another value than the server's default, all others left out", off="switched off by the request, against the server's default")
NEAR = dict(alone="alone (only requests with the same values)", early="beside requests with other values that started earlier and end later", end="beside requests with other values that started earlier and end first", late="beside requests with other values that join later")
STRONG = dict(temperature=0.4, top_p=0.6, top_k=4, min_p=0.15, presence_penalty=1.2, frequency_penalty=0.7, repetition_penalty=1.3)
OTHER = dict(temperature=1.3, top_p=0.4, top_k=7, min_p=0.3, presence_penalty=0.8, frequency_penalty=1.1, repetition_penalty=1.5)
THIRD = dict(temperature=0.8, top_p=0.75, top_k=2, min_p=0.07, presence_penalty=1.8, frequency_penalty=1.6, repetition_penalty=1.2)
TOL = 1e-3; LEAK = 1e-3; NEVER = math.log(1e7); FACTOR = 3; AGREE = 3; N = dict(sampled=12, greedy=6); FEW = dict(sampled=8, greedy=4); LENGTH = dict(sampled=90, greedy=60); BUDGET = 16; SLACK = 32; MIN = 30; ONCE = 100
LOGS = [math.log(f) for f in FACTORS]; LESS = [f - 1 for f in FACTORS]; NONE = [0.0] * len(FACTORS); PLACES = len(SPOTS) * len(FACTORS) + len(POWERS); WEIGHTS = (0.5, 0.25, 0.25)      # of the evidence: other values; places, all answers of a group together; places, one answer alone
BAR = 1e5; DOUBT = 10; ROUNDS = 3; REPEATED = 24      # accused above BAR to 1; asked again above DOUBT to 1, at most ROUNDS times in all; at most REPEATED accused groups are repeated


# ---------------------------------------------------------------- the rule for one step

def after(t, x, p, seen, prompt, c):
    """The score of a token after bias and penalties, in the order of vLLM. c: score minus log-probability in this step; only the repetition penalty needs it."""
    x += p["bias"].get(t, 0.0); n = seen.get(t, 0); r = p["repetition_penalty"]
    if r != 1 and (n or t in prompt): z = x + c; x = (z / r if z > 0 else z * r) - c
    return x - (p["presence_penalty"] + p["frequency_penalty"] * n if n else 0.0)


def shown(step, cut):
    """The best tokens of a row, best first; the same list whichever token came back. Chat, batch chat and Responses give 20 places with the returned token among them, so there only the best 19 are sure."""
    token, own, top = step; row = dict(map(tuple, top)); row[token] = own
    if len(row) > SHOWN: del row[token]                                         # 21 entries: the returned token is not one of the best 20, even if its score equals the last of them
    return sorted(row.items(), key=lambda x: (-x[1], x[0]))[:SHOWN - cut]


def law(S, p, seen, prompt, barred, c, memo=None):
    """Which tokens may come, and their weights: dict(order, w, sure, maybe, open, out, known, low, high, total, unseen), or None if the row cannot tell. open: tokens we do not see may also come;
    known: how often one of them comes is bounded well (the whole weight of the row is known, or top_k leaves them few places), so that this is one more outcome that can be judged.
    A shown token whose score fell below the last score of the row is counted with the tokens we do not see, because one of those may now be better."""
    memo = {} if memo is None else memo; key = None if not memo.get("on") else (p["presence_penalty"], p["frequency_penalty"], p["repetition_penalty"], id(p["bias"]), id(p["allowed"]), id(p["bad"]), p["min_tokens"], c)      # explanations that differ only in the filters share this part
    if key is None or key not in memo:
        names = {t for t, _ in S}; raised = any(b > 0 and t not in names for t, b in p["bias"].items())      # a token we do not see was raised: the row cannot tell
        memo[key] = None if raised else (max(0.0, 1 - sum(math.exp(x) for _, x in S)) + 2e-6, sorted(((after(t, x, p, seen, prompt, c), t) for t, x in S if not barred(t)), key=lambda x: (-x[0], x[1])))
    if memo[key] is None: return None
    hidden, A = memo[key]; T = p["temperature"] or 0.02; L = S[-1][1]
    changed = len(A) < len(S) or any(p[n] != API[n] for n in PENALTIES) or bool(p["bias"]); filters = p["top_p"] < 1 or p["top_k"] or p["min_p"]
    if changed and T == 1: T = 1 - 1e-9                                         # the weight of the whole row is no longer known exactly; kept() must not use it
    if changed and filters: hidden += sum(math.exp(x) for x, _ in A if x < L); A = [a for a in A if a[0] >= L]
    if not A: return None
    lp = [x for x, _ in A]; best = lp[0]; n = len(A); w = [math.exp((x - best) / T) for x in lp]; upto = [0.0, *accumulate(w)]
    unseen = hidden * math.exp(L * (1 / T - 1) - best / T) if T <= 1 else VOCABULARY ** (1 - 1 / T) * hidden ** (1 / T) * math.exp(-best / T)
    sure = maybe = by_min_p = before = n; is_open = True
    if filters:
        first = list(range(n)); last = list(range(n))
        for i in range(1, n):
            if lp[i - 1] - lp[i] < 1e-6: first[i] = first[i - 1]
        for i in range(n - 2, -1, -1):
            if first[i + 1] == first[i]: last[i] = last[i + 1]
        sure, maybe, more, worse, by_min_p, before = kept(dict(p, temperature=T), "vllm", lp, first, last, w, upto, unseen); is_open = more or worse
    exact = p["temperature"] == 1 and not changed and not filters; beyond = unseen * is_open      # the most that tokens outside the row can weigh
    if is_open and p["top_k"] > n: beyond = min(beyond, (p["top_k"] - n) * math.exp((L - best) / T))      # only so many places are left for them
    return dict(order=[t for _, t in A], w=w, lp=lp, upto=upto, by_min_p=by_min_p, before=before, sure=sure, maybe=maybe, open=is_open, out=beyond, known=exact or not is_open or p["top_k"] > n, low=upto[n] + unseen if exact else upto[sure], high=upto[maybe] + beyond, total=upto[n] + unseen, unseen=unseen)


def declared_law(S, p, seen, prompt, barred, scale):
    """The laws under the declared values: one, or one for each size of the scores that the repetition penalty may have met. None if they differ in which tokens stay."""
    if p["repetition_penalty"] == 1 or not any(t in seen or t in prompt for t, _ in S): x = law(S, p, seen, prompt, barred, 0.0); return [x] if x else None
    X = [law(S, p, seen, prompt, barred, s - S[0][1]) for s in (scale[0], math.sqrt(scale[0] * scale[1]), scale[1])]
    if None in X: return None
    return X if len({(frozenset(x["order"][:x["maybe"]]), frozenset(x["order"][:x["sure"]]), x["open"], x["known"]) for x in X}) == 1 else None


def too_often(outside, v, f):
    """Evidence that tokens outside the row come more often than the declared values allow: their share is at most b, and the other explanation gives them f times these odds. It shows a top_k above 20 that is not applied, which no single row can show."""
    b = v["out"] / (v["low"] + v["out"]); q = f * b / (1 - b + f * b); return (math.log(q / b) if outside else math.log((1 - q) / (1 - b))) if b > 0 else 0.0      # a right server gains nothing on average for any share up to b


def places(token, V, p, old, was):
    """Goodness of fit, without any other value: the places and powers of answercheck.py (SPOTS, FACTORS, POWERS). Each says that the tokens at one place among the allowed ones (the second best, the last one, those with an odd number, ...)
    come f times as often as they should; or that every chance is raised to a power, which is the test of the mean log-chance. Returns for each the log of f(token) / (mean of f under the declared chances).
    On a right server that ratio has the mean 1 in every step, whatever came before, so its product over the steps exceeds x with a chance of at most 1 / x: no normal approximation is needed.
    V: the declared law, for each size of the scores. If the row leaves it open which tokens stay, or which size holds, each of these is tried and the lowest ratio counts."""
    low = None; number_ = [t if isinstance(t, int) else -1 for t in V[0]["order"]]
    for v in V:
        order, w, lp, upto = v["order"], v["w"], v["lp"], v["upto"]; j = order.index(token)
        num = number_ if v is V[0] else [t if isinstance(t, int) else -1 for t in order]
        for c in range(max(v["sure"], j + 1), v["maybe"] + 1):
            Z = upto[c]; out = []
            if c > 1:
                R = range(c); tie = [i + 1 < len(lp) and lp[i] - lp[i + 1] < 1e-6 for i in R]; before = [i > 0 and tie[i - 1] for i in R]; end = [c - 1] if not v["open"] and not tie[-1] else []
                by = "top_p" if p["top_p"] < 1 and v["before"] > c else "min_p" if p["min_p"] and v["by_min_p"] == c else "top_k"
                X = [R[:1], R[1:2], R[2:3], R[3:7], R[7:], *(end if by == n else () for n in ("top_p", "min_p", "top_k")), R[-2:-1] if c > 2 else (), *([i for i in R if 1 - upto[i] / Z <= x] for x in (0.02, 0.1, 0.3)), [i for i in R if upto[i + 1] / Z <= 0.5],
                     [i for i in R if tie[i] and not before[i] and i < c - 1], [i for i in R if before[i] and not (tie[i] and i < c - 1)], *([i for i in R if num[i] >= x] for x in (32768, 65536, 131072)), [i for i in R if num[i] > 0 and num[i] % 2], [i for i in R if order[i] in old], [i for i in R if order[i] == was]]
                for x in X:
                    if not x or len(x) == c: out += NONE; continue
                    m = sum(w[i] for i in x) / Z; own = LOGS if j in x else NONE; out += [a - math.log1p(m * f) for a, f in zip(own, LESS)]
                lq = [math.log(max(x / Z, 1e-300)) for x in w[:c]]
                for g in POWERS: out.append((g - 1) * lq[j] - math.log(sum(math.exp(max(g * x, -700)) for x in lq)))
            else: out = [0.0] * PLACES
            low = out if low is None else list(map(min, low, out))
    return low or [0.0] * PLACES


def in_words(i):
    """A place of places(), in words."""
    k = i // len(FACTORS)
    if k >= len(SPOTS): g = POWERS[i - len(SPOTS) * len(FACTORS)]; return f"the likely tokens come too {'rarely' if g < 1 else 'often'}"
    return f"{SPOTS[k][0]} about {FACTORS[i % len(FACTORS)]:g} times as often as {'it' if SPOTS[k][0].endswith('comes') else 'they'} should{SPOTS[k][1]}"


def chance(token, u, K, given):
    """The chance of a token under another explanation u, on the same outcomes as the declared law: one of the tokens K or any other token (None); or, if `given`, one of K given that it is one of K."""
    if token is None: return (1 - LEAK) * u["out"] / u["high"] + LEAK * u["unseen"] / u["total"] + 1e-12
    w = dict(zip(u["order"], u["w"])); keep = dict(zip(u["order"][:u["maybe"]], u["w"])); plain = w.get(token, 0.0) / (max(sum(w.get(t, 0.0) for t in K), 1e-300) if given else u["total"]); Z = sum(keep.get(t, 0.0) for t in K) if given else u["high"]
    return (1 - LEAK) * (keep.get(token, 0.0) / Z if Z > 0 else plain) + LEAK * plain + 1e-12


def behind(step, S, p, seen, prompt, barred, scale):
    """Greedy: (how far the returned token stays behind the best shown one after bias and penalties, that token), for the size of the scores that suits the server best."""
    token, own, _ = step; rows = [(t, x) for t, x in S if t != token and not barred(t)]
    if not rows: return 0.0, None
    def gap(c): x, t = max((after(t, x, p, seen, prompt, c), str(t)) for t, x in rows); return x - after(token, own, p, seen, prompt, c), t
    if p["repetition_penalty"] == 1: return gap(0.0)
    a, b = scale[0] - S[0][1], scale[1] - S[0][1]                               # the gap is convex in c
    for _ in range(40):
        x, y = a + (b - a) / 3, b - (b - a) / 3
        if gap(x)[0] < gap(y)[0]: b = y
        else: a = x
    return gap((a + b) / 2)


def bans(p, out, prompt_end):
    """For the next token: (which tokens are barred, True if this step cannot be judged). out: the tokens so far."""
    i = len(out); bad = set(); skip = i < p["min_tokens"] and not p.get("all_ends")
    for words in p["bad"]:
        k = len(words) - 1
        if k > i: continue
        if k == 0 or tuple(out[i - k:]) == tuple(words[:-1]): bad.add(words[-1])
    ends = p.get("ends", ()) if i < p["min_tokens"] else (); allowed = p["allowed"]
    return (lambda t: t in bad or t in ends or allowed is not None and t not in allowed), skip


def examine(answer, p, U, scale, greedy):
    """One answer against the declared values p and the other explanations U. Sums that add up over answers."""
    steps, prompt, cut, finish = answer["steps"], frozenset(answer["prompt"]), answer["cut"], answer["finish"]; seen = Counter(); out = []; m = len(U)
    R = dict(rows=len(steps), used=0, bad=[], weak=[], logs=[0.0] * m, names=[0.0] * m, against=[0] * m, tells=0, due=Counter(), came=Counter(), fit=[0.0] * PLACES, each=[]); think = None; plain = {**p, **{n: API[n] for n in PENALTIES}, "bias": {}}; needs = any(p[n] != API[n] for n in PENALTIES)
    note = lambda i, step, why, weak=False, name="": R["weak" if weak else "bad"].append(dict(name=name, id=answer["id"], step=i, token=step[0], why=why, row=step[2][:SHOWN + 1]))
    for i, step in enumerate(steps):
        token, own, top = step; S = shown(step, cut); names = [t for t, _ in S]; barred, skip = bans(p, out, prompt); odd = lambda t: isinstance(t, str) and not t.isascii()
        if p["budget"] is not None:                                             # thinking: counted from the last start mark
            a, b = p["think"]
            if a in out and b not in out: think = len(out) - out.index(a) - 1; skip = skip or think >= p["budget"]
            if a in out and b not in out and think >= p["budget"] + SLACK: note(i, step, f"{think} tokens of thinking without an end, but thinking_token_budget is {p['budget']}", name="thinking_token_budget was ignored, or is larger"); break
        if len({t for t, _ in top}) < len(top) or needs and any(odd(t) and t in seen for t in names): skip = True      # Responses names tokens by their text: two with the same text cannot be told apart
        elif barred(token): note(i, step, "this token is forbidden: " + ("it is not in allowed_token_ids" if p["allowed"] is not None and token not in p["allowed"] else f"it ends the answer after {i} tokens, but min_tokens is {p['min_tokens']}" if token in p.get("ends", ()) and i < p["min_tokens"] else "it completes one of the bad_words"), name="allowed_token_ids was ignored, at least in part" if p["allowed"] is not None and token not in p["allowed"] else "min_tokens was ignored, or is smaller" if token in p.get("ends", ()) and i < p["min_tokens"] else "bad_words was ignored, at least in part")
        elif not skip and greedy:
            far, best = behind(step, S, p, seen, prompt, barred, scale); R["used"] += 1; R["tells"] += behind(step, S, plain, seen, prompt, lambda t: False, scale)[0] > TOL
            if far > TOL: note(i, step, f"greedy, but after bias and penalties token {best} scores {far:.3g} more", p["repetition_penalty"] != 1)
            for j, (_, u) in enumerate(U):
                if u["temperature"] == 0: no = bans(u, out, prompt)[0]; R["against"][j] += no(token) or behind(step, S, u, seen, prompt, no, scale)[0] > TOL
                else: x = law(S, u, seen, prompt, bans(u, out, prompt)[0], scale[2] - S[0][1]); R["against"][j] += bool(x) and token not in x["order"][:x["maybe"]] and (token in names or not x["open"])
        elif not skip:
            V = declared_law(S, p, seen, prompt, barred, scale)
            if V:
                v = V[0]; K = v["order"][:v["maybe"]]; rep = len(V) > 1
                if token not in K and (token in v["order"] or not v["open"]):
                    better = sum(x > own + 1e-6 for _, x in S); note(i, step, f"this token cannot come with the declared values: {better} tokens are better, and {', '.join(f'{n} is {number(p[n])}' for n in API if p[n] != API[n])}", rep)
                    for j, (_, u) in enumerate(U):                              # only to name what the server applied
                        x = law(S, u, seen, prompt, bans(u, out, prompt)[0], scale[2] - S[0][1]); R["names"][j] += math.log(max(chance(token if token in names else None, x, x["order"], False), 1e-6)) if x else -7
                elif sum(v["w"][:v["maybe"]]) <= v["low"] * 1.01:              # at most 1% of doubt about which shown tokens stay
                    R["used"] += 1
                    if token in K or v["known"]:                                # else a token outside the row: it says nothing here
                        mine = max(min((x["w"][x["order"].index(token)] if token in K else x["out"]) / x["low"], 1.0) for x in V); one = token if token in K else None
                        memo = dict(on=True); mark = {}                         # barred tokens depend only on the lists
                        for j, (_, u) in enumerate(U):
                            if "often" in u:
                                if v["known"]: R["logs"][j] += too_often(one is None, v, u["often"])
                                continue
                            k = id(u["allowed"]), id(u["bad"]), u["min_tokens"]
                            if k not in mark: mark[k] = bans(u, out, prompt)[0]
                            x = law(S, u, seen, prompt, mark[k], scale[2] - S[0][1], memo)
                            if x: R["logs"][j] += math.log(chance(one, x, K, not v["known"]) / mine)
                    if U and token in K: R["fit"] = list(map(plus, R["fit"], places(token, V, p, seen, out[-1] if out else None)))
                    if not rep:
                        for j in range(v["sure"]):
                            q = -math.log(max(1 - v["w"][j] / v["high"], 1e-12)); t = v["order"][j]
                            for key in [t] + ["the least likely allowed token"] * (j == v["maybe"] - 1 and not v["open"] and j > 0) + ["any token already in the answer"] * (t in seen): R["due"][key] += q; R["came"][key] += t == token
        out.append(token); seen[token] += 1
    if p["min_tokens"] and finish == "stop" and len(steps) < p["min_tokens"]: note(len(steps) - 1, steps[-1] if steps else ["", 0, []], f"the answer ended by itself after {len(steps)} tokens, but min_tokens is {p['min_tokens']}", name="min_tokens was ignored, or is smaller")
    if not greedy: i = max(range(PLACES), key=R["fit"].__getitem__); R["each"] = [(mean_e(R["fit"]), i, answer["id"])]
    if p["budget"] is not None: R["tells"] += think is not None and think >= p["budget"]
    return R


def rivals(p, D, others):
    """The other explanations of the answers of a group: [(in words, values)]. The engine's own default, the server's default, values of other requests in the plan, nearby values, and lists that are ignored."""
    out = []; have = [p]; fix = lambda q: {**q, "all_ends": p.get("all_ends"), "ends": p.get("ends", ()), "think": p.get("think")}

    def put(text, **new):
        q = fix({**p, **new})
        if not any(all(q[k] == h[k] for k in (*API, *NOTHING)) for h in have): have.append(q); out.append((text, q))
    for n in NOTHING: put(IGNORED[n], **{n: NOTHING[n]})
    for n in API: put(f"{n} {number(D[n])} (the server's default)", **{n: D[n]}); put(f"{n} {number(API[n])} (the engine's own default)", **{n: API[n]})
    put("the server's defaults for all values", **D); put("the engine's own defaults for all values", **API); put("no penalty", **{n: API[n] for n in PENALTIES})
    if p["temperature"]: put("almost greedy", temperature=0.05); put("penalties and bias applied after the temperature", bias={t: b * p["temperature"] for t, b in p["bias"].items()}, **{n: p[n] * p["temperature"] for n in PENALTIES[:2]})
    for q in others:
        put("all values of another request", **{k: q[k] for k in (*API, *NOTHING)})
        for n in API: put(f"{n} {number(q[n])} (sent by another request)", **{n: q[n]})
        for n in ("allowed", "bad", "bias"): put({"allowed": "allowed_token_ids", "bad": "bad_words", "bias": "logit_bias"}[n] + " of another request", **{n: q[n]})
    for n, f in product(("temperature", "top_p", "min_p", *PENALTIES[:2]), (0.5, 0.8, 0.93, 1.07, 1.25, 2)): put(f"{n} {number(p[n] * f)} (nearby)", **{n: min(p[n] * f, 1.0) if n == "top_p" else p[n] * f})
    if p["top_k"] >= SHOWN: out += [(f"top_k was ignored, or is larger than {p['top_k']}", {**p, "often": f}) for f in (1.5, 2.5, 5)]
    if p["repetition_penalty"] != 1:
        for f in (0.5, 0.75, 1.5): put(f"repetition_penalty {number(1 + (p['repetition_penalty'] - 1) * f)} (nearby)", repetition_penalty=1 + (p["repetition_penalty"] - 1) * f)
    if p["top_k"]:
        for e in (-2, -1, 1, 2): put(f"top_k {max(p['top_k'] + e, 1)} (nearby)", top_k=max(p["top_k"] + e, 1))
    return out


# ---------------------------------------------------------------- the plan

def legal(c, D, budget, closed=()):
    """Can this combination be asked, and would the answer tell anything? closed: the pairs (endpoint, value) that this server refuses."""
    e, who, value, near, mode = c; own = value in API
    if (e, value) in closed and who != "default": return False
    if e == "responses" and value in ("allowed_token_ids", "bad_words", "min_tokens"): return False      # Responses has no such field; batch chat takes the fields of chat
    if not own and who in ("default", "off"): return False                      # the server has no defaults for these
    if value == "thinking_token_budget" and not budget: return False
    if who == "off" and (D is None or value != "temperature" and D[value] == API[value]): return False
    if D is None and who in ("default", "differs"): return False
    if value in ("temperature", "top_p", "top_k", "min_p"): return mode == ("greedy" if (value, who) == ("temperature", "off") else "sampled")
    return True


def goals(c, D):
    """What a combination covers: every pair of its choices; and because a value that is left out at its neutral default shows little, also each value set by the request at each endpoint and beside each kind of
    neighbours, and each default of the server left out at each endpoint."""
    e, who, value, near, mode = c; out = {((i, c[i]), (j, c[j])) for i, j in combinations(range(len(c)), 2)}
    if who in ("request", "differs"): out |= {("set", e, value), ("set", value, near)}
    if who == "default" and D[value] != API[value]: out.add(("left out", e, value))
    return out


def pairwise(D, budget, endpoints=tuple(ENDPOINTS), closed=(), seed=1):
    """Combinations (endpoint, who, value, neighbours, greedy or sampled) that cover every goal which some legal combination has. Greedy choice with a fixed seed."""
    every = [c for c in product(endpoints, WHO, (*API, *LISTS), NEAR, ("sampled", "greedy")) if legal(c, D, budget, closed)]; random.Random(seed).shuffle(every); P = [goals(c, D) for c in every]; todo = set().union(*P); plan = []
    while todo: i = max(range(len(every)), key=lambda i: len(P[i] & todo)); plan.append(every[i]); todo -= P[i]
    return plan


def differs(n, D):
    """A value far from the server's default and from the value that `request` uses."""
    return next((v for v in (OTHER[n], THIRD[n]) if abs(v - D[n]) > 0.25 * abs(v - (n == "repetition_penalty"))), THIRD[n])


def fill(c, D, picks, known, few=False):
    """Turn a combination into what is sent and what must therefore hold."""
    e, who, value, near, mode = c; neutral = {n: (-1 if n == "top_k" else v) for n, v in API.items() if n != value}; sent = {} if who == "differs" else dict(neutral)
    if mode == "greedy": sent["temperature"] = 0
    if value in API and who != "default": sent[value] = STRONG[value] if who == "request" else differs(value, D) if who == "differs" else 0 if value == "temperature" else API[value]
    if value in LISTS: sent[value] = picks[value + ("_greedy" if value == "logit_bias" and mode == "greedy" else "")]
    if mode == "sampled" and who == "request" and value not in ("temperature", "top_p", "top_k", "min_p"): sent["temperature"] = 0.5      # not 1, so that the order of penalties and temperature shows
    if value == "top_k" and who == "default" and D["top_k"] > SHOWN: sent["temperature"] = 1.5      # a row shows only 20 tokens; when it is hot, tokens outside the row come far more often without this top_k
    return dict(endpoint=e, who=who, value=value, near=near, mode=mode, sent=sent, p=holds(sent, D, picks, known), n=FEW[mode] if few else N[mode], length=BUDGET + SLACK + 12 if value == "thinking_token_budget" else MIN + 20 if value == "min_tokens" else LENGTH[mode])


def holds(sent, D, picks, known):
    """The values that must hold for a request: what was sent, else the server's default, else the engine's own."""
    p = {**NOTHING, **known, **(D or API), **{n: v for n, v in sent.items() if n in API}}; p["top_k"] = max(p["top_k"], 0)
    if p["temperature"] == 0: p.update(top_p=1.0, top_k=0, min_p=0.0)           # greedy: vLLM drops the filters
    if "allowed_token_ids" in sent: p["allowed"] = frozenset(sent["allowed_token_ids"])
    if "bad_words" in sent: p["bad"] = tuple(tuple(x) for x in picks["bad_words_tokens"])
    if "logit_bias" in sent: p["bias"] = {int(t): b for t, b in sent["logit_bias"].items()}
    if "min_tokens" in sent: p["min_tokens"] = sent["min_tokens"]
    if "thinking_token_budget" in sent: p["budget"] = sent["thinking_token_budget"]
    return p


def neighbours(picks, D, known):
    """The requests with other values that run beside the plan. They send everything, and are judged too."""
    full = {n: (-1 if n == "top_k" else v) for n, v in API.items()}
    rows = [("completions", dict(temperature=0, repetition_penalty=1.4)), ("chat", dict(temperature=0.3, top_k=3)), ("completions", dict(temperature=1.5, min_p=0.25)), ("chat", dict(presence_penalty=1.5, frequency_penalty=0.9)),
            ("completions", dict(allowed_token_ids=picks["allowed_token_ids"][::2])), ("completions", dict(seed=7)), ("chat", dict(top_p=0.5, logit_bias=picks["logit_bias"])), ("completions", dict(temperature=0, bad_words=picks["bad_words"]))]
    return [dict(endpoint=e, who="request", value=" and ".join(new), near="-", mode="greedy" if new.get("temperature") == 0 else "sampled", sent={**full, **new}, p=holds({**full, **new}, D, picks, known), n=5, length=70) for e, new in rows]


# ---------------------------------------------------------------- the server

class Client(Server):
    """The server over HTTP."""

    def play(self, jobs):
        """jobs: [(seconds until it starts, path, body)]. Answers in the same order; an exception stands for a refused request."""
        t0 = time.time()

        def one(job):
            time.sleep(max(0.0, t0 + job[0] - time.time()))
            try: return self.post(job[1], job[2])
            except Exception as e: return e
        if not jobs: return []
        with ThreadPoolExecutor(len(jobs)) as pool: return list(pool.map(one, jobs))

    def model_files(self):
        """generation_config.json of the model, if the server names a folder that can be read here."""
        root = self.get("/v1/models")["data"][0].get("root") or ""
        try: return json.load(open(os.path.join(root, "generation_config.json"), encoding="utf-8"))
        except OSError: return None


class Asker:
    """Builds the requests, sends them in waves, reads the answers."""

    def __init__(self, server, prompts):
        self.s = server; self.prompts = prompts; self.count = 0; self.ids = {}; self.text = {}; self.tick = 0.02; self.log = []; self.room = 10 * ONCE; self.turn = 0; self.extra = []

    def words(self, i, short=False): return [dict(role="user", content="Answer with the single word yes." if short else "Write a very strange short story around this, with unusual words: " + self.prompts[i % len(self.prompts)])]

    def prompt_ids(self, i, short=False, think=False):
        key = (i if not short else 0, short, think)
        if key not in self.ids: self.ids[key] = self.s.post("/tokenize", dict(model=self.s.model, messages=self.words(i, short), chat_template_kwargs=dict(enable_thinking=think)))["tokens"]
        return self.ids[key]

    def names(self, ids):
        """The text of single tokens; Responses names tokens by text."""
        for t in ids:
            if t not in self.text: self.text[t] = self.s.post("/detokenize", dict(model=self.s.model, tokens=[t]))["prompt"]
        return {t: self.text[t] for t in ids}

    def build(self, c, start, stagger):
        """The requests of one group: [(job, [what each answer needs])]. stagger: seconds between two starts."""
        out = []; short = c["value"] == "min_tokens"; think = c["value"] == "thinking_token_budget"; size = 4 if c["endpoint"] == "batch" else 1; e = c["endpoint"]
        for k in range(0, c["n"], size):
            self.count += 1; name = f"path-{self.count:05d}"; which = [self.count * 7 + j for j in range(size)]; length = c["length"] if short or think else round(c["length"] * (0.7 + 0.3 * k / max(c["n"] - size, 1)))
            b = dict(model=self.s.model, request_id=name, **c["sent"], ignore_eos=not short)
            if "seed" in b: b["seed"] = 1000 * self.count                       # two requests with the same seed would draw the same noise
            if e == "completions": b.update(prompt=self.prompt_ids(which[0], short, think), max_tokens=length, logprobs=SHOWN, return_tokens_as_token_ids=True)
            elif e == "responses": b.update(input=self.words(which[0], short)[0]["content"], max_output_tokens=length, top_logprobs=SHOWN, include=["message.output_text.logprobs"], store=False)
            else: M = [self.words(i, short) for i in which]; b.update(messages=M if e == "batch" else M[0], max_completion_tokens=length, logprobs=True, top_logprobs=SHOWN, return_tokens_as_token_ids=True)
            if e != "completions": b["chat_template_kwargs"] = dict(enable_thinking=think)
            out.append(((start + k * stagger, ENDPOINTS[e], b), [dict(id=name + (f"_{j}" if size > 1 else ""), prompt=self.prompt_ids(i, short, think), cut=e != "completions", length=length) for j, i in enumerate(which)]))
            self.log.append(dict(id=name, **{k: c[k] for k in ("endpoint", "who", "value", "near", "mode")}, group=c.get("group"), sent=c["sent"], declared={n: c["p"][n] for n in API}))
        return out

    def read(self, e, r, metas):
        """The answers of one response, as examine() reads them."""
        if isinstance(r, Exception): raise r
        token = lambda x: int(x[9:]) if x.startswith("token_id:") else x; own = lambda x: [token(x["token"]), x["logprob"], [[token(t["token"]), t["logprob"]] for t in x["top_logprobs"]]]
        if e == "completions": A = [([[token(t), x, [[token(k), v] for k, v in top.items()]] for t, x, top in zip(c["logprobs"]["tokens"], c["logprobs"]["token_logprobs"], c["logprobs"]["top_logprobs"])], c["finish_reason"]) for c in r["choices"]]
        elif e == "responses": A = [([own(x) for o in r["output"] for c in o.get("content") or [] for x in c.get("logprobs") or []], "length" if r.get("status") == "incomplete" else "stop")]
        else: A = [([own(x) for x in c["logprobs"]["content"]], c["finish_reason"]) for c in sorted(r["choices"], key=lambda c: c["index"])]
        used = (r.get("usage") or {}).get("output_tokens" if e == "responses" else "completion_tokens"); whole = used is None or used == sum(len(x) for x, _ in A)
        return [dict(m, steps=x, finish=f, whole=whole) for (x, f), m in zip(A, metas)]

    def rounds(self, near, cells, beside):
        """The same for a server that runs only a few requests at a time (--at-once): rounds that fit, half of each for the plan and half for the neighbours, which take turns. Otherwise they would wait in the queue and not run beside each other."""
        if self.room >= ONCE: return self.wave(near, cells, beside)
        size = max(self.room if near == "alone" else self.room // 2, 4)
        for c in cells:
            for k in range(0, c["n"], size):
                mates = [dict(beside[(self.turn + j) % len(beside)], n=1) for j in range(self.room - size)] if beside and near != "alone" else []; self.turn += len(mates)
                part = {**{x: v for x, v in c.items() if x not in ("answers", "refused")}, "n": min(size, c["n"] - k)}; self.wave(near, [part], mates)
                if "refused" in part: c["refused"] = part["refused"]; break
                c.setdefault("answers", []).extend(part.get("answers", []))

    def wave(self, near, cells, beside):
        """One wave: the groups of the plan, and requests with other values that start earlier, end earlier or join later. Fills c["answers"] or c["refused"] of each group."""
        long = max(c["length"] for c in cells) * self.tick; jobs = []; r = random.Random(self.count)
        def add(c, start, stagger): jobs.extend((c, j, m) for j, m in self.build(c, start, stagger))
        for c in cells: add(c, dict(alone=0, early=0.25, end=0.15, late=0)[near] * long, 0.02 * long / c["n"])
        for f in beside if near != "alone" else []:
            name = f"{f['group']}-{near}"; target = next((x for x in self.extra if x["group"] == name), None) or dict(f, group=name)
            if target not in self.extra: self.extra.append(target)
            g = dict(f, group=name, length=max(6, round(max(c["length"] for c in cells) * dict(early=1.6, end=r.choice([0.3, 0.45, 0.6]), late=0.6)[near])))
            for j, m in self.build(g, (0.1 + 0.5 * r.random()) * long if near == "late" else 0, 0.03 * long): jobs.append((target, j, m))
        for (c, job, metas), a in zip(jobs, self.s.play([j for _, j, _ in jobs])):
            try: x = self.read(c["endpoint"], a, metas); c.setdefault("answers", []).extend(x)
            except Refused as x: c["refused"] = "refused: " + str(x)[:200]
            except Exception as x: c["refused"] = f"{type(x).__name__}: {str(x)[:200]}"


# ---------------------------------------------------------------- before the plan: what this server offers

def prepare(ask, D, conf, given=None):
    """Plain answers to choose tokens that matter, the end tokens, the thinking marks, and which endpoints give rows. Returns (picks, known, budget possible, endpoints, lines "not tested", reference answers, refused pairs of endpoint and value)."""
    s = ask.s; lost = []; plain = {n: (-1 if n == "top_k" else v) for n, v in API.items()}; base = dict(who="request", value="nothing", near="alone", mode="greedy", sent=dict(plain, temperature=0), p={}, length=48); base["p"] = holds(base["sent"], D, {}, {})
    good = []
    for e in ENDPOINTS:
        c = dict(base, endpoint=e, n=4, length=12, group="look"); ask.wave("alone", [c], []); rows = [a for a in c.get("answers", []) if a["steps"] and a["steps"][0][2]]
        if rows: good.append(e)
        else: lost.append(f"{e}: {c.get('refused', 'no log-probabilities returned')}")
    if "completions" not in good: raise RuntimeError("the completions endpoint gives no rows, nothing can be judged: " + "; ".join(lost))
    c = dict(base, endpoint="completions", n=24, group="look"); t = time.time(); ask.wave("alone", [c], []); ask.tick = min(max((time.time() - t) / 48 / math.ceil(24 / ask.room), 0.002), 0.05) if isinstance(s, Client) else getattr(s, "tick", 0.02); ref = c["answers"]
    known = dict(ends=(), all_ends=False); ends = (conf or {}).get("eos_token_id")
    if ends is not None: known = dict(ends=tuple(ends if isinstance(ends, list) else [ends]), all_ends=True)
    mass = Counter()
    for a in ref:
        for _, _, top in a["steps"]:
            for x, lp in top: mass[x] += math.exp(lp)
    order = [t for t, _ in mass.most_common(600) if t not in known["ends"]]; text = {}

    def single(word):
        try: x = [s.post("/tokenize", dict(model=s.model, prompt=w, add_special_tokens=False))["tokens"] for w in (word, " " + word)]
        except Exception: return None
        return x if len(x[0]) == len(x[1]) == 1 and x[0] != x[1] else None
    picks = given
    if not picks:
        bad = []; ids = []
        for t in order[:80]:
            w = ask.names([t])[t].strip()
            if w.isascii() and w.isalpha() and w not in bad:
                x = single(w)
                if x: bad.append(w); ids += x
            if len(bad) == 4: break
        free = [t for t in order[:40] if [t] not in ids]
        picks = dict(allowed_token_ids=sorted(order[:400:2]), bad_words=bad, bad_words_tokens=ids, logit_bias={str(free[0]): -100, str(free[1]): -100, str(free[2]): -2}, logit_bias_greedy={str(free[0]): -100, str(free[1]): -3, str(free[3]): 4}, min_tokens=MIN, thinking_token_budget=BUDGET)
    marks = [s.post("/tokenize", dict(model=s.model, prompt=x, add_special_tokens=False))["tokens"] for x in ("<think>", "</think>")]; budget = False
    if [len(x) for x in marks] != [1, 1]: lost.append("thinking_token_budget: <think> and </think> are not single tokens of this model")
    else:
        known["think"] = (marks[0][0], marks[1][0]); c = dict(base, endpoint="completions", n=2, length=8, value="thinking_token_budget", sent=dict(base["sent"], thinking_token_budget=BUDGET), group="look"); ask.wave("alone", [c], []); budget = "answers" in c
        if not budget: lost.append("thinking_token_budget: " + c["refused"])
        elif not any(known["think"][0] in [x[0] for x in a["steps"]] for a in c["answers"]): budget = False; lost.append("thinking_token_budget: the model does not start its answers with <think>")
    closed = set(); every = [(e, v) for e in good for v in (*API, *LISTS) if legal((e, "request", v, "alone", "sampled"), D, budget)]; cells = [dict(fill((e, "request", v, "alone", "sampled"), D, picks, known), n=1, group="look") for e, v in every]; [c.update(length=4) for c in cells if c["value"] not in ("min_tokens", "thinking_token_budget")]
    for i in range(0, len(cells), min(ask.room, ONCE)): ask.wave("alone", cells[i:i + min(ask.room, ONCE)], [])      # one short request for each value at each endpoint: a value that is refused takes no place in the plan
    for (e, v), c in zip(every, cells):
        if c.get("refused", "").startswith("refused"): closed.add((e, v)); lost.append(f"{e}, {v}: {c['refused']}")
    return picks, known, budget, good, lost, ref, closed


def scale(ask, ref):
    """How large are the scores before normalization? A repetition penalty q turns the best token s into second place when (lp_s + c) / q < lp_u + c. One-token greedy requests with rising q find that point, in two rounds, the second between the two values of the first.
    (least, most, middle) size of the best score, with a factor of FACTOR on both sides; without any such point the widest range that makes sense."""
    at = []; plain = {n: (-1 if n == "top_k" else v) for n, v in API.items()}

    def one_row(y):
        """(the token that came, its row best first) of a one-token answer."""
        if isinstance(y, Exception): return None
        l = y["choices"][0]["logprobs"]; return int(l["tokens"][0][9:]), sorted(((int(k[9:]), v) for k, v in l["top_logprobs"][0].items()), key=lambda x: -x[1])
    for i, a in product((9, 15, 21, 27, 33, 39, 45), ref):
        if i >= len(a["steps"]) or len(at) >= 24: continue
        out = [x[0] for x in a["steps"][:i]]; S = shown(a["steps"][i], a["cut"]); old = set(out) | set(a["prompt"]); u = next((x for x in S if x[0] not in old), None)
        if S[0][0] in old and u and u[1] > -4 and S[0][1] - u[1] > 0.3: at.append(dict(ids=a["prompt"] + out, low=1.0, high=None, R=(1.02, 1.05, 1.1, 1.18, 1.3, 1.6, 2.2)))
    for turn in (0, 1):
        jobs = [(0, ENDPOINTS["completions"], dict(model=ask.s.model, prompt=x["ids"], max_tokens=1, logprobs=SHOWN, return_tokens_as_token_ids=True, ignore_eos=True, **dict(plain, temperature=0, repetition_penalty=round(q, 5)))) for x in at for q in x["R"]]
        answers = iter([x for i in range(0, len(jobs), ONCE) for x in ask.s.play(jobs[i:i + ONCE])])
        for x in at:
            came = [(q, one_row(y)) for q, y in zip(x["R"], answers)]; came = [(q, *y) for q, y in came if y]
            if came and "s" not in x:                                           # the scores of this very request, not those of the answer it continues
                S = came[0][2]; u = next((v for t, v in S if t not in x["ids"]), None)
                if S[0][0] in x["ids"] and u is not None and S[0][1] - u > 0.3: x.update(s=S[0], u=u)
            if "s" not in x: continue
            flip = [q for q, t, _ in came if t != x["s"][0]]
            if flip: x["high"] = min(flip); x["low"] = max([q for q, *_ in came if q < min(flip)] + [x["low"]])
        at = [x for x in at if x["high"]]
        for x in at: x["R"] = [x["low"] + (x["high"] - x["low"]) * k / 7 for k in range(1, 7)]
    size = sorted(max((x["s"][1] - q * x["u"]) / (q - 1) + x["s"][1], 0.5) for x in at for q in [(x["low"] + x["high"]) / 2])      # (lp_s + c) = q (lp_u + c)
    if len(size) < 3: return (2.0, 150.0, 20.0, 0)
    return (size[0] / FACTOR, size[-1] * FACTOR, size[len(size) // 2], len(size))


# ---------------------------------------------------------------- the verdict

def add(x, y):
    for k, v in y.items(): x[k] = v if k not in x else [a + b for a, b in zip(x[k], v)] if k in ("logs", "names", "against", "fit") else x[k] + v
    return x


def in_text(c, ask):
    """The declared values of a Responses group with tokens named by their text, as its rows name them."""
    q = lambda p: {**p, "bias": {names[t]: b for t, b in p["bias"].items()}, "allowed": None if p["allowed"] is None else frozenset(), "bad": (), "ends": tuple(names.get(t, t) for t in p.get("ends", ())), "think": tuple(names[t] for t in p["think"]) if p.get("think") else None}
    ids = {t for p in [c["p"]] + [u for _, u in c["U"]] for t in p["bias"]} | {t for a in c["answers"] for t in a["prompt"]} | set(c["p"].get("think") or ()); names = ask.names(ids)
    c["p"] = q(c["p"]); c["U"] = [(w, q(u)) for w, u in c["U"] if u["allowed"] is None and not u["bad"]]
    for a in c["answers"]: a["prompt"] = [names[t] for t in a["prompt"]]


def judge(c, D, others, ask, size, run):
    """All answers of one group, against the declared values and the rest."""
    c.setdefault("U", rivals(c["p"], D or API, others)); A = c["answers"]; c["not"] = None
    if any(isinstance(x[0], str) for a in A for x in a["steps"][:1]) and not any(isinstance(t, str) for a in A for t in a["prompt"][:1]): in_text(c, ask)
    late = not all(a["whole"] for a in A) and (any(c["p"][n] != API[n] for n in PENALTIES) or c["value"] in ("min_tokens", "thinking_token_budget"))
    if late or not any(a["steps"] for a in A): c["not"] = "the rows do not cover the whole answer" if late else "no rows came back"; return
    n = len(A); greedy = c["mode"] == "greedy"
    for U in ([], c["U"]) if greedy else (c["U"],):                             # greedy: the other explanations are looked at only after a contradiction
        c["R"] = {}
        for x in run(examine, A, [c["p"]] * n, [U] * n, [size] * n, [greedy] * n): add(c["R"], x)
        if greedy and not c["R"]["bad"] and not enough(c["R"]): break


def bar(groups): return math.log10(max(BAR, SURE * groups))


def enough(R): return len({(x["token"], json.dumps(sorted(x["row"], key=str))) for x in R["weak"]}) >= AGREE      # equal greedy answers count once


def mean_e(logs, weights=None): top = max(logs); return top + math.log(sum(math.exp(x - top) * w for x, w in zip(logs, weights or [1 / len(logs)] * len(logs))))


def evidence(R):
    """log10 of the three evidences against the declared values: other values explain the tokens better; the places do not fit, over all answers; or in one answer alone (the mean over the answers)."""
    return [0.0] * 3 if not R["used"] else [mean_e(x) / math.log(10) for x in (R["logs"], R["fit"], [e for e, _, _ in R["each"]])]


def together(E): return mean_e([x * math.log(10) for x in E], WEIGHTS) / math.log(10)      # their weighted mean, so that all three share one bar


def told(R, E, groups):
    """(what was seen, True if only the fit speaks). Other values are named only if they alone would pass the bar, or are the strongest of the three."""
    if E[0] >= min(bar(groups), max(E)): return f"other values explain the tokens 10^{E[0]:.1f} times better than the declared ones", False
    e, i, who = max(R["each"]); where = f"in request {who} alone" if E[2] > E[1] else "over all answers"; i = i if E[2] > E[1] else max(range(PLACES), key=R["fit"].__getitem__)
    return f"the tokens do not come as often as their chances say, {where} (goodness of fit, 10^{max(E[1:]):.1f} to 1; most of all, {in_words(i)})", True


def named(bad): x, n = Counter(b["name"] for b in bad).most_common(1)[0]; return x if 2 * n > len(bad) else ""


def verdict(c, groups):
    """("wrong" | "again" | "right", what was seen, what the server seems to have applied, an example)."""
    R = c["R"]; bad = R["bad"] + (R["weak"] if enough(R) else []); names = [w for w, _ in c["U"]]
    if c["mode"] == "greedy":
        if not bad: return "right", "", "", None
        X = [(x, w, u) for (w, u), x in zip(c["U"], R["against"])]; still = [x for x in X if x[2]["temperature"] == 0]; X = still if min((x[0] for x in still), default=len(bad)) < len(bad) else X      # sampling explains nearly any token, so greedy explanations go first
        best = min((x for x, _, _ in X), default=1); fits = [(w, u) for x, w, u in X if x == best and best < len(bad)]; free = any(all(u[n] == API[n] for n in PENALTIES) for _, u in fits)
        what = "; ".join(w for w, _ in fits[:3]) + ("" if best == 0 else f" (explains all but {best} rows)") if fits else "nothing that was tried"; what = named(bad) or what
        return "wrong", f"{len(bad)} of {R['used']} judged tokens contradict the declared values" + (", and all of them fit without any penalty" if free and best == 0 and any(c["p"][n] != API[n] for n in PENALTIES) else ""), what, bad[0]
    # "was ignored" is the first explanation of a list or a length; others must be clearly better
    E = evidence(R); e = together(E); score = [a + b + math.log(SURE) * (w in IGNORED.values()) for a, b, w in zip(R["logs"], R["names"], names)]; i = max(range(len(names)), key=score.__getitem__); c["parts"] = E; c["evidence"] = round(e, 1); seen, only = told(R, E, groups); what = names[i] if (R["names"][i] > -6 * len(bad) if bad else R["logs"][i] > math.log(SURE)) else "nothing that was tried explains it"
    if bad: return "wrong", f"{len(bad)} of {R['rows']} tokens cannot come with the declared values", named(bad) or what, bad[0]
    never = [k for k, q in R["due"].items() if not R["came"][k] and q > NEVER + math.log(groups)]
    if never: k = max(never, key=R["due"].get); return "wrong", f"{'token ' if isinstance(k, int) else ''}{k} is allowed, but never came; a right server does that once in 10^{R['due'][k] / math.log(10):.0f} times", what, None
    if only: what = "no value that was tried explains it"
    return "wrong" if e >= bar(groups) else "again" if e >= math.log10(DOUBT) else "right", seen, what, None


def text(c): return (f"{c['endpoint']}, {c['value']} {WHO[c['who']]} ({c['mode']}), {NEAR[c['near']]}" if c["near"] != "-" else f"{c['endpoint']}, {c['value']} set by the request ({c['mode']}), as a neighbour of groups with other values, " + dict(early="starting before them and ending after them", end="starting before them and ending first", late="joining later")[c["group"].split("-")[1]])


def common(groups):
    """Which choices do the wrong groups share?"""
    bad, ok = ([c for c in groups if c["state"] == x and c["near"] != "-"] for x in ("wrong", "right")); out = []
    for k in ("endpoint", "who", "value", "near", "mode"):
        for v in dict.fromkeys(c[k] for c in bad):
            a, b = sum(c[k] == v for c in bad), sum(c[k] == v for c in ok)
            if a >= 2 and a > b and len({c[k] for c in ok}) > 1: out.append(f"{k} {v}: {a} of {a + b} groups wrong; {len(bad) - a} of {len(bad) + len(ok) - a - b} elsewhere")
    return out


def in_waves(cells):
    """[(neighbours, groups that run together)]: a group that must be alone is alone; of the others, at most ONCE answers at a time."""
    out = [("alone", [c]) for c in cells if c["near"] == "alone"]
    for near in ("early", "end", "late"):
        w = [[]]
        for c in sorted((c for c in cells if c["near"] == near), key=lambda c: c["mode"]): w = w + [[]] if sum(y["n"] for y in w[-1]) + c["n"] > ONCE else w; w[-1].append(c)
        out += [(near, y) for y in w if y]
    return out


def repeat(ask, groups, beside, D, picks, known, others, size, run):
    """Fresh requests for the undecided groups, up to ROUNDS in all, and once for the accused ones. An accusation stays, whatever the repeat says; both go into the report."""
    for turn in range(2, ROUNDS + 1):
        accused = [c for c in groups if c["state"] == "wrong" and turn == 2 and c["value"] != "use_beam_search"]; todo = [c for c in groups if c["state"] == "again"] + accused[:REPEATED]; new = []
        for c in accused[REPEATED:]: c["rounds"].append(("", f"not repeated: more than {REPEATED} groups are wrong", ""))
        for c in todo:                                                          # a neighbour that started earlier now stands beside requests that join later, and the other way round
            near = c["near"] if c["near"] != "-" else dict(early="late", end="late", late="early")[c["group"].split("-")[1]]
            new.append({**{k: c[k] for k in ("endpoint", "who", "value", "mode", "sent", "length", "group")}, "near": near, "n": c["n"] if c["near"] != "-" else min(len(c["answers"]), 24), "p": holds(c["sent"], D, picks, known)})
        ask.extra = []                                                          # the neighbours of this round are not judged
        for near, cells in in_waves(new): ask.rounds(near, cells, beside)
        for c, n in zip(todo, new):
            if "refused" not in n: judge(n, D, others, ask, size, run)
            if "refused" in n or n["not"]:
                c["rounds"].append(("", "no answer: " + (n.get("refused") or n["not"]), "")); c["state"] = "right" if c["state"] == "again" else c["state"]; c["seen"] = c["seen"] if c["state"] == "wrong" else "suspicious (" + c["seen"] + "), but the repeat got no answer"; continue
            v = verdict(n, len(groups)); c["rounds"].append(v[:3]); c["answers"] += [dict(a, round=turn) for a in n["answers"]]
            if c["state"] == "wrong": continue
            c["parts"] = P = list(map(plus, c["parts"], n["parts"])); both = together(P); c["evidence"] = round(both, 1); only = P[0] < min(bar(len(groups)), max(P))      # each of the three evidences is multiplied over the rounds
            if v[0] == "wrong": c["state"], c["seen"], c["what"], c["example"] = v
            elif both >= bar(len(groups)): c.update(state="wrong", seen=f"{'the tokens do not come as often as their chances say (goodness of fit)' if only else 'other values explain the tokens better than the declared ones'}, 10^{both:.1f} to 1 in {turn} rounds together", what="no value that was tried explains it" if only else c["what"])
            elif both < math.log10(DOUBT) or turn == ROUNDS: c.update(state="right", seen=f"suspicious ({'; '.join(x[1] for x in c['rounds'])}): 10^{both:.1f} in all, not counted")


def check(server, prompts, D, conf, out, picks=None, run=map, say=print, room=None):
    t0 = time.time(); ask = Asker(server, prompts); ask.room = room or ask.room; few = ask.room < ONCE
    if D is None and conf is not None: D = {k: v for k, v in conf.items() if k in API and v is not None}; say(f"the server's defaults, from the model: {D}")
    D = None if D is None else {**API, **D}; picks, known, budget, good, lost, ref, closed = prepare(ask, D, conf, picks); size = scale(ask, ref); say(f"plain answers: {time.time() - t0:.0f} s, {ask.tick * 1000:.0f} ms a token; best scores {size[0]:.0f} to {size[1]:.0f} from {size[3]} points")
    if D is None: lost.append("values left out: the server's defaults are not known (give --defaults)")
    plan = [dict(fill(c, D, picks, known, few), group=f"g{i}") for i, c in enumerate(pairwise(D, budget, good, closed))]; beside = [dict(f, group=f"n{i}") for i, f in enumerate(neighbours(picks, D, known))]
    beside = [f for f in beside if f["endpoint"] in good and not any((f["endpoint"], v) in closed for v in f["value"].split(" and "))]; others = [f["p"] for f in beside]; say(f"plan: {len(plan)} groups, {sum(c['n'] for c in plan)} answers")
    waves = in_waves(plan)
    for i, (near, cells) in enumerate(waves): ask.rounds(near, cells, beside); i % 5 or say(f"wave {i + 1} of {len(waves)}: {near}, {time.time() - t0:.0f} s")
    groups = plan + ask.extra; asked = time.time() - t0
    for c in groups:
        if "answers" in c: judge(c, D, others, ask, size, run)
        c["state"], c["seen"], c["what"], c["example"] = ("not tested", c["refused"], "", None) if "refused" in c else ("not tested", c["not"], "", None) if c["not"] else verdict(c, len(groups)); c["rounds"] = [(c["state"], c["seen"], c["what"])]
    beam(ask, good, picks, known, groups, lost)                                 # before the repeats, so that two servers get the same requests here
    repeat(ask, groups, beside, D, picks, known, others, size, run)
    for c in groups:
        if "R" in c and c["state"] == "right" and c["mode"] == "greedy" and c["R"]["tells"] == 0 and (c["value"] in PENALTIES or c["value"] in ("logit_bias", "bad_words", "allowed_token_ids")) and c["who"] in ("request", "differs") and c["near"] != "-": lost.append(f"{text(c)}: no row where the value matters")
    lost += [f"{text(c)}: {c['seen']}" for c in groups if c["state"] == "not tested"] + ["responses: allowed_token_ids, bad_words and min_tokens (the endpoint has no such fields)"] * ("responses" in good) + ([f"top_k {D['top_k']} of the server: judged only by how often tokens outside the row come, because a row shows {SHOWN} scores: a top_k close to it would look the same"] if D and D["top_k"] > SHOWN else [])
    return write(server, groups, lost, size, ask, picks, D, out, asked, time.time() - t0, say)


def beam(ask, good, picks, known, groups, lost):
    """Beam search: one beam is a greedy answer; with several, each token must be allowed and among the best 2 x beams + 1 of its row, and the beams must come best first."""
    def one(e, width, allow):
        base = {n: (-1 if n == "top_k" else v) for n, v in API.items()}; c = dict(endpoint=e, who="request", value="use_beam_search", near="alone", mode="greedy", group=f"beam-{e}-{width}", sent=dict(base, temperature=0, use_beam_search=True, **({"n": width} if width > 1 else {}), **({"allowed_token_ids": picks["allowed_token_ids"][::4]} if allow else {})), p={}, n=4, length=16)
        c["p"] = holds(c["sent"], API, picks, known); jobs = ask.build(c, 0, 0); found = []; answers = []; c.update(U=[], state="right", seen="", what="", example=None)
        for (_, _, b), r, m in zip([j for j, _ in jobs], ask.s.play([j for j, _ in jobs]), [m for _, m in jobs]):
            try: X = ask.read(e, r, m * width)
            except Exception as x: c.update(state="not tested", seen=f"beam search: {str(x)[:160] or type(x).__name__}"); break
            answers += X; score = [sum(s[1] for s in a["steps"]) / max(len(a["steps"]), 1) for a in X]
            for a in X:
                for i, s in enumerate(a["steps"]):
                    S = shown(s, a["cut"]); place = sum(x > s[1] + TOL for t, x in S if not allow or t in c["p"]["allowed"])
                    if allow and s[0] not in c["p"]["allowed"]: found.append((a, i, s, "this token is not in allowed_token_ids"))
                    elif place > (2 * width if width > 1 else 0): found.append((a, i, s, f"{place} tokens are better, with {width} beams"))
            if len(X) != width: found.append((m[0], 0, ["", 0, []], f"{len(X)} answers for {width} beams"))
            elif any(x < y - TOL for x, y in zip(score, score[1:])): found.append((X[0], 0, X[0]["steps"][0], f"the beams do not come best first: {[round(x, 3) for x in score]}"))
        c["answers"] = answers
        if c["state"] == "right" and not any(a["steps"] and a["steps"][0][2] for a in answers): c.update(state="not tested", seen="beam search returns no rows")
        elif found and c["state"] == "right": a, i, s, why = found[0]; c.update(state="wrong", seen=f"beam search: {len(found)} contradictions", example=dict(id=a["id"], step=i, token=s[0], why=why, row=s[2]))
        c["rounds"] = [(c["state"], c["seen"], "")]; return c
    for e, width in product([e for e in ("completions", "chat") if e in good], (1, 3)):
        c = one(e, width, width > 1); lists = width > 1
        if c["state"] == "not tested" and lists: lost.append(f"{e}, beam search with allowed_token_ids: {c['seen']}"); lists = False; c = one(e, width, False)
        if c["state"] == "wrong": c["rounds"] += one(e, width, lists)["rounds"]
        groups.append(c)


def write(server, groups, lost, size, ask, picks, D, out, asked, seconds, say):
    bad = [c for c in groups if c["state"] == "wrong"]; tested = [c for c in groups if c["state"] != "not tested"]; twice = sum(c["rounds"][0][0] == c["rounds"][1][0] == "wrong" for c in bad if c["rounds"][1:]); dead = [c for c in groups if "refused" in c and not c["refused"].startswith("refused")]; none = not bad and 2 * len(dead) > len(groups); L = [f"{'WRONG' if bad else 'NOT CHECKED' if none else 'NOTHING WRONG'}: {server.engine} {server.version}, model {server.model}; {len(bad)} of {len(tested)} groups of requests did not get the values they should{f", {twice} of them again when repeated" if bad else ""}{f"; {len(dead)} more got no answer ({dead[0]["refused"][:120]})" if dead else ""}\n"]
    if common(groups): L.append("What the wrong groups share:\n" + "\n".join("- " + x for x in common(groups)) + "\n")
    for c in bad:
        x = c["example"]; L.append(f"## {text(c)}\n\nSent: `{json.dumps({k: v if len(str(v)) < 80 else str(v)[:70] + '...' for k, v in c['sent'].items()})}`. {c['seen'][0].upper() + c['seen'][1:]}.\n\nThe server seems to have applied: {c['what'] or 'not clear'}.\n\n" + "".join(f"- {'First requests' if i == 0 else 'Fresh requests'}: {'WRONG, ' if v == 'wrong' else 'nothing wrong, ' if v == 'right' else 'undecided, ' if v == 'again' else ''}{seen}{f'; seems to have applied: {what}' if what and v == 'wrong' else ''}\n" for i, (v, seen, what) in enumerate(c["rounds"])))
        if x: L.append(f"Example, request {x['id']}, output token {x['step'] + 1}: token {x['token']!r} came. {x['why'][0].upper() + x['why'][1:]}. Row: {', '.join(f'{t!r} {v:.3f}' for t, v in sorted(x['row'], key=lambda r: -r[1])[:8])}\n")
    odd = [c for c in groups if c["state"] == "right" and c["seen"].startswith("suspicious")]
    if odd: L.append("## Suspicious, not counted as wrong\n\n" + "\n".join(f"- {text(c)}: {c['seen']}" for c in odd) + "\n")
    L.append("## Not tested\n\n" + "\n".join("- not tested: " + x for x in dict.fromkeys(lost)) + "\n- not tested: streaming, n above 1 (except beams), stop strings, structured output, tools, whether the log-probabilities themselves are right\n")
    tokens = sum(len(a["steps"]) for c in groups for a in c.get("answers", [])); rows = sum(c["R"]["used"] for c in groups if "R" in c); L.append(f"## How sure\n\n{sum(len(c.get('answers', [])) for c in groups):,} answers, {tokens:,} tokens, {rows:,} rows judged; {asked:.0f} s to ask, {seconds:.0f} s in all. A right server gets WRONG at most about once in {SURE:,} runs: sampled groups together 1 in {SURE:,} (each accused only above 10^{bar(len(groups)):.1f} to 1), allowed tokens that never come less than 1 in 10,000, "
             f"forbidden tokens and greedy answers never up to rounding. " + (f"The repetition penalty was judged for best scores (before normalization) between {size[0]:.1f} and {size[1]:.0f}" + (f", measured at {size[3]} points." if size[3] else "; this server showed no point to measure them, so its judgement is weak.")) + (f" Defaults of the server taken as {json.dumps(D)}; if it was started with others, give them with --defaults." if D else ""))
    report = "\n".join(L); os.makedirs(out, exist_ok=True); w = lambda f, x: open(os.path.join(out, f), "w", encoding="utf-8").write(json.dumps(x)); clean = lambda c: {k: (v if k != "example" else v) for k, v in c.items() if k in ("group", "endpoint", "who", "value", "near", "mode", "sent", "state", "seen", "what", "example", "evidence", "n", "rounds")} | dict(text=text(c), rows=c.get("R", {}).get("rows"), used=c.get("R", {}).get("used"), tells=c.get("R", {}).get("tells"))
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(report + "\n"); w("result.json", dict(first=L[0].strip(), wrong=bool(bad), engine=server.engine, version=server.version, model=server.model, defaults=D, scale=size, asked=asked, seconds=seconds, not_tested=list(dict.fromkeys(lost)), groups=[clean(c) for c in groups])); w("picks.json", picks); w("plan.json", dict(defaults=D, requests=ask.log))
    with gzip.open(os.path.join(out, "answers.json.gz"), "wt", encoding="utf-8", compresslevel=1) as f: f.write(json.dumps([dict(group=c["group"], text=text(c), mode=c["mode"], **{k: a[k] for k in ("id", "finish", "steps")}, round=a.get("round", 1)) for c in groups for a in c.get("answers", [])]))
    say("\n" + report); return dict(first=L[0].strip(), wrong=bool(bad), none=none, groups=groups, lost=lost, seconds=seconds, plan=sum(c["near"] != "-" and c["value"] != "use_beam_search" for c in groups))


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("--url", required=True); a.add_argument("--defaults", help="JSON file with the server's default sampling values"); a.add_argument("--prompts", default=os.path.join(H0, "prompts.txt")); a.add_argument("--out", default="pathcheck_out")
    a.add_argument("--picks", help="picks.json of an earlier run: the same tokens in the lists, so that two servers get the same plan"); a.add_argument("--processes", type=int, default=min(16, os.cpu_count() or 1)); a.add_argument("--at-once", type=int, help="how many requests the server runs at a time (--max-num-seqs), if fewer than 100"); a = a.parse_args()
    try: s = Client(a.url)
    except RuntimeError: s = Client(a.url, engine="vllm")                       # a front end without /version
    if s.engine != "vllm": raise RuntimeError("only for vLLM")
    prompts = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip()]; D = json.load(open(a.defaults, encoding="utf-8")) if a.defaults else None
    if D is not None: D = {k: v for k, v in D.items() if k in API and v is not None}
    with ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("spawn")) as pool: r = check(s, prompts, D, s.model_files(), a.out, json.load(open(a.picks)) if a.picks else None, pool.map, lambda *x: print(*x, flush=True), a.at_once); return 1 if r["wrong"] else 2 if r["none"] else 0


if __name__ == "__main__":
    try: sys.exit(main())
    except Exception as e: print("The check did not run:", type(e).__name__, e, file=sys.stderr); sys.exit(2)
