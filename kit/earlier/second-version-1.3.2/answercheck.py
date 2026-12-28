#!/usr/bin/env python3
"""Check a running vLLM or SGLang server from its own answers.

    python3 answercheck.py --url http://127.0.0.1:8000
    python3 answercheck.py --url http://127.0.0.1:8000 --old earlier/result.json --out new      (also lists what differs)

The server returns, next to each token, the 20 best log-probabilities of that very step. This row and the
parameters of the request say which tokens were allowed. A returned token that its own row forbids is an error of
the server, whatever model it runs. The row also gives the chance of every token under every value of a parameter,
so many answers together say whether the tokens come as often as they should, and which values fit. Nothing else is
needed: no second server, no weights, no special flags.

Only the Python standard library is used. Exit code: 0 nothing wrong found, 1 something is wrong, 2 the check did
not run. The report goes to --out (report.md and result.json).
"""
import argparse, hashlib, json, math, multiprocessing, os, random, sys, time, urllib.error, urllib.request
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import reduce
from itertools import accumulate
from operator import add, mul, sub

SHOWN = 20        # log-probabilities the server returns for each step
MARGIN = 2e-4     # a probability closer to a cut than 0.02% is not judged
BESIDE = 5e-4     # the requests beside a cut put a likely token 0.05% inside or outside
COPIES = dict(alone=64, small=56, large=160)      # answers for each of these requests, by surroundings (see PLACES)
DRAWS = 128       # one-token answers for each prompt in the seeded traffic at a low temperature
SURE = 1000       # values are ruled out when the alternatives explain the returned tokens this many times better on average, or when the goodness of fit is rarer than 1 in this
RARE = 1e-6       # a placed token is lost if a right server returns it so rarely at most once in a million settings; one check has up to 120
SEED = 1000       # copy i of a request has the seed of the request + i, so the requests lie this far apart
ERRORS = [s * x for x in (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20) for s in (-1, 1)]      # values tried, in percent of the value sent
FAR = [-50, -20, 20, 50]                          # looked at only when none of these fits
RANKS = [-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]          # the same for top_k
LEAK = (0, 1e-3)                                  # each value is tried exactly, and with this share of the tokens from an unfiltered row
VOCABULARY = 300_000                              # no model has more tokens; used only for temperatures above 1
FORMAT = 8                                        # of result.json
OFF = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0)
NAMES = {"top_p": "top-p", "min_p": "min-p", "top_k": "top-k", "min_p + top_p": "min-p together with top-p", "min_p + top_p + top_k": "min-p together with top-p and top-k"}


# ---------------------------------------------------------------- the rule

class Row:
    """The log-probabilities of one step. vLLM returns them before temperature and penalties, SGLang after both."""

    def __init__(self, logprobs, temperature):
        self.logprobs = logprobs                                            # {token: log-probability}
        self.order = sorted(logprobs, key=lambda t: -logprobs[t])           # best first
        self.top = self.order[:SHOWN]                                       # a returned token may come 21st, outside the best 20
        best, last = logprobs[self.order[0]], logprobs[self.top[-1]]
        self.weight = {t: math.exp((logprobs[t] - best) / temperature) for t in self.order}      # probability relative to the best token
        hidden = max(0.0, 1 - sum(math.exp(logprobs[t]) for t in self.top)) + 2e-6
        self.unseen = hidden * math.exp(last * (1 / temperature - 1) - best / temperature)       # all tokens we do not see weigh at most this
        self.total = 1 / math.exp(best) if temperature == 1 else None       # at temperature 1 the weight of the whole row is known


def judge(row, token, p, engine):
    """('allowed' | 'forbidden' | 'open', reason). 'open': too close to a cut, or it depends on tokens we do not see."""
    lp, w, unseen = row.logprobs, row.weight, row.unseen
    listed = token in row.top
    said = []

    if p["min_p"]:
        text = f"min_p = {p['min_p']:.6g}, but this token has only {w[token]:.6g} times the probability of the best one"
        said.append(("forbidden", text) if w[token] < p["min_p"] * (1 - MARGIN) else
                    ("allowed", "") if w[token] > p["min_p"] * (1 + MARGIN) else ("open", ""))

    kth = lp[row.top[p["top_k"] - 1]] if 0 < p["top_k"] <= len(row.top) else -math.inf      # beyond the shown tokens the row cannot tell the k-th score
    if p["top_k"]:
        rank = sum(lp[t] >= lp[token] - 1e-6 for t in row.top)
        text = f"top_k = {p['top_k']}, but {sum(lp[t] > lp[token] + 1e-6 for t in row.top)} tokens are better than this one"
        said.append(("forbidden", text) if lp[token] < kth - 1e-6 else
                    ("allowed", "") if rank <= p["top_k"] and listed else ("open", ""))      # equal scores at rank k may be cut or kept

    if p["top_p"] < 1:
        better = sum(w[t] for t in row.top if lp[t] > lp[token] + 1e-6)
        not_worse = sum(w[t] for t in row.top if lp[t] > lp[token] - 1e-6) - (w[token] if listed else 0) + (0 if listed else unseen)
        if engine == "sglang" or not (p["top_k"] or p["min_p"]):            # top-p is a share of the whole row
            low = sum(w[t] for t in row.top)
            high = low + unseen
            if row.total: low = high - 3e-6 * row.total
        else:                                                               # vLLM: a share of what top-k and min-p left
            kept = row.top[:p["top_k"]] if p["top_k"] else row.top
            low = sum(w[t] for t in kept if w[t] >= p["min_p"] * (1 + MARGIN))
            high = sum(w[t] for t in row.top if lp[t] >= kth - 1e-6 and w[t] >= p["min_p"] * (1 - MARGIN))
            last = row.top[-1]
            if lp[last] >= kth - 1e-6 and w[last] >= p["min_p"] * (1 - MARGIN): high += unseen
        text = f"top_p = {p['top_p']:.6g}, but the better tokens already hold {better / high:.6g} of the probability"
        said.append(("forbidden", text) if better > p["top_p"] * high * (1 + MARGIN) else
                    ("allowed", "") if not_worse < p["top_p"] * low * (1 - MARGIN) else ("open", ""))

    for wanted in ("forbidden", "open"):
        for s in said:
            if s[0] == wanted: return s
    return "allowed", ""


# ---------------------------------------------------------------- do the tokens come as often as the values you sent say?

def tries(p, engine, errors=None):
    """The values that are compared: [(parameter, error, parameters)]. First those you sent. Errors in percent, for top_k in ranks."""
    if engine != "vllm": p = dict(p, temperature=1.0)                       # SGLang returns the row after the temperature
    out = [("sent", 0, p)]
    for n in ("top_p", "min_p", "top_k", "temperature"):
        if n == "top_k" and not 0 < p[n] <= SHOWN or n == "temperature" and engine != "vllm": continue
        for e in (errors or {}).get(n, RANKS if n == "top_k" else ERRORS):
            v = min(max(p[n] + e, 1), SHOWN) if n == "top_k" else p[n] * (1 + e / 100)
            if n == "top_p": v = min(v, 1.0)
            if v != p[n]: out.append((n, e, dict(p, **{n: v})))
    return out


def lined_up(row):
    """The best 20 tokens of a row, their scores, and for each place the first and the last place with the same score.
    Equal scores by token number: vLLM lists the returned token first, and an order that depends on the draw would accuse a right server."""
    order = sorted(row, key=lambda t: (-row[t], t))[:SHOWN]; lp = [row[t] for t in order]; n = len(lp); first = list(range(n)); last = list(range(n))
    for i in range(1, n):
        if lp[i - 1] - lp[i] < 1e-6: first[i] = first[i - 1]
    for i in range(n - 2, -1, -1):
        if first[i + 1] == first[i]: last[i] = last[i + 1]
    return order, lp, first, last


def weights(lp, t):
    """At temperature t, relative to the best token: the weights, their running sum, and the most that all unseen tokens can weigh."""
    best = lp[0]; w = [math.exp((x - best) / t) for x in lp]; hidden = max(0.0, 1 - sum(map(math.exp, lp))) + 2e-6
    return w, [0.0, *accumulate(w)], hidden * math.exp(lp[-1] * (1 / t - 1) - best / t) if t <= 1 else VOCABULARY ** (1 - 1 / t) * hidden ** (1 / t) * math.exp(-best / t)


def kept(p, engine, lp, first, last, w, upto, unseen):
    """Which tokens stay: (the best `sure` ones, at most the best `maybe` ones; more, worse: perhaps also unseen ones with the score of the last one shown, or with a lower one;
    how many min_p alone surely leaves, how many min_p and top_k surely leave)."""
    n = len(lp); sure = maybe = n; more = True; k = p["top_k"]; t = p["temperature"]
    if p["min_p"]:
        cut = p["min_p"] * (1 + MARGIN); sure = 0
        while sure < n and w[sure] > cut: sure += 1
        cut = p["min_p"] * (1 - MARGIN); maybe = sure
        while maybe < n and w[maybe] >= cut: maybe += 1
        more = maybe == n
    by_min_p = sure
    if 0 < k <= n:
        sure = min(sure, k if last[k - 1] == k - 1 else first[k - 1]); end = k
        while end < n and lp[end] >= lp[k - 1] - 1e-6: end += 1
        maybe = min(maybe, end); more = more and end == n
    before = sure = min(sure, maybe); worse = more
    if p["top_p"] < 1:
        if engine == "sglang" or not (k or p["min_p"]):                     # a share of the whole row
            high = upto[n] + unseen; low = high - 3e-6 * math.exp(-lp[0]) if t == 1 else upto[n]
        else: high = upto[maybe] + more * unseen; low = upto[sure]          # vLLM: a share of what top-k and min-p left
        cut = p["top_p"] * high * (1 + MARGIN)
        maybe = min(maybe, last[min(bisect_right(upto, cut), n) - 1] + 1); worse = more and upto[n] <= cut
        more = more and upto[first[n - 1]] <= cut                           # a cut among the last scores: an unseen token may have the same score, whichever token came back
        cut = p["top_p"] * low * (1 - MARGIN); i = min(bisect_left(upto, cut), n) - 1
        while i >= 0 and upto[last[i] + 1] - w[i] >= cut: i -= 1            # equal scores: any of them may come last
        sure = min(sure, i + 1)
    if last[0] == 0: sure = max(sure, 1)                                    # the best token always stays
    return min(sure, maybe), maybe, more, worse, by_min_p, before


def chances(row, token, T, engine):
    """For each value the chance of the returned token: (highest chance that doubt allows, chance, chance without any filter).
    The first is None when the row leaves it open which tokens stay: a token beside a cut, equal scores at a cut, tokens we do not see."""
    order, lp, first, last = lined_up(row); n = len(lp); place = order.index(token) if token in order else n; at = {}; out = []
    tied = place == n and row[token] >= lp[-1] - 1e-6                       # outside the list, but with the score of its last token: it is as good as that one
    for _, _, p in T:
        t = p["temperature"]
        if t not in at: at[t] = *weights(lp, t), math.exp((row[token] - lp[0]) / t)
        w, upto, unseen, own = at[t]; sure, maybe, more, worse, _, _ = kept(p, engine, lp, first, last, w, upto, unseen)
        possible = (more if tied else worse) if place == n else place < maybe
        most = upto[maybe] + more * unseen
        out.append((0.0 if not possible else None if most > upto[sure] * (1 + 1e-5) else own / upto[sure], own / most if possible else 0.0, own / (upto[n] + unseen)))
    return out


# Places among the allowed tokens. They know no defect: each says that the tokens there come c times as often as they should (the others share the rest). (what comes, where)
SPOTS = [("the best token comes", ""), ("the second-best token comes", ""), ("the third-best token comes", ""), ("the tokens at ranks 4 to 7 come", ""), ("the tokens from rank 8 on come", ""),
          *(("the last allowed token comes", f" where {n} made the cut") for n in ("top_p", "min_p", "top_k")), ("the last allowed token but one comes", ""),
          *((f"the least likely tokens, {x} of the chance together, come", "") for x in ("2%", "10%", "30%")), ("the most likely tokens, up to half of the chance together, come", ""),
          ("the first of several tokens with equal scores comes", ""), ("the last of several tokens with equal scores comes", ""), *((f"the tokens with numbers from {x:,} on come", "") for x in (32768, 65536, 131072)),
          ("the tokens with an odd number come", ""), ("the tokens that were already in the answer come", ""), ("the token of the step before comes", "")]
FACTORS = (0.02, 0.2, 0.5, 0.8, 1.25, 2, 5)
POWERS = (0.5, 0.7, 0.85, 0.93, 1.07, 1.15, 1.3, 1.5)                       # one more kind: every chance raised to this power, so that all are flatter or steeper


def by_place(row, token, p, engine, old, was):
    """The returned token under the values you sent, given that it is one of the 20 shown. old: the tokens already in the answer, was: the one before.
    (log of how much better each place and factor explains it, log of its chance minus the mean of that, variance); None if the row leaves it open which tokens stay, or the token is not one of them."""
    order, lp, first, last = lined_up(row); w, upto, unseen = weights(lp, p["temperature"]); c, maybe, _, worse, by_min_p, before = kept(p, engine, lp, first, last, w, upto, unseen)
    if c != maybe: return None
    if p["top_k"] == len(lp) and worse: c = first[-1]                       # a token outside the list may have the score of the last one shown and take its place: only the better ones are judged
    j = order.index(token) if token in order else c
    if j >= c: return None
    if c == 1: return [0.0] * (len(SPOTS) * len(FACTORS) + len(POWERS)), 0.0, 0.0
    Z = upto[c]; q = [x / Z for x in w[:c]]; lq = [math.log(max(x, 1e-300)) for x in q]; R = range(c)
    end = [c - 1] if not worse and first[c - 1] == c - 1 else []; by = "top_p" if p["top_p"] < 1 and before > c else "min_p" if p["min_p"] and by_min_p == c else "top_k"
    X = [R[:1], R[1:2], R[2:3], R[3:7], R[7:], *(end if by == n else [] for n in ("top_p", "min_p", "top_k")), R[-2:-1] if c > 2 else [], *([r for r in R if 1 - upto[r] / Z <= x] for x in (0.02, 0.1, 0.3)), [r for r in R if upto[r + 1] / Z <= 0.5],
         [r for r in R if first[r] == r and min(last[r], c - 1) > r], [r for r in R if last[r] == r > first[r]], *([r for r in R if order[r] >= x] for x in (32768, 65536, 131072)), [r for r in R if order[r] % 2], [r for r in R if order[r] in old], [r for r in R if order[r] == was]]
    out = []
    for x in X:
        mass = sum(q[r] for r in x); own = j in x; out += [own * math.log(f) - math.log1p(mass * (f - 1)) for f in FACTORS]
    for g in POWERS: out.append((g - 1) * lq[j] - math.log(sum(math.exp(max(g * x, -700)) for x in lq)))
    mean = sum(map(mul, q, lq)); return out, lq[j] - mean, max(sum(a * b * b for a, b in zip(q, lq)) - mean * mean, 0.0)


def examine(answer, p, engine, T, apart=False):
    """One answer: a verdict for each token, the forbidden ones, sums of log-chances that add up over answers, and the tokens with chance 0. apart: the tokens are answers of one token each, not one after the other."""
    n = len(T); size = n * len(LEAK); counts = dict(allowed=0, forbidden=0, open=0); found = []; zero = []; old = set(); was = None; doubt = {}
    R = dict(all=[0.0] * 2 * size, own=[0.0] * n, never=[0] * n, doubt={})       # to rule out other values. all: for each value, and each share in LEAK, the sum of logs, then the number of impossible tokens
    S = dict(rows=0, never=0, skipped=0, open=0, values=[0.0] * 2 * (size - len(LEAK)), places=[0.0] * (len(SPOTS) * len(FACTORS) + len(POWERS)), fit=[0.0, 0.0], ranges=R)      # against the values you sent; the same logs minus theirs
    for step, (token, lp) in enumerate(answer):
        verdict, why = judge(Row(lp, T[0][2]["temperature"]), token, p, engine); counts[verdict] += 1; S["rows"] += 1
        if verdict == "forbidden": found.append(dict(step=step, token=token, why=why, row=lp, p=p))
        c = chances(lp, token, T, engine); logs = []; none = []
        if c[0][0] == 0: zero.append(dict(step=step, token=token, judged=verdict, row=lp))      # saved, so that it can be looked at later
        for i, (high, b, plain) in enumerate(c):                            # a value is only ever called impossible if judge() forbids the token under it; else the row is in doubt (min_p above 1 forbids all)
            q = T[i][2]
            if high == 0 and q["min_p"] <= 1 and judge(Row(lp, q["temperature"]), token, q, engine)[0] != "forbidden": c[i] = high, _, _ = None, b, plain
            if high: R["own"][i] += math.log(high)
            elif high == 0: R["never"][i] += 1
            for k in LEAK: x = (1 - k) * b + k * plain; logs.append(math.log(x) if x > 0 else 0.0); none.append(x <= 0)
        line = logs + none; R["all"] = list(map(add, R["all"], line)); who = tuple(i for i, x in enumerate(c) if i and x[0] is None)
        if who: doubt[who] = list(map(add, doubt[who], line)) if who in doubt else line      # this row does not count for these values
        if c[0][0]: own = math.log(c[0][0]); S["values"] = list(map(add, S["values"], [x - own for x in logs[len(LEAK):]] + none[len(LEAK):]))
        else: S["never"] += c[0][0] == 0; S["open"] += c[0][0] is None
        x = by_place(lp, token, T[0][2], engine, old, was)
        if x: S["places"] = list(map(add, S["places"], x[0])); S["fit"] = list(map(add, S["fit"], x[1:]))
        else: S["skipped"] += 1
        if not apart: old.add(token); was = token
    for who, line in doubt.items():
        for i in who: R["doubt"][i] = list(map(add, R["doubt"][i], line)) if i in R["doubt"] else line
    return counts, found, S, zero


def plus(x, y):
    """The sums of two answers together."""
    if isinstance(x, dict): return {k: plus(x[k], y[k]) if k in x and k in y else x[k] if k in x else y[k] for k in {**x, **y}}
    return list(map(add, x, y)) if isinstance(x, list) else x + y


def mean_log(logs, n):
    """The log of the mean of n numbers whose logs are given; those left out are 0."""
    top = max(logs, default=-math.inf); return top if top == -math.inf else top + math.log(sum(math.exp(x - top) for x in logs) / n)


def possible(x): return [a for a, none in zip(x, x[len(x) // 2:]) if none < 0.5]


def evidence(S):
    """log10 of how much better the alternatives explain the tokens than the values you sent: half of the weight for all other values, half for all places."""
    return mean_log([mean_log(possible(S["values"]), len(S["values"]) // 2), mean_log(S["places"], len(S["places"]))], 2) / math.log(10)


def fit(S):
    """Goodness of fit: (p, z). The mean log-chance of the returned tokens against its expectation, two-sided; only for a number of tokens fixed before. z below 0: unlikely tokens come too often."""
    z = S["fit"][0] / max(math.sqrt(S["fit"][1]), 1e-9); return math.erfc(abs(z) / math.sqrt(2)), z


def rule_out(parts, T):
    """Add up the answers. For each value: (tokens that it forbids, log10 of how much better the others explain the tokens). A value you did not send is compared with the other values only, at the same half of the weight."""
    S = reduce(plus, parts); R = S["ranges"]; size = len(R["all"]) // 2; m = len(LEAK); out = [(S["never"], evidence(S))]
    for i in range(1, len(T)):
        x = R["all"] if i not in R["doubt"] else list(map(sub, R["all"], R["doubt"][i])); x = x[:i * m] + x[i * m + m:size + i * m] + x[size + i * m + m:]
        out.append((R["never"][i], (mean_log(possible(x), size - m) - math.log(2) - R["own"][i]) / math.log(10)))
    return out


def best_place(S, p):
    """In words the place that explains the tokens best, if it does so better than every other value; to be named only after an accusation."""
    x = S["places"]; i = max(range(len(x)), key=x.__getitem__); f = i // len(FACTORS)
    if x[i] < max(math.log(SURE), max(possible(S["values"]), default=0)): return None
    if f >= len(SPOTS): g = POWERS[i - len(SPOTS) * len(FACTORS)]; return f"the likely tokens come too {'rarely' if g < 1 else 'often'}, as if every chance were raised to the power {g:g}"
    (what, where), c = SPOTS[f], FACTORS[i % len(FACTORS)]
    known = " (known from vLLM: when top_p drops nothing that min_p left, the last allowed token is lost)" if "min_p" in where and c < 1 and p["top_p"] < 1 else ""
    return f"{what} about {c:g} times as often as {'it' if what.endswith('comes') else 'they'} should{where}{known}"


def measure(answers, p, engine, judges, first=None):
    """Do the answers fit the values you sent, and which other values do they allow? A server that applies a value sees it ruled out with probability at most 1 in SURE, for any model, any prompts and any number of tokens;
    the goodness of fit adds 1 in SURE for the values you sent. If nothing explains the tokens, look closer between the values, and further away (without judges this is left out)."""
    errors = None
    for look in range(4):
        T = tries(p, engine, errors); parts = first if first and not look else [x[2] for x in judges.map(examine, answers, [p] * len(answers), [engine] * len(answers), [T] * len(answers), chunksize=8)]
        E = rule_out(parts, T); left = [never == 0 and x < math.log10(SURE) for never, x in E]
        if look == 0:
            S = reduce(plus, parts); chance, z = fit(S)
            sent = dict(fits=left[0] and chance >= 1 / SURE, only_fit=left[0] and chance < 1 / SURE, evidence=None if E[0][0] else round(E[0][1], 1), impossible=E[0][0], fit=chance, unlikely=z < 0, place=None if left[0] else best_place(S, p), tokens=S["rows"], skipped=S["skipped"], open=S["open"])
        if any(left) or sent["place"] or not judges: break
        errors = dict(errors or {})
        for n in {t[0] for t in T[1:]} - {"top_k"}:                         # between the neighbours of the value that fits least badly
            tried = sorted([(0, E[0])] + [(t[1], e) for t, e in zip(T, E) if t[0] == n]); axis = sorted({e for e, _ in tried} | set(FAR)); best = min(tried, key=lambda x: x[1])[0]; i = axis.index(best)
            near = [axis[max(i - 1, 0)], best, axis[min(i + 1, len(axis) - 1)]]; errors[n] = sorted({a + (b - a) * j / 5 for a, b in zip(near, near[1:]) for j in range(6)} - {0})
    values = {}
    for n in dict.fromkeys(t[0] for t in T[1:]):                            # the allowed values next to each other around the one sent, or else around the best one
        x = sorted([(0, p[n], left[0], -math.inf)] + [(t[1], t[2][n], ok, e[1]) for t, e, ok in zip(T, E, left) if t[0] == n]); ok = [(y[3], i) for i, y in enumerate(x) if y[2]]
        if not ok: values[n] = dict(sent=p[n], allowed=None, beside=None); continue
        low = high = min(ok)[1]
        while low and x[low - 1][2]: low -= 1
        while high + 1 < len(x) and x[high + 1][2]: high += 1
        values[n] = dict(sent=p[n], allowed=[x[low][1], x[high][1]], beside=[x[low - 1][1] if low else None, x[high + 1][1] if high + 1 < len(x) else None])      # beside: the next values, which are ruled out
    best = min(((e[1], t[0], t[2][t[0]]) for t, e, ok in list(zip(T, E, left))[1:] if ok), default=None)
    return dict(sent, values=values, best=best and best[1:])


def number(x): return f"{x:.4g}"


def span(v, n):
    """The allowed values in words."""
    (low, high), (under, over) = v["allowed"], v["beside"]
    if n == "top_k": under = under or 0; over = over or 0                   # the list ends where the row ends
    if under is None and over is None: return f"every value tried from {number(low)} to {number(high)}"
    if under is None: return number(high) + " or less"
    if over is None: return number(low) + " or more"
    return number(low) if low == high else f"{number(low)} to {number(high)}"


def unmeasured(m): return m["fits"] and m["skipped"] > m["tokens"] / 2


def explained(m):
    """What explains the answers, in words, after the values you sent are ruled out; only a description, another run may give another one."""
    if m["only_fit"]: return f"on average the returned tokens are {'less' if m['unlikely'] else 'more'} likely than they should be (goodness of fit, p = {m['fit']:.0e})"
    ways = [m["place"]] if m["place"] else [f"{n} {span(v, n)} (you sent {number(v['sent'])})" for n, v in m["values"].items() if v["allowed"] and not v["allowed"][0] <= v["sent"] <= v["allowed"][1]]
    if not ways and m["best"]: n, x = m["best"]; ways = [f"{n} {number(x)} (you sent {number(m['values'][n]['sent'])})"]
    return f"what explains the tokens best: {', or '.join(ways)}; or the filter itself is wrong" if ways else "no value fits: the filter itself is wrong"


def in_words(m, p, engine, forbidden=0):
    """What the answers say about one kind of traffic: (verdict, [one line for each parameter])."""
    lines = []
    if not m["fits"]: verdict = "**the values you sent are ruled out**; " + explained(m)
    elif forbidden: verdict = f"**the values you sent are ruled out: {count(forbidden, 'forbidden token')} came back**"
    else:
        verdict = f"**not measured**: {m['skipped']:,} of {m['tokens']:,} rows leave it open which tokens stay" if unmeasured(m) else "the values you sent fit"
        if m["open"] > m["tokens"] / 2: lines.append(f"other values cannot be told apart: in {m['open']:,} of {m['tokens']:,} rows tokens outside the {SHOWN} shown may stay, or one more has the score of the last one; the tokens were judged given that they are among those shown")
        else:
            for n, v in m["values"].items():
                only = v["allowed"][0] == v["allowed"][1]; out = [number(x) for x in v["beside"] if x is not None]
                lines.append(f"{n}: you sent {number(v['sent'])}; the answers allow {'only ' if only else ''}{span(v, n)}" + (f" ({' and '.join(out)} {'are' if len(out) > 1 else 'is'} ruled out)" if out else ""))
    if p["top_k"] > SHOWN: lines.append(f"top_k: {p['top_k']} cannot be measured, a row shows only {SHOWN} scores")
    if engine == "sglang": lines.append("temperature: cannot be measured, SGLang returns the row after it")
    return verdict, lines


# ---------------------------------------------------------------- the server

class Refused(Exception):
    """The server answered with an error instead of a wrong token. That is not a defect, but clients should know."""


class Server:
    def __init__(self, url, model=None, engine=None):
        self.url = url.rstrip("/")
        models = self.get("/v1/models")["data"][0]
        self.model = model or models["id"]
        self.engine, self.version = (engine, "unknown") if engine else self.find_out(models.get("owned_by", ""))

    def find_out(self, owner):
        for path in ("/server_info", "/get_server_info"):
            try:
                info = self.get(path)
                if owner == "sglang" or "mem_fraction_static" in info: return "sglang", str(info.get("version", "unknown"))
            except Exception: pass
        if owner == "sglang": return "sglang", "unknown"
        try: return "vllm", self.get("/version")["version"]
        except Exception: raise RuntimeError("this is neither a vLLM nor an SGLang server that shows its version; name it with --engine")

    def headers(self):
        key = os.environ.get("ANSWERCHECK_API_KEY")
        return {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}

    def get(self, path, read=json.loads):
        return read(urllib.request.urlopen(urllib.request.Request(self.url + path, headers=self.headers()), timeout=300).read())

    def body(self, prompt, p, n, length):
        if self.engine == "vllm":
            return "/v1/completions", dict(model=self.model, prompt=prompt, n=n, max_tokens=length, ignore_eos=True, logprobs=SHOWN, return_tokens_as_token_ids=True, repetition_penalty=1.0, **dict(p, top_k=p["top_k"] or -1))
        return "/generate", dict({"text" if isinstance(prompt, str) else "input_ids": prompt}, return_logprob=True, top_logprobs_num=SHOWN, sampling_params=dict(p, top_k=p["top_k"] or -1, n=n, max_new_tokens=length, ignore_eos=True, repetition_penalty=1.0))

    def post(self, path, body):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(self.url + path, json.dumps(body).encode(), self.headers()), timeout=3600).read())
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:300]
            if e.code in (400, 422): raise Refused(text)
            raise RuntimeError(f"the server answered {e.code}: {text}")

    def ask(self, prompt, p, n=1, length=1):
        """n answers; each is a list of (token, {token: log-probability})."""
        path, body = self.body(prompt, p, n, length)
        a = self.post(path, body)
        if self.engine == "vllm":
            number = lambda text: int(text.split(":")[1])                   # "token_id:123"
            return [[(number(t), {**{number(k): v for k, v in top.items()}, number(t): own}) for t, own, top in zip(c["logprobs"]["tokens"], c["logprobs"]["token_logprobs"], c["logprobs"]["top_logprobs"])] for c in a["choices"]]
        return [[(own[1], {**{x[1]: x[0] for x in top}, own[1]: own[0]}) for own, top in zip(c["meta_info"]["output_token_logprobs"], c["meta_info"]["output_top_logprobs"])] for c in (a if isinstance(a, list) else [a])]

    def prompt_ids(self, prompt):
        """SGLang only: the tokens of a text prompt."""
        a = self.post("/generate", dict(text=prompt, return_logprob=True, logprob_start_len=0, sampling_params=dict(max_new_tokens=1, temperature=0)))
        return [x[1] for x in a["meta_info"]["input_token_logprobs"]]

    def row(self, logprobs, p):
        return Row(logprobs, p["temperature"] if self.engine == "vllm" else 1.0)

    def steps(self):
        """What vLLM has counted so far: (engine steps, those with more than 64 tokens, generated tokens), or None if it does not show this."""
        time.sleep(0.3)                                                     # a step is counted just after its answers are sent
        try: lines = [x.rsplit(" ", 1) for x in self.get("/metrics", bytes.decode).split("\n") if x.startswith("vllm:")]
        except Exception: return None
        steps, small, tokens = (sum(float(v) for k, v in lines if k.startswith(name) and le in k) for name, le in (("vllm:iteration_tokens_total_count", ""), ("vllm:iteration_tokens_total_bucket", 'le="64.0"'), ("vllm:generation_tokens_total", "")))
        return (int(steps), int(steps - small), int(tokens)) if steps and tokens else None


# ---------------------------------------------------------------- the three parts

def batch(server, before, where, requests, answers, length):
    """Did a wave with seeds reach its batch size? reached: True, False, or None if the server does not show its counters.
    A step counts one token for each row, but also the tokens of new prompts. So with one-token answers only the generated tokens tell the rows:
    small is sure if the server generated nothing but our answers, one request of 56 at a time; large if a step had more than 64 rows on average.
    With long answers each request has one step that reads its prompt; at least 20 more steps, and 5% of all, must have had more than 64 tokens."""
    after = before and server.steps()
    if not after or after[0] <= before[0]: return dict(reached=None)
    steps, above, tokens = (y - x for x, y in zip(before, after))
    reached = tokens <= answers if where == "small" else above >= 5 and tokens > 64 * steps if length == 1 else above >= 0.05 * steps and above - requests >= 20
    return dict(reached=reached, steps=steps, above=above, tokens=tokens)


def ordinary(server, prompts, which, p, where, pool, judges, n=1):
    """Part 1: everyday requests, one kind of traffic, many at once: one answer of 200 tokens each, or n answers of one token. The answers are judged in other processes while more arrive."""
    T = tries(p, server.engine); before = server.steps() if where != "alone" else None; length = 200 if n == 1 else 1

    def one(i):
        a = server.ask(prompts[i], dict(p, seed=SEED * (i + 1)) if where != "alone" else p, n, length); a = a[0] if n == 1 else [x[0] for x in a]
        return a, judges.submit(examine, a, p, server.engine, T, n > 1)
    done = list(pool.map(one, which)); size = batch(server, before, where, len(which), n * len(which), length) if where != "alone" else None; parts = [x.result() for _, x in done]
    counts = {k: sum(x[0][k] for x in parts) for k in ("allowed", "forbidden", "open")}
    found = [dict(x, prompt=i, where=where, n=n) for i, part in zip(which, parts) for x in part[1]]
    return dict(p=p, where=where, tokens=sum(counts.values()), answers=len(which), n=n, wrong_answers=sum(bool(x[1]) for x in parts) if n == 1 else counts["forbidden"], batch=size, zero=[dict(z, prompt=i) for i, x in zip(which, parts) for z in x[3]], **counts, applied=measure([a for a, _ in done], p, server.engine, judges, [x[2] for x in parts])), found


def beside_cuts(server, prompts, rows):
    """Settings that put a likely token just inside or just outside a cut, computed from ordinary answers of the same server."""
    r = random.Random(5); out = []
    for name in ["top_p", "min_p", "top_k"] + (["min_p + top_p", "min_p + top_p + top_k"] if server.engine == "vllm" else []):
        placed = 0
        for i in r.sample(range(len(rows)), len(rows)):
            if placed == 8: break
            T = r.choice([1.0, 0.8, 0.7]); k = r.choice([1, 2, 3])           # k tokens are better than the one we place
            row = Row(rows[i], T); w = [row.weight[t] for t in row.order]
            if min(w[k - 1] - w[k], w[k] - w[k + 1]) < 1e-3 or w[k] / sum(w[:k + 1]) < 0.25: continue      # not clearly separated, or too rare
            total = sum(w[:SHOWN]) + row.unseen; before = sum(w[:k]) / total
            if name == "top_p":
                if (T < 1 and row.unseen / total > 5e-5) or before < 0.05: continue
                new = dict(inside=dict(top_p=before * (1 + BESIDE)), outside=dict(top_p=before * (1 - BESIDE)))
            elif name == "min_p": new = dict(inside=dict(min_p=w[k] * (1 - BESIDE)), outside=dict(min_p=w[k] * (1 + BESIDE)))
            elif name == "top_k": new = dict(inside=dict(top_k=k + 1), outside=dict(top_k=k))
            else:                                                           # min-p leaves k + 1 tokens, top-p must drop none of them
                if w[k + 1] > 0.7 * w[k]: continue
                new = dict(inside=dict(min_p=math.sqrt(w[k] * w[k + 1]), top_p=0.95, **(dict(top_k=40) if name.endswith("top_k") else {})))      # top-k 40 removes nothing, but engines may take another path
            if any(v > 1 for d in new.values() for f, v in d.items() if f != "top_k"): continue
            placed += 1
            out += [dict(name=name, side=side, prompt=i, token=row.order[k], p=dict(OFF, temperature=T, **d)) for side, d in new.items()]
    return out


def chance_of(server, s, row):
    """The chance of the placed token under the parameters of the request; 0 if this row does not surely allow it."""
    if s["token"] not in row.logprobs or judge(row, s["token"], s["p"], server.engine)[0] != "allowed": return 0.0
    return row.weight[s["token"]] / sum(row.weight[t] for t in row.top if judge(row, t, s["p"], server.engine)[0] != "forbidden")


def at_most(came, chances):
    """The chance that a token comes `came` times or fewer, if each copy returns it with its own chance (Poisson-binomial)."""
    p = [1.0] + [0.0] * came
    for q in chances:
        for i in range(came, 0, -1): p[i] += q * (p[i - 1] - p[i])
        p[0] *= 1 - q
    return sum(p)


def due_and_came(server, s, answers):
    """For the placed token: its chance in each copy whose row surely allows it, and how often it came there."""
    x = [(chance_of(server, s, server.row(lp, s["p"])), token == s["token"]) for ((token, lp),) in answers]
    return [q for q, _ in x if q], sum(hit for q, hit in x if q)


def judge_beside(server, settings, answers):
    """A setting is wrong if a forbidden token came back, or if the placed token is allowed and came far less often than it was due."""
    found = []; unclear = 0; refused = {}; placed = {}
    for s, copies in zip(settings, answers):
        if isinstance(copies, Refused): refused[NAMES[s["name"]] + " with a seed" * ("seed" in s["p"])] = str(copies); continue
        s = dict(s, n=len(copies)); forbidden = []
        for ((token, lp),) in copies:
            verdict, why = judge(server.row(lp, s["p"]), token, s["p"], server.engine)
            if verdict == "forbidden": forbidden.append(dict(token=token, why=why, row=lp))
        if forbidden: found.append(dict(s, times=len(forbidden), **{k: forbidden[0][k] for k in ("why", "row")}, returned=forbidden[0]["token"]))
        if s["side"] == "outside": continue
        q, came = due_and_came(server, s, copies); a, b = placed.setdefault(s["name"], ([], [])); a += q; b.append(came)
        if forbidden: continue
        if at_most(came, q) <= RARE: found.append(dict(s, lost=len(q), came=came, due=sum(q), row=copies[0][0][1]))
        elif at_most(0, q) > RARE: unclear += 1                             # the scores moved, so that not even a token that never comes would tell
    return dict(settings=len(settings), wrong=len(found), unclear=unclear, placed={k: dict(came=sum(b), due=sum(a)) for k, (a, b) in placed.items()}), found, refused


def penalty(p, times): return p["presence_penalty"] + p["frequency_penalty"] * times if times else 0.0


def not_best(answer, p):
    """vLLM returns the row before the penalties. The first step whose token is not the best one after them: (step, token, row, best token, difference)."""
    seen = {}
    for step, (token, lp) in enumerate(answer):
        after = {t: x - penalty(p, seen.get(t, 0)) for t, x in lp.items()}; best = max(after, key=after.get)
        if after[token] < after[best] - 1e-3: return step, token, lp, best, after[best] - after[token]
        seen[token] = seen.get(token, 0) + 1


def penalties(server, prompts, pool):
    """Greedy answers with presence and frequency penalties. The returned token must be the best one of its row after the penalties.
    SGLang returns the row with the penalties already in it, so a second plain request says what it was before."""
    r = random.Random(3); found = []
    jobs = [(i, dict(OFF, temperature=0.0, presence_penalty=r.choice([0, 0.9, 1.7]), frequency_penalty=r.choice([0.5, 1.3]))) for i in range(64)]
    answers = list(pool.map(lambda j: server.ask(prompts[j[0]], j[1], length=40)[0], jobs))

    def one(job):
        (i, p), a = job; seen = {}; wrong = checked = 0
        if server.engine == "vllm":
            x = not_best(a, p)
            if x: found.append(dict(prompt=i, step=x[0], token=x[1], p=p, row=x[2], why=f"after the penalties token {x[3]} scores {x[4]:.4g} more than the returned one"))
            return int(bool(x)), 1
        ids = server.prompt_ids(prompts[i])
        for step, (token, lp) in enumerate(a):
            if step in (1, 2, 9, 30):
                plain = server.ask(ids + [t for t, _ in a[:step]], OFF)[0][0][1]
                both = [t for t in lp if t in plain]; new = [t for t in both if t not in seen]; old = [t for t in both if t in seen]
                if new and old:
                    base = max(new, key=plain.get); checked += 1             # compared with a token that has no penalty
                    off, worst = max((abs((lp[t] - lp[base]) - (plain[t] - plain[base]) + penalty(p, seen[t])), t) for t in old)
                    if off > 0.4:
                        wrong += 1; times = seen[worst]; got = (plain[worst] - plain[base]) - (lp[worst] - lp[base])
                        found.append(dict(prompt=i, step=step, token=worst, p=p, row=lp, why=f"token {worst} was generated {times} time(s), so it must lose {penalty(p, times):.3g}; it lost {got:.3g}"))
            seen[token] = seen.get(token, 0) + 1
        return wrong, checked

    done = list(pool.map(one, zip(jobs, answers)))
    return dict(checked=sum(c for _, c in done), wrong=sum(w for w, _ in done), unit="answers" if server.engine == "vllm" else "steps"), found


# ---------------------------------------------------------------- symptoms

# vLLM chooses the sampling kernel by the batch: a fused one if no request has a seed or is greedy; else one for up to 64 rows and another one above.
# So the same requests are also sent with seeds: one request with 56 answers stays below 64 rows, 160 answers or 150 requests at once go above.
PLACES = dict(alone="alone", small="with a seed, up to 64 rows", large="with a seed, more than 64 rows")
ACTIVE = {"top_p": lambda p: p["top_p"] < 1, "min_p": lambda p: p["min_p"] > 0, "top_k": lambda p: 0 < p["top_k"] <= SHOWN,       # is this filter, or group of filters, at work?
          "min_p + top_p": lambda p: p["min_p"] > 0 and p["top_p"] < 1 and not p["top_k"], "min_p + top_p + top_k": lambda p: p["min_p"] > 0 and p["top_p"] < 1 and p["top_k"] > 0}
PENALTY = "presence or frequency penalty"
CUT = "requests beside a cut"


def values(p): return ", ".join(f"{k} {number(p[k])}" for k in ("temperature", "top_p", "min_p", "top_k") if p[k] != OFF[k] or k == "temperature")


def symptoms(r):
    """What was seen, not why: {(filter, kind, surroundings, traffic): dict(seen, not_seen, says)}. Kinds: forbidden (such tokens came back), lost (allowed tokens came too rarely),
    ruled out (the values sent, without a forbidden token), wrong (penalties). One traffic may show several."""
    R, F, out = r["counts"], r["findings"], {}
    seen_in = lambda what, where, n="": what + (f" ({'; '.join(x for x in (n, PLACES[where] if where != 'alone' else '') if x)})" if n or where != "alone" else "")

    def put(what, kind, where, traffic, seen, says=""): out[what, kind, where, traffic] = dict(seen=seen, not_seen=[], says=says)
    for o in R["ordinary"]:
        text = "ordinary traffic with " + values(o["p"]); filters = [x["why"].split()[0] for x in F["ordinary"] if x["p"] == o["p"] and x["where"] == o["where"]]
        for f in dict.fromkeys(filters): put(f, "forbidden", o["where"], values(o["p"]), seen_in(text, o["where"], count(filters.count(f), "token")))
        if not o["applied"]["fits"] and not o["forbidden"]: put("values", "ruled out", o["where"], values(o["p"]), seen_in(text, o["where"]), explained(o["applied"]))
    for where in PLACES:
        found = [(x["name"], "lost") if "lost" in x else (x["why"].split()[0], "forbidden") for x in F.get(where, [])]
        for what, kind in dict.fromkeys(found): put(what, kind, where, CUT, seen_in(count(found.count((what, kind)), "setting") + " beside a cut", where))
    if F["penalties"]: put(PENALTY, "wrong", "alone", PENALTY, f"{count(R['penalties']['wrong'], R['penalties']['unit'][:-1])} of {R['penalties']['checked']}")
    for (what, kind, where, _), s in out.items():                           # counter-evidence: traffic in the same surroundings that used the filter and is right
        if what in ACTIVE: s["not_seen"] = [seen_in("ordinary traffic with " + values(o["p"]), where) for o in R["ordinary"] if o["where"] == where and o["applied"]["fits"] and not o["forbidden"] and not unmeasured(o["applied"]) and (not o["batch"] or o["batch"]["reached"] is not False) and ACTIVE[what](o["p"])]
    return out


def headline(what, kind):
    if kind == "ruled out": return "the values you sent are ruled out, without a forbidden token"
    if kind == "lost" and "+" in what: return f"min_p together with top_p{' and top_k' if 'top_k' in what else ''} loses the last allowed token"
    return f"{what} " + dict(forbidden="lets forbidden tokens through", lost="drops allowed tokens", wrong="is applied wrongly")[kind]


def explain(found, engine):
    """Symptoms in words, one line for each; the same symptom in several surroundings is one line."""
    groups = {}; lines = []; a, b = ("min_p + top_p", "lost"), ("min_p + top_p + top_k", "lost")
    for k, s in found.items(): groups.setdefault((k[0] if k[1] != "ruled out" else k[3], k[1]), {})[k[2:]] = s
    both = a in groups and b in groups and groups[a].keys() == groups[b].keys()
    for (what, kind), places in groups.items():
        if both and (what, kind) == b: continue                             # the same with and without top_k: one line
        where = {k[0] for k in places}; all_seen = [*places.values(), *(groups[b].values() if both and (what, kind) == a else [])]
        who = "requests with " + ("presence_penalty or frequency_penalty" if kind == "wrong" else what.replace(" + ", " and ")) + ((", with or without top_k" if both else ", without top_k") if (what, kind) == a else "")
        size = "" if len(where) > 1 else " of up to 64 rows" if "small" in where else " of more than 64 rows"
        batch = f", in a batch{size} in which any request has a seed (a greedy request can have the same effect)" if "alone" not in where else ", in batches without a seed" if engine == "vllm" and where == {"alone"} and any("beside a cut" in s["seen"] for s in all_seen) else ""
        not_seen = "; ".join(dict.fromkeys(x for s in all_seen for x in s["not_seen"])); says = "; ".join(dict.fromkeys(s["says"] for s in all_seen if s["says"]))
        lines.append(f"- {headline(what, kind)}. Affected: {who}{batch}. Seen in {'; '.join(s['seen'] for s in all_seen)}." + (f" Not seen in {not_seen}." if not_seen else "") + (f" {says[0].upper()}{says[1:]}." if says else ""))
    return lines


def tested(r, where, traffic):
    """Did result r test this traffic in these surroundings?"""
    R = r["counts"]; waves = [R[where]] if traffic == CUT and where in R else [o for o in R["ordinary"] if o["where"] == where and values(o["p"]) == traffic]
    return traffic == PENALTY or any(not x["batch"] or x["batch"]["reached"] is not False for x in waves)


def only_in(a, b):
    """What result a shows and result b does not."""
    B = symptoms(b); return [f"- {headline(*k[:2])}: {s['seen']}{'' if tested(b, *k[2:]) else ' (the other run did not test this)'}" for k, s in symptoms(a).items() if k not in B] + [f"- the server refuses {k}" for k in a["refused"] if k not in b["refused"]]


# ---------------------------------------------------------------- the report

def table(row, returned, p, engine):
    r = Row(row, p["temperature"] if engine == "vllm" and p["temperature"] else 1.0); lines = ["| Token | Log-probability in the row | Relative to the best, at this temperature | |", "|---|---|---|---|"]
    for t in r.order[:max(6, min(len(r.order), r.order.index(returned) + 2 if returned in r.order else 6))]:
        lines.append(f"| {t} | {row[t]:.4f} | {r.weight[t]:.6f} | {'**returned**' if t == returned else ''} |")
    return "\n".join(lines)


def curl(server, x, prompt, n, length):
    """A command that sends the request and counts the tokens that came last."""
    path, body = server.body(prompt, x["p"], n, length); quoted = json.dumps(body).replace("'", "'\\''"); key = ' -H "Authorization: Bearer $ANSWERCHECK_API_KEY"' if os.environ.get("ANSWERCHECK_API_KEY") else ""
    last = "c['logprobs']['tokens'][-1] for c in a['choices']" if server.engine == "vllm" else "c['output_ids'][-1] for c in (a if isinstance(a, list) else [a])"
    return f"Repeat it:\n\n```bash\ncurl -s {server.url}{path} -H 'Content-Type: application/json'{key} -d '{quoted}' \\\n" + "  | python3 -c \"import json, sys, collections; a = json.load(sys.stdin); print(collections.Counter(" + last + ").most_common())\"\n```\n\nWe sent this once more: "


def count(n, word): return f"{n:,} {word}{'' if n == 1 else 's'}"


def sections(F):
    """The findings beside a cut as the report shows them: (part, setting, lost, findings, those not shown before)."""
    told = set()
    for part in PLACES:
        groups = {}
        for x in F.get(part, []): groups.setdefault((x["name"], "lost" in x), []).append(x)
        for (name, lost), xs in groups.items():
            key = lambda x: (x["name"], x["side"], x["prompt"], lost); fresh = [x for x in xs if key(x) not in told]; told |= set(map(key, xs)); yield part, name, lost, xs, fresh


def shows(server, x, answers):
    """Do these answers show the finding? What came back, in words, or None."""
    if "lost" in x:
        q, came = due_and_came(server, x, answers)
        return f"token {x['token']} should come about {sum(q):.0f} times in {len(answers)} answers; it came {count(came, 'time')}" if at_most(came, q) <= 1 / SURE else None
    bad = [token for ((token, lp),) in answers if judge(server.row(lp, x["p"]), token, x["p"], server.engine)[0] == "forbidden"]
    return f"{count(len(bad), 'forbidden token')} in {len(answers)} answers (token {', '.join(map(str, dict.fromkeys(bad)))})" if bad else None


def commands(server, prompts, F):
    """For each section a command that repeats the finding. Each is sent here once more, and printed only if the finding shows again."""
    out = {}; none = "We sent the request once more, and the finding did not show. So there is no command to repeat it."
    for part, name, lost, _, fresh in sections(F):
        if not fresh: continue
        x = fresh[0]; prompt = prompts[x["prompt"]]
        try: says = shows(server, x, server.ask(prompt, x["p"], n=x["n"]))
        except Exception: says = None
        out[part, name, lost] = curl(server, x, prompt, x["n"], 1) + says + "." if says else none
    if F["penalties"] and server.engine == "sglang": out["penalties"] = "One request cannot show this: its row has to be compared with that of a plain request. So there is no command to repeat it."
    elif F["penalties"]:
        x = F["penalties"][0]; prompt = prompts[x["prompt"]]
        try: again = not_best(server.ask(prompt, x["p"], length=x["step"] + 1)[0], x["p"])
        except Exception: again = None
        out["penalties"] = curl(server, x, prompt, 1, x["step"] + 1) + f"output token {again[0] + 1} was token {again[1]}, but after the penalties token {again[3]} scores {again[4]:.4g} more." if again and again[0] == x["step"] else none
    return out


def report(server, now, old=None, commands={}):
    R, F, refused = now["counts"], now["findings"], now["refused"]; engine = server.engine; L = []; add = L.append
    waves = [(f"ordinary traffic {PLACES[o['where']]}: {values(o['p'])}", o["batch"]) for o in R["ordinary"] if o["batch"]] + [(f"requests beside a cut, {PLACES[w]}", R[w]["batch"]) for w in PLACES if w in R and R[w]["batch"]]
    add(f"# {'WRONG' if now['wrong'] else 'NOTHING WRONG FOUND'}{', some parts not tested' if any(b['reached'] is False for _, b in waves) else ''}: {engine} {server.version}, model {server.model}\n")
    if now["wrong"]: add("**What is wrong:**\n\n" + "\n".join(explain(symptoms(now), engine)) + "\n")
    if old:
        for title, lines in ((f"Seen now, not in the old result ({old['engine']} {old['version']}, model {old['model']})", only_in(now, old)), ("Seen in the old result, not now", only_in(old, now))): add(f"**{title}:**" + ("\n\n" + "\n".join(lines) + "\n" if lines else " nothing\n"))
        add("Not seen is not a proof that it is right: an error that comes rarely, or only in some batches, may be missing in one run.\n")
    add("Every token was judged against the log-probabilities that the server itself returned for the same step.\n")

    def sure(b, wrong, text):
        """The last column of the table; 0 wrong says little if the batch size was not reached."""
        if not b or b["reached"]: return text
        if b["reached"] is None: return text + "; batch size not known"
        return text + "; not the batch size we wanted" if wrong else "**not tested**: not the batch size we wanted, see below"
    add("| Part | Checked | Wrong |\n|---|---|---|")
    for o in R["ordinary"]:
        wrong = o["forbidden"] or not o["applied"]["fits"]; text = f"{count(o['forbidden'], 'forbidden token') + ' in ' + count(o['wrong_answers'], 'answer') if o['forbidden'] else 'no forbidden token'}; {'**values ruled out**' if wrong else 'values not measured' if unmeasured(o['applied']) else 'values fit'}"
        add(f"| Ordinary traffic{'' if o['where'] == 'alone' else ' ' + PLACES[o['where']]}: {values(o['p'])} | {o['tokens']:,} tokens in {o['answers']} answers{'' if o['n'] == 1 else ' x ' + str(o['n'])} | {sure(o['batch'], wrong, text)} |")
    for where in PLACES:
        if where in R: add(f"| Requests beside a cut{'' if where == 'alone' else ', ' + PLACES[where]} | {count(R[where]['settings'], 'setting')}, {R[where]['copies']} answers each | {sure(R[where]['batch'], R[where]['wrong'], count(R[where]['wrong'], 'setting'))} |")
    q = R["penalties"]; add(f"| Presence and frequency penalty, greedy | {count(q['checked'], q['unit'][:-1])} | {count(q['wrong'], q['unit'][:-1])} |\n")
    if any(b["reached"] is not None for _, b in waves): add("Batch size, from the server's own counters (a step counts one token for each row, and also the tokens of new prompts):\n\n" + "\n".join(f"- {name}: {count(b['steps'], 'engine step')}, {b['above']:,} with more than 64 tokens; {b['tokens'] / b['steps']:.1f} rows a step on average{'' if b['reached'] else ' - **other requests ran at the same time**' if 'up to 64' in name else ' - **too few steps surely had more than 64 rows**'}" for name, b in waves if b["reached"] is not None) + "\n")
    elif waves: add("Batch size not known: the server does not show its counters at /metrics.\n")
    add(f"Not judged: {count(sum(o['open'] for o in R['ordinary']), 'ordinary token')} too close to a cut; {count(sum(R[w]['unclear'] for w in PLACES if w in R), 'setting')} beside a cut whose scores moved too far between two requests. Time: {now['seconds']:.0f} s.\n")
    add("## Which values did the server apply?\n"); add(f"The row gives the chance of every token. Two tests, the same for every server, say whether the tokens come as often as they should. First, the values you sent are ruled out when the alternatives explain the tokens {SURE:,} times better on average; half of the weight is on other values, half on places among the allowed tokens (the best, the last, the least likely, those with high numbers and so on come too often or too rarely). Second, the mean log-chance of the tokens is compared with its expectation (goodness of fit, two-sided). Each test accuses a right server at most once in {SURE:,} checks of one kind of traffic (the second one nearly so: it uses the normal distribution), so the risk is 2 in {SURE:,} for each of the {len(R['ordinary'])} kinds below. What explains the tokens best is looked for only after that; it is a description, not a proof.\n")
    for o in R["ordinary"]: verdict, lines = in_words(o["applied"], o["p"], engine, o["forbidden"]); add(f"- {values(o['p'])}{'' if o['where'] == 'alone' else ', ' + PLACES[o['where']]}: {verdict}." + "".join(f"\n  - {x}" for x in lines))
    add(""); shown = set()
    for x in F["ordinary"]:
        kind = (values(x["p"]), x["where"])
        if kind in shown: continue
        shown.add(kind); add(f"## Ordinary traffic returned forbidden tokens ({PLACES[x['where']]})\n"); add(f"Parameters: {kind[0]}. Example: prompt {x['prompt']}, {'output token ' + str(x['step'] + 1) if x['n'] == 1 else 'answer ' + str(x['step'] + 1) + ' of ' + str(x['n'])}. **{x['why']}.**\n"); add(table(x["row"], x["token"], x["p"], engine) + "\n")
    for part, name, lost, xs, fresh in sections(F):
        again = len(xs) - len(fresh); add(f"## {NAMES[name]} ({PLACES[part]}): {'an allowed token comes too rarely or never' if lost else 'forbidden tokens come back'}\n")
        text = f"{len(xs)} of {sum(s['name'] == name for s in R['settings'])} settings" + (f"; {again if fresh else 'all'} of them {'is' if again == 1 and fresh else 'are'} already shown above" if again else "") + "."
        if not fresh: add(text + "\n"); continue
        x = fresh[0]; add(text + (f" Example: token {x['token']} is allowed. It came {count(x['came'], 'time')} in {x['n']} tries, about {x['due']:.0f} were due." if lost else f" Example: token {x['returned']} came {count(x['times'], 'time')} in {x['n']} tries. **{x['why']}.**") + "\n")
        add(table(x["row"], x["token"] if lost else x["returned"], x["p"], engine).replace("**returned**", f"**came {count(x['came'], 'time')}**" if lost else "**returned**") + "\n"); add(commands.get((part, name, lost), "") + "\n")
    if F["penalties"]:
        x = F["penalties"][0]; add("## Presence or frequency penalty is applied wrongly\n"); add(f"Presence {x['p']['presence_penalty']}, frequency {x['p']['frequency_penalty']}, greedy. Example: prompt {x['prompt']}, output token {x['step'] + 1}. **{x['why']}.**\n"); add(commands.get("penalties", "") + "\n")
    if refused: add("## Refused by the server\n"); [add(f"- {k}: {v}") for k, v in refused.items()]; add("\nThe client gets an error, so this is not counted as wrong. Check whether your clients send these.\n")
    add("## Not checked\n"); add("Whether the log-probabilities themselves are right (weights, attention, cache, quantization), seeds, repetition penalty, stop rules, tools and structured output" + (", and the temperature, because SGLang returns the row after it" if engine == "sglang" else "") + ".")
    return "\n".join(L)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("--url", required=True); a.add_argument("--model", help="default: the first one the server lists"); a.add_argument("--engine", choices=["vllm", "sglang"], help="default: found out from the server"); a.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.txt"), help="one prompt per line, at least 200; your own traffic is best"); a.add_argument("--out", default="answercheck_out"); a.add_argument("--parallel", type=int, default=256, help="requests at once")
    a.add_argument("--old", metavar="result.json", help="an earlier result, for example of the version in production: the report then also lists what is seen in only one of the two")
    for k, v in dict(temperature=0.7, top_p=0.8, min_p=0.0).items(): a.add_argument("--" + k.replace("_", "-"), type=float, default=v, help="ordinary traffic, first kind: your own values")
    a.add_argument("--top-k", type=int, default=20, help="the same; above 20 more tokens stay undecided"); a.add_argument("--processes", type=int, default=min(16, os.cpu_count() or 1), help="for judging the answers"); a = a.parse_args(); t0 = time.time()
    if not 0 < a.temperature <= 1: raise RuntimeError("--temperature goes from above 0 to 1: above 1, 20 log-probabilities do not bound the rest")
    result = os.path.join(a.out, "result.json"); old = json.load(open(a.old, encoding="utf-8")) if a.old else None
    if old and os.path.realpath(a.old) == os.path.realpath(result): raise RuntimeError("--out would overwrite the old result; name another folder")
    prompts = [l.rstrip("\n") for l in open(a.prompts, encoding="utf-8") if l.strip()]
    if len(prompts) < 200: raise RuntimeError(f"{a.prompts} has {len(prompts)} prompts, at least 200 are needed")
    server = Server(a.url, a.model, a.engine)
    traffic = [dict(OFF, temperature=a.temperature, top_p=a.top_p, top_k=max(a.top_k, 0), min_p=a.min_p), dict(OFF, temperature=1.0, top_p=0.95), dict(OFF, temperature=0.7, min_p=0.05, top_p=0.95, top_k=40), dict(OFF, temperature=0.2, top_p=0.8),
               dict(OFF), dict(OFF, temperature=0.7, top_k=10), dict(OFF, temperature=1.2, min_p=0.1)]      # some faults change only traffic without a filter, with one filter, or above temperature 1
    now = dict(format=FORMAT, engine=server.engine, version=server.version, model=server.model, prompts=hashlib.sha256("\n".join(prompts).encode()).hexdigest(), traffic=traffic)
    for k, words in dict(format="was made by another version of this tool", engine="is from another engine", prompts="used other prompts", traffic="used other parameters for ordinary traffic").items():
        if old and old.get(k) != now[k]: raise RuntimeError(f"the old result {words}, so it cannot be compared; without --old the check runs")
    print(f"{server.engine} {server.version}, {server.model}, {len(prompts)} prompts", flush=True); R = dict(ordinary=[]); F = dict(ordinary=[]); refused = {}
    pool = ThreadPoolExecutor(a.parallel); vllm = server.engine == "vllm"; judges = ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("spawn"))

    def try_ask(s, n):
        try: return server.ask(prompts[s["prompt"]], s["p"], n=n)
        except Refused as e: return e

    def try_ordinary(i, where, which, pool, n=1):
        try: o, found = ordinary(server, prompts, which, traffic[i], where, pool, judges, n); R["ordinary"].append(o); F["ordinary"] += found
        except Refused as e: refused[f"ordinary traffic with {values(traffic[i])}{'' if where == 'alone' else ', ' + PLACES[where]}"] = str(e)
    print("1 of 3: ordinary traffic of seven kinds" + ", two of them also with seeds" * vllm, flush=True)
    for i in range(len(traffic)): try_ordinary(i, "alone", range(i % 3, len(prompts), 3), pool)
    if vllm: try_ordinary(2, "large", range(2, len(prompts), 3), pool); try_ordinary(3, "large", range(len(prompts)), ThreadPoolExecutor(16), DRAWS)
    print("2 of 3: requests beside a cut" + ", alone and with seeds" * vllm, flush=True); rows = [x[0][0][1] for x in pool.map(lambda x: server.ask(x, OFF), prompts)]; R["settings"] = S = beside_cuts(server, prompts, rows)
    for w, where in enumerate(PLACES if vllm else ["alone"]):
        n = COPIES[where]; before = server.steps() if w else None
        if where == "alone": answers = list(pool.map(lambda s: try_ask(s, n), S))
        else: S = [dict(s, p=dict(s["p"], seed=SEED * (1000 * w + i))) for i, s in enumerate(R["settings"])]; answers = [try_ask(s, n) for s in S]      # one request at a time
        size = batch(server, before, where, len(S), sum(len(x) for x in answers if isinstance(x, list)), 1) if w else None
        R[where], F[where], no = judge_beside(server, S, answers); R[where].update(copies=n, batch=size); refused.update(no)
    print("3 of 3: penalties", flush=True)
    try: R["penalties"], F["penalties"] = penalties(server, prompts, pool)
    except Refused as e: R["penalties"], F["penalties"] = dict(checked=0, wrong=0, unit="answers"), []; refused["penalties"] = str(e)
    if not R["ordinary"]: raise RuntimeError("the server refused all ordinary traffic: " + str(refused))
    tried = commands(server, prompts, F); now = dict(now, seconds=time.time() - t0, counts=R, findings=F, refused=refused); found = symptoms(now); now.update(wrong=bool(found), causes=[dict(s, filter=f, kind=k, where=w, traffic=t) for (f, k, w, t), s in found.items()])
    text = report(server, now, old, tried); os.makedirs(a.out, exist_ok=True); open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write(text + "\n"); json.dump(now, open(result, "w", encoding="utf-8")); print("\n" + text.split("\n## ")[0]); print("Full report:", os.path.join(a.out, "report.md")); return int(now["wrong"])


if __name__ == "__main__":
    try: sys.exit(main())
    except Exception as e: print("The check did not run:", e, file=sys.stderr); sys.exit(2)
