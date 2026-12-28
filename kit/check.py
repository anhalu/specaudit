#!/usr/bin/env python3
"""Did every request get the sampling values it asked for? One command, one page.

    python3 check.py http://127.0.0.1:8000 [--defaults defaults.json]        sends its own requests to a server, about 2 minutes with a small model
    python3 check.py http://127.0.0.1:8000 --text-only                       the same for a server that returns no log-probabilities, about 1 minute
    python3 check.py --log answers.jsonl [--defaults defaults.json]          reads answers that were saved before, and sends nothing

Three kinds of evidence, each with its own share of the risk; one of them is enough for WRONG, and the page says for each finding which one shows it:
- text   requests that must mean the same get the same answer, and tokens come as often as they should, where the chances are known from the answers alone. No log-probabilities. (pathself2.py and pathself.py; needs numpy)
- rows   next to each token a server can return the 20 best log-probabilities of that very step. These and the declared values (temperature, top_p, top_k, min_p, penalties, bias, lists) say which tokens could come, and how often.
- draws  the same rows, another question: is every token drawn on its own, with a good random number?
Two groups of rows ask for three answers in one request (n) and judge the later ones: a server can lose a value in all answers but the first.
So the answers themselves show which values were applied: no second server, no weights, no special flags. Beside this file: pathself.py, pathself2.py, more.py, prompts.txt. Without numpy the text is left out, and the page says so.

The page (also in <out>/report.md): the verdict of each kind of evidence; what is wrong; for each endpoint what was asked and what was applied; what this run could not judge. <out>/check.json holds everything for
programs, <out>/answers.json.gz and <out>/text.json.gz the answers. An endpoint whose answers are mostly empty
texts (a model that spends its tokens on hidden thinking) is not judged by the text; if it gives no rows either, the first line names it: NOTHING WRONG (not judged: responses). Exit code: 0 nothing wrong, 1 something is wrong, 2 the check did not run or could judge nothing.

--defaults: the server's default sampling values, as JSON or a JSON file, such as {"temperature": 0.6, "top_k": 20}; {} for a server started with --generation-config vllm. Without it: generation_config.json of the
model, if its folder can be read here (not with --log). A server that needs a key: put it into the environment variable ANSWERCHECK_API_KEY.

--tokenizer FOLDER: for a front end of vLLM that has no /tokenize, such as NVIDIA Dynamo: the model's tokenizer files (tokenizer.json, tokenizer_config.json, the chat template; needs the package transformers). The server must count
the same prompt tokens, or the check stops. What else such a front end does differently is found from its refusals: fields that are no sampling values are left out, and an endpoint that gives 5 to 19 log-probabilities is judged with these.
The page says so (class Front).
--chat-encoding FILE, with --tokenizer: for a model whose tokenizer files have no chat template, such as DeepSeek-V4: the Python file with encode_messages(messages, thinking_mode="thinking" or "chat") that comes with the model.
The file is executed here, so give only a file you trust. The same count of prompt tokens is asked for.

SGLang: only the text, and only what its chat endpoint has: each value left out against written out, stop tokens and the JSON schema. Fields it lacks are not asked, and the page lists them. Its rows come after temperature and penalties; for them save answers
of /generate and use --log.

--log: JSON Lines (or one JSON list), also .gz. Each line: {"request": the body that was sent, "response": the answer that came back}, and if known "endpoint" (completions, chat, batch, responses or generate), "start" and
"end" in seconds. The requests must ask for 5 to 20 log-probabilities (20 show the most), and /v1/completions also for "return_tokens_as_token_ids": true.

HOW SURE. A right server is accused at most about once in 1,000 runs with its own requests. Of this 1: 0.4 for the text, 0.4 for the rows, 0.05 for the draws, 0.05 for the shares of the tokens, 0.05 for Responses against chat (PART).
- text: each test counts with the number of tests; half of the risk for the comparisons at four endpoints, half for the rest. A token outside allowed_token_ids: never on a right server.
  Boards (lists of tokens whose chances are known from text) need scores that hold still. If the greedy questions that measure them, or repeated prompts in the rows, show that the scores of the same prompt move, no board is judged;
- rows, a forbidden token, or a greedy token that is not the best one after bias and penalties: never, up to rounding (rows beside a cut, or with equal scores at a cut, are not judged; the row alone decides that). Log-probabilities are
  rounded sums: where bans, bias or penalties leave the tokens of a row less than 0.1% of the chance, the weight of the tokens that the row does not show is not known, and nothing is concluded from it (THIN, law());
- rows, sampled answers: three evidences, each a number that a right server pushes above x with a chance of at most 1 / x, whatever the number of tokens. Half of the weight: how much better other values explain the tokens of
  the group. A quarter each: whether the tokens come as often as their chances say at every place among the allowed ones, over all answers of the group, and in one answer alone. A group is accused when the weighted mean is
  at least 100,000 and at least 1,111 times the number of groups; above 10 it is undecided and asked again, up to three times in all, and the evidences are multiplied. A later round accuses by itself only by tokens that cannot come;
- rows, an allowed token that never comes: only when that has a chance below 1 in 10 million, divided by the number of groups;
- draws: one such number for the whole run, over the sampled requests without penalties and lists; accused at 20,000 to 1;
- shares (portions() here, shares() and same_place() in more.py): about 116,000 tokens at temperature 1 and top_k 5. A small shift of the chances is no wrong value, and no other group has enough tokens to show it. 80 long answers show
  shifts that go the same way everywhere; 8 other prompts, each asked 3,000 times for 4 tokens, show shifts that go another way in each place. One such number, whose mean on a right server is at most 1 at every token; above 10 to 1 all is asked again with other prompts,
  up to three rounds; accused at 20,000 to 1 for the product of the rounds, if the last one alone says at least 10 to 1 (proof in more.py).
  A change of 2% is found;
- stop tokens, stop strings, a JSON schema (ends() in more.py): the answer itself breaks the request, for example a stop token in the middle, or JSON that ended by itself and does not fit the schema. A right server never does this; it is
  accused after two such answers, one of them asked afresh. So these tests cost nothing of the 1. One exception: that a stop token waits until the JSON is complete is promised by the backend xgrammar, not by all backends; it counts only if
  --defaults names that backend ("structured_outputs_backend": "xgrammar"), else the page reports it and the exit code stays;
- Responses against chat (apart() in more.py), only if Responses returns no log-probabilities: how long the greedy answer stays the same with a value and without it, at both endpoints. If the value works at both, or at neither, each endpoint
  is as likely as the other to have the longer one, question by question: a sign test, and no need for two equal answers.
ONE RULE FOR ALL TESTS, on top of these bars: WRONG needs two sets of requests that do not share an answer (settle()). Either two findings, or one that shows again in fresh requests of its own: they alone must speak against the server with at
least 10 to 1 while the product of all rounds is above the bar, or show a token that cannot come once more. What stands alone is told as suspicious and not counted. This only takes accusations away. It helps against an accident, not against
a wrong assumption, which would come back in the repeat. With --log nothing can be asked again, so the rule does not apply there.
Each accused group is asked once more with fresh requests. A group accused only by tokens that cannot come, all in one answer, and named by their text (Responses), or fewer
than 3 of them with penalties, is accused only if it shows again (lonely()). Responses names tokens by their text; rows with pieces of characters, which have no text of their own, are not judged (unclear()). One assumption: the repetition penalty works on scores before normalization, which no row shows. Their size is measured on this server (see
scale()), with a factor of 3 on both sides, and 3 rows must agree.
With --log: a right server is accused with a chance of at most 1.1 in 1,000 for each kind of request (1 for other values, at any time while the answers are read in the order in which they started; 0.1 for the goodness of
fit over all of them), and never by a forbidden token. The goodness of fit speaks only when the variances of the log-chances add up to FLOOR; the page says for how many kinds they do not. Of the sampled requests of one kind that share a seed only the first counts for this; in the others only forbidden tokens are looked for (same_noise()). Sampled answers with a presence or frequency penalty, which may stand in the server's defaults, are judged once at the end, 1 in 1,000, and only if tokens are named by number."""
import argparse, gzip, json, math, multiprocessing, os, random, re, sys, threading, time, traceback, urllib.error, urllib.request, zlib
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, ThreadPoolExecutor
from functools import reduce
from itertools import accumulate, combinations, product
from operator import add as plus, mul, sub

try: import more      # stop tokens, a JSON schema, many tokens in one setting, Responses against chat
except ImportError: more = None

SHOWN = 20        # log-probabilities the server returns for each step
WIDE = 2.0, 150.0, 20.0, 0      # the size of the best score if it is not measured: least, most, middle, number of points
MARGIN = 2e-4     # a probability closer to a cut than 0.02% is not judged
ROUND = 1e-5      # the server adds up its chances in 32-bit numbers and loses small ones: 1 minus the chances of a row is wrong by up to this much (three times the largest error found in 754,000 steps of real servers)
THIN = 100 * ROUND      # if bans, bias and penalties leave the tokens of a row less than this, that error is more than 1% of it: then the row does not say how much the tokens weigh that it does not show
SURE = 1000       # values are ruled out when the alternatives explain the returned tokens this many times better on average
FIT = 1e-4        # the goodness of fit of saved answers: rarer than this counts as wrong. Not 1 in 1,000, because the normal approximation is too rough for short logs in which one token nearly always wins
FLOOR = 500       # and only if the variances of the log-chances of the tokens add up to this much: below it that approximation gave up to 35 false alarms in 10,000 clean streams; from here on at most 1.6 on saved rows, and 2.6 on made-up rows in which one token nearly always wins (test_check.py fit). The rows alone decide it, not the tokens that came
LEAST = 5         # saved rows with fewer log-probabilities are not judged
ERRORS = [s * x for x in (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20) for s in (-1, 1)]      # values tried, in percent of the value sent
FAR = [-50, -20, 20, 50]                          # looked at only when none of these fits
RANKS = [-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]          # the same for top_k
LEAKS = (0, 1e-3)                                  # each value is tried exactly, and with this share of the tokens from an unfiltered row
VOCABULARY = 300_000                              # no model has more tokens; used only for temperatures above 1
OFF = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0)
API = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)      # what vLLM applies when neither the request nor the server sets a value
PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty"); LISTS = ("allowed_token_ids", "bad_words", "logit_bias", "min_tokens", "thinking_token_budget")
NOTHING = dict(allowed=None, bad=(), bias={}, min_tokens=0, budget=None)        # the same for the lists, as the judge reads them
FORMS = ("stop_token_ids", "stop", "response_format")      # judged by reading the text (more.py)
IGNORED = dict(allowed="allowed_token_ids was ignored", bad="bad_words was ignored", bias="logit_bias was ignored", min_tokens="min_tokens was ignored", budget="thinking_token_budget was ignored")
ENDPOINTS = dict(completions="/v1/completions", chat="/v1/chat/completions", batch="/v1/chat/completions/batch", responses="/v1/responses")
WHO = dict(request="set by the request, which also sends every other value", default="left out, so the server's default holds", differs="set by the request to another value than the server's default, all others left out", off="switched off by the request, against the server's default")
NEAR = dict(alone="alone (only requests with the same values)", early="beside requests with other values that started earlier and end later", end="beside requests with other values that started earlier and end first", late="beside requests with other values that join later")
STRONG = dict(temperature=0.4, top_p=0.6, top_k=4, min_p=0.15, presence_penalty=1.2, frequency_penalty=0.7, repetition_penalty=1.3)
OTHER = dict(temperature=1.3, top_p=0.4, top_k=7, min_p=0.3, presence_penalty=0.8, frequency_penalty=1.1, repetition_penalty=1.5)
MANY = dict(temperature=1.4, top_p=0.8, top_k=6, min_p=0.1, presence_penalty=1.5, frequency_penalty=1.0), dict(temperature=0.7, repetition_penalty=1.5); ANSWERS = 3      # two groups ask for several answers in one request. The repetition penalty is apart: its effect depends on the size of the scores, and beside it a row with a repeated token is mostly in doubt
QUICK = "Answer with the single word yes.", "Answer with the single word no.", "What is 3 + 4? Answer with the number only.", "Name one color. One word only.", "What is the capital of France? One word only.", "Say hello. One word only.", "Is ice cold? Answer yes or no.", "Name one animal. One word only."      # their answers want to end at once
THIRD = dict(temperature=0.8, top_p=0.75, top_k=2, min_p=0.07, presence_penalty=1.8, frequency_penalty=1.6, repetition_penalty=1.2)


# ---------------------------------------------------------------- the filters: which tokens stay, read from one row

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


def judge_token(row, token, p, engine):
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
TOL = 1e-3; LEAK = 1e-3; NEVER = math.log(1e7); FACTOR = 3; AGREE = 3; N = dict(sampled=12, greedy=6); FEW = dict(sampled=8, greedy=4); LENGTH = dict(sampled=90, greedy=60); BUDGET = 16; SLACK = 32; MIN = 30; ONCE = 100
LOGS = [math.log(f) for f in FACTORS]; LESS = [f - 1 for f in FACTORS]; NONE = [0.0] * len(FACTORS); PLACES = len(SPOTS) * len(FACTORS) + len(POWERS); WEIGHTS = (0.5, 0.25, 0.25)      # of the evidence: other values; places, all answers of a group together; places, one answer alone
PART = dict(rows=0.4, draws=0.05, text=0.4, shares=0.05, apart=0.05)      # of the risk of the whole check, 1 in 1,000 in all; 0.05 is left over
PAIRS = 4; BAR = 1e5; DOUBT = 10; ROUNDS = 3; REPEATED = 24      # accused above BAR to 1; asked again above DOUBT to 1, at most ROUNDS times in all; at most REPEATED accused groups are repeated


# ---------------------------------------------------------------- traffic with filters only: which values fit the tokens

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


def examine_traffic(answer, p, engine, T, apart=False):
    """One answer: a verdict for each token, the forbidden ones, sums of log-chances that add up over answers, and the tokens with chance 0. apart: the tokens are answers of one token each, not one after the other."""
    n = len(T); size = n * len(LEAKS); counts = dict(allowed=0, forbidden=0, open=0); found = []; zero = []; old = set(); was = None; doubt = {}
    R = dict(all=[0.0] * 2 * size, own=[0.0] * n, never=[0] * n, doubt={})       # to rule out other values. all: for each value, and each share in LEAK, the sum of logs, then the number of impossible tokens
    S = dict(rows=0, never=0, skipped=0, open=0, values=[0.0] * 2 * (size - len(LEAKS)), places=[0.0] * (len(SPOTS) * len(FACTORS) + len(POWERS)), fit=[0.0, 0.0], ranges=R)      # against the values you sent; the same logs minus theirs
    for step, (token, lp) in enumerate(answer):
        verdict, why = judge_token(Row(lp, T[0][2]["temperature"]), token, p, engine); counts[verdict] += 1; S["rows"] += 1
        if verdict == "forbidden": found.append(dict(step=step, token=token, why=why, row=lp, p=p))
        c = chances(lp, token, T, engine); logs = []; none = []
        if c[0][0] == 0: zero.append(dict(step=step, token=token, judged=verdict, row=lp))      # saved, so that it can be looked at later
        for i, (high, b, plain) in enumerate(c):                            # a value is only ever called impossible if judge() forbids the token under it; else the row is in doubt (min_p above 1 forbids all)
            q = T[i][2]
            if high == 0 and q["min_p"] <= 1 and judge_token(Row(lp, q["temperature"]), token, q, engine)[0] != "forbidden": c[i] = high, _, _ = None, b, plain
            if high: R["own"][i] += math.log(high)
            elif high == 0: R["never"][i] += 1
            for k in LEAKS: x = (1 - k) * b + k * plain; logs.append(math.log(x) if x > 0 else 0.0); none.append(x <= 0)
        line = logs + none; R["all"] = list(map(plus, R["all"], line)); who = tuple(i for i, x in enumerate(c) if i and x[0] is None)
        if who: doubt[who] = list(map(plus, doubt[who], line)) if who in doubt else line      # this row does not count for these values
        if c[0][0]: own = math.log(c[0][0]); S["values"] = list(map(plus, S["values"], [x - own for x in logs[len(LEAKS):]] + none[len(LEAKS):]))
        else: S["never"] += c[0][0] == 0; S["open"] += c[0][0] is None
        x = by_place(lp, token, T[0][2], engine, old, was)
        if x: S["places"] = list(map(plus, S["places"], x[0])); S["fit"] = list(map(plus, S["fit"], x[1:]))
        else: S["skipped"] += 1
        if not apart: old.add(token); was = token
    for who, line in doubt.items():
        for i in who: R["doubt"][i] = list(map(plus, R["doubt"][i], line)) if i in R["doubt"] else line
    return counts, found, S, zero


def merge(x, y):
    """The sums of two answers together."""
    if isinstance(x, dict): return {k: merge(x[k], y[k]) if k in x and k in y else x[k] if k in x else y[k] for k in {**x, **y}}
    return list(map(plus, x, y)) if isinstance(x, list) else x + y


def mean_log(logs, n):
    """The log of the mean of n numbers whose logs are given; those left out are 0."""
    top = max(logs, default=-math.inf); return top if top == -math.inf else top + math.log(sum(math.exp(x - top) for x in logs) / n)


def possible(x): return [a for a, none in zip(x, x[len(x) // 2:]) if none < 0.5]


def evidence_traffic(S):
    """log10 of how much better the alternatives explain the tokens than the values you sent: half of the weight for all other values, half for all places."""
    return mean_log([mean_log(possible(S["values"]), len(S["values"]) // 2), mean_log(S["places"], len(S["places"]))], 2) / math.log(10)


def fit(S):
    """Goodness of fit: (p, z). The mean log-chance of the returned tokens against its expectation, two-sided; only for a number of tokens fixed before. z below 0: unlikely tokens come too often."""
    z = S["fit"][0] / max(math.sqrt(S["fit"][1]), 1e-9); return math.erfc(abs(z) / math.sqrt(2)), z


def rule_out(parts, T):
    """Add up the answers. For each value: (tokens that it forbids, log10 of how much better the others explain the tokens). A value you did not send is compared with the other values only, at the same half of the weight."""
    S = reduce(merge, parts); R = S["ranges"]; size = len(R["all"]) // 2; m = len(LEAKS); out = [(S["never"], evidence_traffic(S))]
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
    the goodness of fit adds FIT for the values you sent, and speaks only from FLOOR on. If nothing explains the tokens, look closer between the values, and further away (without judges this is left out)."""
    errors = None
    for look in range(4):
        T = tries(p, engine, errors); parts = first if first and not look else [x[2] for x in judges.map(examine_traffic, answers, [p] * len(answers), [engine] * len(answers), [T] * len(answers), chunksize=8)]
        E = rule_out(parts, T); left = [never == 0 and x < math.log10(SURE) for never, x in E]
        if look == 0:
            S = reduce(merge, parts); chance, z = fit(S); thin = S["fit"][1] < FLOOR; misfit = chance < FIT and not thin
            sent = dict(fits=left[0] and not misfit, only_fit=left[0] and misfit, misfit=misfit, thin=thin, evidence=None if E[0][0] else round(E[0][1], 1), impossible=E[0][0], fit=chance, unlikely=z < 0, place=None if left[0] else best_place(S, p), tokens=S["rows"], skipped=S["skipped"], open=S["open"])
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


def in_words_traffic(m, p, engine, forbidden=0):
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


def penalty(p, times): return p["presence_penalty"] + p["frequency_penalty"] * times if times else 0.0


def values(p): return ", ".join(f"{k} {number(p[k])}" for k in ("temperature", "top_p", "min_p", "top_k") if p[k] != OFF[k] or k == "temperature")


def count(n, word): return f"{n:,} {word}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------- the whole way, with bias, penalties and lists: one step, one answer

def after(t, x, p, seen, prompt, c):
    """The score of a token after bias and penalties, in the order of vLLM. c: score minus log-probability in this step; only the repetition penalty needs it."""
    x += p["bias"].get(t, 0.0); n = seen.get(t, 0); r = p["repetition_penalty"]
    if r != 1 and (n or t in prompt): z = x + c; x = (z / r if z > 0 else z * r) - c
    return x - (p["presence_penalty"] + p["frequency_penalty"] * n if n else 0.0)


def exact(token, own, row):
    """The score of the returned token as its row gives it. A front end can send this score twice, once shortened (-1.487941 beside -1.487941026687622). With the short one in the row, an error below 1e-6 decides which of two equal scores comes
    first, so the order of the row depends on the token that was drawn, and a right server is accused. Scores further apart are two different claims of the server and stay as they are."""
    x = row.get(token); return x if x is not None and abs(x - own) <= 1e-5 else own


def shown(step, cut, n=None):
    """The best tokens of a row, best first; the same list whichever token came back. Chat, batch chat and Responses give 20 places with the returned token among them, so there only the best 19 are sure."""
    token, own, top = step; row = dict(map(tuple, top)); row[token] = exact(token, own, row); n = n or SHOWN
    if len(row) > n: del row[token]                                         # 21 entries: the returned token is not one of the best 20, even if its score equals the last of them
    return sorted(row.items(), key=lambda x: (-x[1], x[0]))[:n - cut]


def law(S, p, seen, prompt, barred, c, memo=None):
    """Which tokens may come, and their weights: dict(order, w, sure, maybe, open, out, known, low, high, total, unseen), or None if the row cannot tell. open: tokens we do not see may also come;
    known: how often one of them comes is bounded well (the whole weight of the row is known, or top_k leaves them few places), so that this is one more outcome that can be judged.
    Rounding: where bans, bias or penalties take nearly the whole chance away (THIN), 1 minus the shown chances is mostly rounding error. The shown tokens are then judged among themselves (top_k, min_p, chances given that one of them came),
    and nothing is concluded from the weight of the others: no token is called forbidden by top_p, and no share of the whole is used.
    A shown token whose score fell below the last score of the row is counted with the tokens we do not see, because one of those may now be better."""
    memo = {} if memo is None else memo; key = None if not memo.get("on") else (p["presence_penalty"], p["frequency_penalty"], p["repetition_penalty"], id(p["bias"]), id(p["allowed"]), id(p["bad"]), p["min_tokens"], c)      # explanations that differ only in the filters share this part
    if key is None or key not in memo:
        names = {t for t, _ in S}; raised = any(b > 0 and t not in names for t, b in p["bias"].items())      # a token we do not see was raised: the row cannot tell
        memo[key] = None if raised else (max(0.0, 1 - sum(math.exp(x) for _, x in S)) + 2e-6, sorted(((after(t, x, p, seen, prompt, c), t) for t, x in S if not barred(t)), key=lambda x: (-x[0], x[1])))
    if memo[key] is None: return None
    hidden, A = memo[key]; T = p["temperature"] or 0.02; L = S[-1][1]
    changed = len(A) < len(S) or any(p[n] != API[n] for n in PENALTIES) or bool(p["bias"]); filters = p["top_p"] < 1 or p["top_k"] or p["min_p"]
    if changed and T == 1: T = 1 - 1e-9                                         # the weight of the whole row is no longer known exactly; kept() must not use it
    if changed: hidden += ROUND - 2e-6; thin = sum(math.exp(x) for x, _ in A) + hidden < THIN      # only the row and the tokens before decide, never the returned token
    if changed and filters: hidden += sum(math.exp(x) for x, _ in A if x < L); A = [a for a in A if a[0] >= L]
    if not A: return None
    lp = [x for x, _ in A]; best = lp[0]; n = len(A); w = [math.exp((x - best) / T) for x in lp]; upto = [0.0, *accumulate(w)]
    unseen = hidden * math.exp(L * (1 / T - 1) - best / T) if T <= 1 else VOCABULARY ** (1 - 1 / T) * hidden ** (1 / T) * math.exp(-best / T)
    if changed and thin: unseen = max(unseen, VOCABULARY * math.exp((L - best) / T))      # what surely holds: none of them has a better score than the last one shown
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


LEAN = [s * x for x in (0.1, 0.3, 0.9) for s in (-1, 1)]; AGAIN = (0.02, 0.2, 0.9); BITS = range(3, 13); RARE = [math.log(x) for x in (0.02, 0.2, 0.5)]; MOD = range(8, 14); SPLIT = (2, 4, 8, 16, 32, 64); TWICE = (0.2, 0.9)
DRAWS = [("the draw of one step goes with that of the step before", 2 * (len(LEAN) + len(AGAIN))), ("the random numbers are coarse, so that some tokens never come", 2 * len(BITS) * len(RARE)), ("tokens whose numbers have the same last bits share their noise", len(MOD) * len(RARE)), ("one random number is used twice", 2 * len(SPLIT) * len(TWICE))]


def dependent(ids, q, j, share, vocabulary, was):
    """Third reading of the rows: are the draws independent? One step in which it is certain which tokens stay: their numbers and chances, best first; j: the one that came; was: the same of the step before.
    Returns (the log of how much better each kind of bad randomness explains the token than an independent draw, in the order of DRAWS; what the next step needs). As in places(), each ratio has the mean 1 on a right server.
    Each token gets a part of [0, 1) as long as its chance, laid end to end by rank and then by token number; the drawn number lay in the part of the token that came."""
    n = len(q); near = []; coarse = []; now = []
    for by in (0, 1):
        at = 0.0; a = [0.0] * n; b = [0.0] * n
        for i in sorted(range(n), key=ids.__getitem__) if by else range(n): a[i] = at; at += q[i]; b[i] = at
        m = (a[j] + b[j]) / 2 - 0.5; now.append((m, a[j], b[j])); f = 1.0 if by else share
        if was: m0, a0, b0 = was[by]; over = max(0.0, min(b0, b[j]) - max(a0, a[j])) / max(b0 - a0, 1e-300) / q[j]; near += [math.log1p(4 * x * m0 * m) for x in LEAN] + [math.log1p(s * (over - 1)) for s in AGAIN]
        else: near += [0.0] * (len(LEAN) + len(AGAIN))
        for k in BITS: z = f * 2 ** k; none = [i for i in range(n) if math.ceil(a[i] * z - 1e-7) >= b[i] * z - 1e-7]; mass = sum(q[i] for i in none); own = j in none; coarse += [own * g - math.log1p(mass * math.expm1(g)) for g in RARE]
    shared = []; twice = []
    for k in MOD:
        seen = set(); beaten = []
        for i in range(n): x = ids[i] % 2 ** k; beaten += [i] * (x in seen); seen.add(x)
        mass = sum(q[i] for i in beaten); own = j in beaten; shared += [own * g - math.log1p(mass * math.expm1(g)) for g in RARE]
    for c in SPLIT:
        size = -(-vocabulary // c); mine = ids[j] // size; low = sum(x for i, x in zip(ids, q) if i // size < mine); part = [i for i in range(n) if ids[i] // size == mine]; mass = sum(q[i] for i in part)
        for by in (0, 1): start = sum(q[i] for i in part if (ids[i] < ids[j] if by else i < j)) / mass; over = max(0.0, min(low + mass, start + q[j] / mass) - max(low, start)) / q[j]; twice += [math.log1p(s * (over - 1)) for s in TWICE]
    return near + coarse + shared + twice, now


def judge_draws(groups):
    """One test for the whole run, answer after answer: a quarter of the weight for each kind of DRAWS. A right server ever reaches 1 / x with a chance of at most x, so the bar is one over its share of the risk."""
    need = math.log10(SURE / PART["draws"]); X = [x for c in groups for x in c.get("R", {}).get("draws", ())]
    def highest(X):
        total = [0.0] * sum(n for _, n in DRAWS); high = 0.0; best = None
        for x in X:
            total = list(map(plus, total, x[1])); i = 0; E = []
            for _, n in DRAWS: E.append(mean_e(total[i:i + n]) / math.log(10)); i += n
            e = mean_e([y * math.log(10) for y in E]) / math.log(10)
            if e > high: high = e; best = DRAWS[E.index(max(E))][0]
        return high, best
    (high, best), both = highest(X), all(highest(X[i::2])[0] >= math.log10(DOUBT) for i in (0, 1)); wrong = high >= need and both      # each half of the answers must speak against the server by itself: see settle()
    return dict(state="wrong" if wrong else "right" if any(x[0] for x in X) else "not judged", evidence=round(high, 1), bar=need, answers=len(X), tokens=sum(x[0] for x in X), what=best if wrong else "")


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


def for_any_size(step, S, p, seen, prompt, barred):
    """Greedy, with a repetition penalty above 1: is the returned token worse than another one whatever the size of the scores is? The penalty only ever lowers a score, and it does not touch a token that is neither in the prompt nor in the
    answer. So if such a token is better before the repetition penalty than the returned one, it is better after it, for every size: no measured size and no guess is needed."""
    token, own, _ = step; q = {**p, "repetition_penalty": 1.0}; fresh = [after(t, x, q, seen, prompt, 0.0) for t, x in S if t != token and isinstance(t, int) and not barred(t) and t not in seen and t not in prompt]
    return p["repetition_penalty"] > 1 and isinstance(token, int) and bool(fresh) and max(fresh) - after(token, own, q, seen, prompt, 0.0) > TOL


def bans(p, out, prompt_end):
    """For the next token: (which tokens are barred, True if this step cannot be judged). out: the tokens so far."""
    i = len(out); bad = set(); skip = i < p["min_tokens"] and not p.get("all_ends")
    for words in p["bad"]:
        k = len(words) - 1
        if k > i: continue
        if k == 0 or tuple(out[i - k:]) == tuple(words[:-1]): bad.add(words[-1])
    ends = p.get("ends", ()) if i < p["min_tokens"] else (); allowed = p["allowed"]
    return (lambda t: t in bad or t in ends or allowed is not None and t not in allowed), skip


def unclear(top, out, cut, n=None):
    """Responses names a token by its text, and a token that is only a piece of a character has none of its own: "" until the character is complete, and then the whole character. The same token can so have two names, and
    nobody can say whether it came before. True if such pieces may be in this row: a piece is shown, or the token before was one, or if two tokens of the row have the same name. Only the row and the tokens before decide, never the returned token."""
    piece = lambda t: isinstance(t, str) and (not t or "\ufffd" in t)
    names = [t for t, _ in sorted(top, key=lambda x: -x[1])[:(n or SHOWN) - cut]]; return bool(out) and piece(out[-1]) or any(map(piece, names)) or len(set(names)) < len(names)


def came_as(step):
    """Which entries of its row the returned token can be: [names]. Usually it stands in the row under its name. Some front ends give the returned token another name than the row does, for example "" for a special token
    (their text leaves such tokens out; a piece of a character is also "", in the row as well), so its score decides: it is an entry with the same score. Equal scores leave several; one outside the row is possible if its score is not above the last one; if nothing fits, it can be any of them.
    With more than one name, examine() counts the one that speaks most for the declared values, in every sum. The true token is among them, so no sum is higher than with its name, and each bound holds as before.
    To leave out only the steps without a name would not be safe: which steps those are depends on the token that came, and the other tokens of such a row would then seem to come too often."""
    token, own, top = step
    if token != "" and any(t == token for t, _ in top) or not top: return [token]
    same = list(dict.fromkeys(t for t, x in top if abs(x - own) <= 1e-5)); low = min(x for _, x in top)
    return same + [token] * (own <= low + 1e-5) or list(dict.fromkeys([t for t, _ in top] + [token]))


def if_lost(token, S, v, u, seen, prompt, no, barred, scale):
    """The log of (the most that u gives this step / what the declared law v gives it). u: the values that apply if one value is lost; v None: a greedy step, whose token was certain; token None: one outside the row.
    What the row leaves open is counted in favour of u. So if u holds, the product over the steps falls below 1 / x with a chance of at most 1 / x. Only the words of the page use this, never a verdict."""
    most = -math.inf; tail = lambda T, best: max(0.0, 1 - sum(math.exp(y) for _, y in S) - ROUND) * math.exp(S[-1][1] * (1 / T - 1) - best / T)      # above temperature 1: the least that the tokens outside the row weigh
    for size in (scale[0], scale[2], scale[1]) if u["repetition_penalty"] != 1 and any(t in seen or t in prompt for t, _ in S) else scale[2:3]:
        x = law(S, u, seen, prompt, no, size - S[0][1])
        if not x: return 0.0
        w = dict(zip(x["order"], x["w"])); sure = x["order"][:x["sure"]]; T = u["temperature"] or 0.02
        given = v and (not v["known"] or v["open"] and x["open"] and x["low"] < x["total"]); K = set(v["order"][:v["maybe"]]) if given else None      # the weight outside the row is not known well: first whether the token is a barred one, then which of K it is
        most_ = 1 - min(sum(w[t] for t in sure if barred(t)) / x["high"], 1 - 1e-12) if given else 1.0
        if token is None: most_ *= 1.0 if given else min(x["out"] / max(x["low"], 1e-300), 1.0) * v["high"] / max(v["out"], 1e-300)
        else:
            own = w.get(token, math.exp((S[-1][1] - x["lp"][0]) / T) if x["open"] else 0.0) * (token not in w or token in x["order"][:x["maybe"]]); rest = sum(w[t] for t in sure if t != token and (not given or t in K))
            if not given and x["open"] and x["sure"] == len(w): rest += x["low"] - x["upto"][-1] if T <= 1 else tail(T, x["lp"][0]) * (u["top_k"] == 0)
            most_ *= own / (own + rest) if own else 0.0
            if v: most_ /= v["w"][v["order"].index(token)] / (v["upto"][v["maybe"]] if given else v["high"])
        most = max(most, math.log(max(most_, 1e-9)))
    return most


def examine(answer, p, U, scale, greedy):
    """One answer against the declared values p and the other explanations U. Sums that add up over answers."""
    steps, prompt, cut, finish = answer["steps"], frozenset(answer["prompt"]), answer["cut"], answer["finish"]; many = answer.get("shown", SHOWN); seen = Counter(); out = []; m = len(U); hidden = p["min_tokens"] and p.get("hidden_end")
    R = dict(rows=len(steps), used=0, bad=[], weak=[], logs=[0.0] * m, names=[0.0] * m, against=[0] * m, tells=0, due=Counter(), came=Counter(), fit=[0.0] * PLACES, each=[], draws=[], lost=[0.0] * len(p.get("lost", ())), deny=[]); think = None; was = None; astray = False; doubt = set(); free = not greedy and p.get("vocabulary") and not p["bias"] and p["allowed"] is None and not p["bad"] and not p["min_tokens"] and p["budget"] is None and all(p[n] == API[n] for n in PENALTIES); draws = [0, [0.0] * sum(n for _, n in DRAWS)]; whole = all(p[n] == API[n] for n in API); plain = {**p, **{n: API[n] for n in PENALTIES}, "bias": {}}; needs = any(p[n] != API[n] for n in PENALTIES)
    held = lambda i, best: "min_tokens holds the end back too long, or is larger" if p["min_tokens"] and i >= p["min_tokens"] and best in p.get("ends", ()) else ""      # the end token is the best one, it is allowed, and another token came
    note = lambda i, step, why, weak=False, name="": R["weak" if weak else "bad"].append(dict(name=name, id=answer["id"], step=i, token=step[0], why=why, row=step[2][:many + 1]))
    for i, step in enumerate(steps):
        came = came_as(step); raw = step[0]; token, own, top = step = [came[0], *step[1:]] if came[0] != step[0] else step; before, was = was, None; S = shown(step, cut, many); names = [t for t, _ in S]; barred, skip = bans(p, out, prompt); odd = lambda t: isinstance(t, str) and not t.isascii()
        if p["budget"] is not None and not astray:                              # thinking: counted from the last start mark
            a, b = p["think"]
            if a in out and b not in out: think = len(out) - out.index(a) - 1; skip = skip or think >= p["budget"]
            if a in out and b not in out and think >= p["budget"] + SLACK: note(i, step, f"{think} tokens of thinking without an end, but thinking_token_budget is {p['budget']}", name="thinking_token_budget was ignored, or is larger"); break
        if astray or unclear(top, out, cut, many) or len({t for t, _ in top}) < len(top) or needs and any(odd(t) and t in seen or t in doubt for t in names): skip = True      # Responses names tokens by their text: two with the same text cannot be told apart
        elif all(map(barred, came)): note(i, step, "this token is forbidden: " + ("it is not in allowed_token_ids" if p["allowed"] is not None and token not in p["allowed"] else f"it ends the answer after {i} tokens, but min_tokens is {p['min_tokens']}" if token in p.get("ends", ()) and i < p["min_tokens"] else "it completes one of the bad_words"), name="allowed_token_ids was ignored, at least in part" if p["allowed"] is not None and token not in p["allowed"] else "min_tokens was ignored, or is smaller" if token in p.get("ends", ()) and i < p["min_tokens"] else "bad_words was ignored, at least in part")
        elif not skip and greedy:
            ways = [[t, own, top] for t in came]; far, best = min((behind(w, S, p, seen, prompt, barred, scale) for w in ways if not barred(w[0])), key=lambda x: x[0]); R["used"] += 1; R["tells"] += min(behind(w, S, plain, seen, prompt, lambda t: False, scale)[0] for w in ways) > TOL
            for j, u in enumerate(p.get("lost", ())):
                no = bans(u, out, prompt)[0]
                if u["temperature"]: R["lost"][j] += max(if_lost(t, S, None, u, seen, prompt, no, barred, scale) for t in came)
                elif all(no(w[0]) or behind(w, S, u, seen, prompt, no, scale)[0] > TOL for w in ways): R["deny"].append((j, token, own))
            if far > TOL: note(i, step, f"greedy, but after bias and penalties token {best} scores {far:.3g} more", p["repetition_penalty"] != 1 and not all(for_any_size(w, S, p, seen, prompt, barred) for w in ways), held(i, best if not isinstance(best, str) or not best.isdigit() else int(best)))
            for j, (_, u) in enumerate(U):
                if u["temperature"] == 0: no = bans(u, out, prompt)[0]; R["against"][j] += all(no(w[0]) or behind(w, S, u, seen, prompt, no, scale)[0] > TOL for w in ways)
                else: x = law(S, u, seen, prompt, bans(u, out, prompt)[0], scale[2] - S[0][1]); R["against"][j] += bool(x) and token not in x["order"][:x["maybe"]] and (token in names or not x["open"])
        elif not skip:
            V = declared_law(S, p, seen, prompt, barred, scale)
            if V:
                v = V[0]; K = v["order"][:v["maybe"]]; rep = len(V) > 1; can = [t for t in came if t in K or t not in v["order"] and v["open"]]
                if not can:
                    better = sum(x > own + 1e-6 for _, x in S); note(i, step, f"this token cannot come with the declared values: {better} tokens are better, and {', '.join(f'{n} is {number(p[n])}' for n in API if p[n] != API[n])}", rep, held(i, v["order"][0]))
                    for j, (_, u) in enumerate(U):                              # only to name what the server applied
                        x = law(S, u, seen, prompt, bans(u, out, prompt)[0], scale[2] - S[0][1]); R["names"][j] += math.log(max(chance(token if token in names else None, x, x["order"], False), 1e-6)) if x else -7
                elif not (hidden and i >= p["min_tokens"]) and sum(v["w"][:v["maybe"]]) <= v["low"] * 1.01:      # at most 1% of doubt about which shown tokens stay
                    R["used"] += 1
                    for j, u in enumerate(p.get("lost", ())): R["lost"][j] += max(if_lost(t if t in K else None, S, V[len(V) // 2], u, seen, prompt, bans(u, out, prompt)[0], barred, scale) for t in can)
                    if m:
                        gain = []; memo = dict(on=True); mark = {}              # barred tokens depend only on the lists
                        for t in can:
                            g = [0.0] * m; gain.append(g)
                            if t not in K and not v["known"]: continue          # a token outside the row: it says nothing here
                            mine = max(min((x["w"][x["order"].index(t)] if t in K else x["out"]) / x["low"], 1.0) for x in V); one = t if t in K else None
                            for j, (_, u) in enumerate(U):
                                if "often" in u:
                                    if v["known"]: g[j] = too_often(one is None, v, u["often"])
                                    continue
                                k = id(u["allowed"]), id(u["bad"]), u["min_tokens"]
                                if k not in mark: mark[k] = bans(u, out, prompt)[0]
                                x = law(S, u, seen, prompt, mark[k], scale[2] - S[0][1], memo)
                                if x: g[j] = math.log(chance(one, x, K, not v["known"]) / mine)
                        R["logs"] = [x + min(g) for x, g in zip(R["logs"], zip(*gain))]
                    if free and len(came) == 1 and token in K and 1 < v["sure"] == v["maybe"] and isinstance(token, int):
                        x, was = dependent(K, [w / v["upto"][len(K)] for w in v["w"][:len(K)]], K.index(token), v["upto"][-1] / v["total"] if whole else 1.0, p["vocabulary"], before); draws = [draws[0] + 1, list(map(plus, draws[1], x))]
                    if U and any(t in K for t in can): R["fit"] = [x + min(g) for x, g in zip(R["fit"], zip(*(places(t, V, p, seen, out[-1] if out else None) if t in K else [0.0] * PLACES for t in can)))]
                    if not rep:
                        for j in range(v["sure"]):
                            q = -math.log(max(1 - v["w"][j] / v["high"], 1e-12)); t = v["order"][j]
                            for key in [t] + ["the least likely allowed token"] * (j == v["maybe"] - 1 and not v["open"] and j > 0) + ["any token already in the answer"] * (t in seen): R["due"][key] += q; R["came"][key] += t in can
        if len(came) > 1: token = raw; astray = bool(p["bad"]) or p["budget"] is not None; doubt |= set(came)      # with lists, what comes next depends on which token this was; with penalties, only the scores of these
        out.append(token); seen[token] += 1
    if p["min_tokens"] and finish == "stop" and len(steps) < p["min_tokens"]: note(len(steps) - 1, steps[-1] if steps else ["", 0, []], f"the answer ended by itself after {len(steps)} tokens, but min_tokens is {p['min_tokens']}", name="min_tokens was ignored, or is smaller")
    if not greedy: i = max(range(PLACES), key=R["fit"].__getitem__); R["each"] = [(mean_e(R["fit"]), i, answer["id"])]
    if draws[0]: R["draws"] = [draws]
    if p["budget"] is not None: R["tells"] += think is not None and think >= p["budget"]
    return R


def rivals(p, D, others, places_=None):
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
    if p["top_k"] >= (places_ or SHOWN): out += [(f"top_k was ignored, or is larger than {p['top_k']}", {**p, "often": f}) for f in (1.5, 2.5, 5)]
    if p["repetition_penalty"] != 1:
        for f in (0.5, 0.75, 1.5): put(f"repetition_penalty {number(1 + (p['repetition_penalty'] - 1) * f)} (nearby)", repetition_penalty=1 + (p["repetition_penalty"] - 1) * f)
    if p["top_k"]:
        for e in (-2, -1, 1, 2): put(f"top_k {max(p['top_k'] + e, 1)} (nearby)", top_k=max(p["top_k"] + e, 1))
    return out


def losses(c, D):
    """What would apply to a group if a value that it is about were lost: [(parameter, its value then, all values)]. Left out: the engine's own default. Left out by the request that sets this one, or switched off: the server's default.
    Set together with all others: both. A list: none. Later answers (n): each value that the group sets."""
    p = c["p"]; D = D or API; out = []; own = dict(allowed_token_ids="allowed", bad_words="bad", logit_bias="bias", min_tokens="min_tokens", thinking_token_budget="budget")
    for n in [k for k in (*API, *own) if k in c["sent"]] if c["value"] == "n" else [c["value"]]:
        if n in own: to = [(own[n], NOTHING[own[n]])]
        elif n in API: to = [(n, max(v[n], 0)) for v in dict(default=[API], differs=[D], off=[D]).get(c["who"], [API, D])]
        else: continue
        for k, v in to:
            if p[k] != v and not any(x[0] == n and x[2][k] == v for x in out): out.append((n, v, {**p, k: v}))
    return out


def untold(groups):
    """The lost values that the tokens of these right groups do not rule out, together 1,000 to 1 as for any other value; or, for greedy answers, by a token that cannot come with them (three, if a repetition penalty decides)."""
    X = {}
    for c in groups:
        if c["value"] == "use_beam_search":                                     # lost, all beams would be the one greedy answer
            Y = {}; [Y.setdefault(a["id"], set()).add(tuple(s[0] for s in a["steps"])) for a in c.get("answers", ())]; x = X.setdefault(("beam", ""), ["a greedy answer", 0.0, set(), 1]); x[2] |= {k for k, y in Y.items() if len(y) > 1}
        for j, (n, v, u) in enumerate(c.get("lost", ())):
            x = X.setdefault((n, json.dumps(v)), [(f"{n} " if c["value"] == "n" else "") + (number(v) if n in API else "none"), 0.0, set(), AGREE if u["repetition_penalty"] != 1 or n == "thinking_token_budget" else 1])
            x[1] += c["R"]["lost"][j]; x[2] |= {(c["group"], i) for i in range(c["R"]["tells"])} if n == "thinking_token_budget" else {y[1:] for y in c["R"]["deny"] if y[0] == j}
    return [x[0] for x in X.values() if x[1] > -math.log(SURE) and len(x[2]) < x[3]]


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


def fill(c, D, picks, known, few=False, places_=None):
    """Turn a combination into what is sent and what must therefore hold."""
    e, who, value, near, mode = c; neutral = {n: (-1 if n == "top_k" else v) for n, v in API.items() if n != value}; sent = {} if who == "differs" else dict(neutral)
    if mode == "greedy": sent["temperature"] = 0
    if value in API and who != "default": sent[value] = STRONG[value] if who == "request" else differs(value, D) if who == "differs" else 0 if value == "temperature" else API[value]
    if value in LISTS: sent[value] = picks[value + ("_greedy" if value == "logit_bias" and mode == "greedy" else "")]
    if mode == "sampled" and who == "request" and value not in ("temperature", "top_p", "top_k", "min_p"): sent["temperature"] = 0.5      # not 1, so that the order of penalties and temperature shows
    if value == "top_k" and who == "default" and D["top_k"] > (places_ or SHOWN): sent["temperature"] = 1.5      # a row shows only 20 tokens; when it is hot, tokens outside the row come far more often without this top_k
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

class Refused(Exception):
    """The server answered with an error instead of a wrong token. That is not a defect, but clients should know."""


class NoRows(RuntimeError):
    """The server gives no log-probabilities, so only the text can be judged."""


class Front:
    """What some front ends of vLLM (NVIDIA Dynamo) do differently. It changes nothing until the server refuses a request in one of these ways: no route /tokenize or /detokenize (then the tokenizer folder answers);
    a field that is not a sampling value is refused (it is left out, and token numbers come from the log-probabilities); fewer log-probabilities at one endpoint than we ask for."""
    SPARE = "request_id", "return_token_ids"; WORDS = "/tokenize", "/detokenize"

    def __init__(self, folder=None, encoding=None): self.folder = folder; self.encoding = encoding; self.encode = None; self.effort = {}; self.drop = {}; self.most = {}; self.gone = set(); self.tok = None; self.lock = threading.Lock(); self.first = threading.Lock(); self.fits = False; self.apart = None

    def changed(self): return bool(self.drop or self.most or self.gone)

    def rows(self, endpoint): return min(SHOWN, self.most.get(ENDPOINTS[endpoint], SHOWN))

    def fit(self, path, body):
        """The request as this server takes it."""
        drop = self.drop.get(path, ()); most = self.most.get(path)
        if not drop and most is None: return body
        b = {k: v for k, v in body.items() if k not in drop}; name = "logprobs" if path == ENDPOINTS["completions"] else "top_logprobs"
        if "return_token_ids" in drop and body.get("return_token_ids") and not b.get("logprobs"): b.update({"logprobs": 1} if name == "logprobs" else {"logprobs": True, "top_logprobs": 1}, return_tokens_as_token_ids=True)
        if most is not None and isinstance(b.get(name), int) and b[name] > most: b[name] = most
        return b

    def learn(self, path, why):
        """Is this refusal one of those above?"""
        x = re.search(r"Unsupported parameter\(s\): (.*)", why); y = re.search(r"(?i)\b(?:top_)?logprobs must be between 0 and (\d+), got", why)
        with self.lock:
            if x: self.drop[path] = self.drop.get(path, frozenset()) | {k for k in self.SPARE if f"`{k}`" in x[1]}
            if y: self.most[path] = min(int(y[1]), self.most.get(path, SHOWN))
            if path in self.WORDS and self.folder and re.search(r"\b404\b", why[:40]): self.gone.add(path)

    def call(self, once, path, body):
        """once(path, body) sends one request and raises an exception with the text of a refusal."""
        while True:
            if path in self.gone:
                with self.first:
                    if not self.fits: self.wiring(once, body["model"]); self.fits = True
                return self.local(path, body)
            b = self.fit(path, body)
            try: r = once(path, b)
            except Exception as x:
                self.learn(path, str(x))
                if path in self.WORDS and path not in self.gone and isinstance(x, RuntimeError) and " 404" in str(x)[:40]: raise NoRows(f"this server has no {path}. Give --tokenizer FOLDER, the folder with the tokenizer files of the model")
                if path not in self.gone and self.fit(path, body) == b: raise
                continue
            if "return_token_ids" in body and "return_token_ids" not in b:
                for c in r.get("choices", []):
                    L = c.get("logprobs") or {}; t = L.get("tokens") if path == ENDPOINTS["completions"] else [x["token"] for x in L.get("content") or []]
                    if t and all(x.startswith("token_id:") for x in t): c["token_ids"] = [int(x[9:]) for x in t]
            return r

    def local(self, path, body):
        """/tokenize and /detokenize from the tokenizer folder, as vLLM answers them."""
        with self.lock:
            if self.tok is None:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(self.folder)
                if self.encoding and not getattr(tok, "chat_template", None):
                    import importlib.util
                    spec = importlib.util.spec_from_file_location("chat_encoding", self.encoding); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); self.encode = m.encode_messages
                self.tok = tok
            if path == "/detokenize": return dict(prompt=self.tok.decode(body["tokens"]))
            if "messages" not in body: return dict(tokens=list(self.tok(body["prompt"], add_special_tokens=body.get("add_special_tokens", True))["input_ids"]))
            if self.encode:
                think = body.get("chat_template_kwargs", {}).get("enable_thinking", True); return dict(tokens=list(self.tok(self.encode(body["messages"], thinking_mode="thinking" if think else "chat", **(self.effort if think else {})), add_special_tokens=False)["input_ids"]))
            if not getattr(self.tok, "chat_template", None): raise RuntimeError(f"--tokenizer {self.folder} has no chat template; give --chat-encoding FILE, the encoder file that comes with the model")
            return dict(tokens=list(self.tok.apply_chat_template(body["messages"], add_generation_prompt=True, tokenize=True, return_dict=False, **body.get("chat_template_kwargs", {}))))

    def wiring(self, once, model):
        """Does the server count the same prompt tokens as the folder? A long plain text shows another vocabulary, two conversations another chat template. Raises an error if not: every token number would be in doubt."""
        K = dict(enable_thinking=False); own = lambda **b: len(self.local("/tokenize", b)["tokens"]); jobs = [("a long text", "completions", dict(prompt=__doc__, max_tokens=1), {own(prompt=__doc__, add_special_tokens=x) for x in (True, False)})]
        for q in ("Say yes.", __doc__[:900]): M = [dict(role="user", content=q)]; jobs.append(("a conversation", "chat", dict(messages=M, chat_template_kwargs=K, max_completion_tokens=1), {own(messages=M, chat_template_kwargs=K)}))
        for what, e, b, mine in jobs:
            try: n = self.call(once, ENDPOINTS[e], dict(model=model, temperature=0, **b))["usage"]["prompt_tokens"]
            except Exception as x: raise RuntimeError(f"--tokenizer cannot be checked, because the server does not count the prompt tokens of {what}: {str(x)[:150]}")
            if n not in mine: raise RuntimeError(f"--tokenizer {self.folder} does not fit this server: {what} has {n} prompt tokens there, and {' or '.join(map(str, sorted(mine)))} here. Give the folder of the model that is served")
        if self.encode:      # with thinking on, a server may add a text for its default reasoning effort, which this file adds only when asked: the form with the server's count is taken
            M = [dict(role="user", content="Say yes.")]; T = dict(enable_thinking=True); n = self.call(once, ENDPOINTS["chat"], dict(model=model, temperature=0, messages=M, chat_template_kwargs=T, max_completion_tokens=1))["usage"]["prompt_tokens"]; X = {}
            for x in ({}, *(dict(reasoning_effort=e) for e in ("high", "max", "low"))):
                self.effort = x
                try: t = tuple(self.local("/tokenize", dict(messages=M, chat_template_kwargs=T))["tokens"])
                except Exception: continue      # this file does not know the value
                if t not in X: X[t] = x
            fit = [t for t in X if len(t) == n]
            if len(fit) != 1: raise RuntimeError(f"--chat-encoding {self.encoding} does not fit this server: a conversation with thinking has {n} prompt tokens there, and {' or '.join(str(len(t)) for t in X)} here")
            self.effort = X[fit[0]]

    def other_prompt(self, once, model):
        """Does /v1/responses give the model another prompt than chat, for the same words? Returns a sentence, or "". Asked only of a front end that differs in one of the ways above."""
        if self.apart is None:
            q = "Say yes."; K = dict(enable_thinking=False); self.apart = ""
            try:
                a = self.call(once, ENDPOINTS["chat"], dict(model=model, messages=[dict(role="user", content=q)], temperature=0, max_completion_tokens=16, chat_template_kwargs=K))["usage"]["prompt_tokens"]
                b = self.call(once, ENDPOINTS["responses"], dict(model=model, input=q, temperature=0, max_output_tokens=16, store=False, chat_template_kwargs=K))["usage"]["input_tokens"]
                if a != b: self.apart = f"responses against chat: not compared, the same words are {b} prompt tokens there and {a} at chat, so the model gets another prompt"
            except Exception as x: self.apart = f"responses against chat: not compared, the prompt tokens are not known ({str(x)[:100]})"
        return self.apart

    def said(self):
        """For the page."""
        names = {v: k for k, v in ENDPOINTS.items()}; out = []; D = {}
        for p, d in self.drop.items():
            for k in d: D.setdefault(k, []).append(names.get(p, p))
        if D: out.append(" and ".join(sorted(D)) + " refused, so left out" + ", token numbers read from the log-probabilities" * ("return_token_ids" in D))
        if self.most: out.append("at most " + ", ".join(f"{n} log-probabilities at {names.get(p, p)}" for p, n in self.most.items()))
        if self.gone: out.append("no /tokenize, so --tokenizer used (same number of prompt tokens)")
        return "Another front end than vLLM's own: " + "; ".join(out) + "." if out else ""


class Server:
    def __init__(self, url, model=None, engine=None, tokenizer=None, encoding=None):
        self.url = url.rstrip("/"); self.front = Front(tokenizer, encoding)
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

    def post(self, path, body): return self.front.call(self.once, path, body)

    def once(self, path, body):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(self.url + path, json.dumps(body).encode(), self.headers()), timeout=3600).read())
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:300]
            if e.code in (400, 422): raise Refused(text)
            raise RuntimeError(f"the server answered {e.code}: {text}")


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
        root = self.get("/v1/models")["data"][0].get("root") or ""; root = root if os.path.isdir(root) or not self.front.folder else self.front.folder; read = lambda f: json.load(open(os.path.join(root, f), encoding="utf-8"))
        try: conf = read("generation_config.json")
        except OSError: return None
        try: x = read("config.json"); return dict(conf, vocab_size=x.get("vocab_size") or x.get("text_config", {}).get("vocab_size"))
        except OSError: return conf


def pairs(top): return top.items() if isinstance(top, dict) else [(x["token"], x["logprob"]) for x in top]      # /v1/completions: vLLM gives one object, some front ends a list


class Asker:
    """Builds the requests, sends them in waves, reads the answers."""

    def __init__(self, server, prompts):
        self.s = server; self.prompts = prompts; self.count = 0; self.ids = {}; self.text = {}; self.tick = 0.02; self.log = []; self.room = 10 * ONCE; self.turn = 0; self.extra = []; self.uneven = Counter()

    def words(self, i, short=False): return [dict(role="user", content=QUICK[i % len(QUICK)] if short else "Write a very strange short story around this, with unusual words: " + self.prompts[i % len(self.prompts)])]

    def prompt_ids(self, i, short=False, think=False):
        key = (i if not short else i % len(QUICK), short, think)
        if key not in self.ids: self.ids[key] = self.s.post("/tokenize", dict(model=self.s.model, messages=self.words(i, short), chat_template_kwargs=dict(enable_thinking=think)))["tokens"]
        return self.ids[key]

    def names(self, ids):
        """The text of single tokens; Responses names tokens by text."""
        for t in ids:
            if t not in self.text: self.text[t] = self.s.post("/detokenize", dict(model=self.s.model, tokens=[t]))["prompt"]
        return {t: self.text[t] for t in ids}

    def build(self, c, start, stagger):
        """The requests of one group: [(job, [what each answer needs])]. stagger: seconds between two starts."""
        out = []; short = c["value"] == "min_tokens"; think = c["value"] == "thinking_token_budget"; size = 4 if c["endpoint"] == "batch" else 1; e = c["endpoint"]; several = c["sent"]["n"] if c["value"] == "n" else 0
        for k in range(0, c["n"], size):
            self.count += 1; name = f"path-{self.count:05d}"; which = [self.count * 7 + j for j in range(size)]; length = c["length"] if short or think else round(c["length"] * (0.7 + 0.3 * k / max(c["n"] - size, 1)))
            b = dict(model=self.s.model, request_id=name, **c["sent"], ignore_eos=not short)
            if "seed" in b: b["seed"] = 1000 * self.count                       # two requests with the same seed would draw the same noise
            if e == "completions": b.update(prompt=self.prompt_ids(which[0], short, think), max_tokens=length, logprobs=SHOWN, return_tokens_as_token_ids=True)
            elif e == "responses": b.update(input=self.words(which[0], short)[0]["content"], max_output_tokens=length, top_logprobs=SHOWN, include=["message.output_text.logprobs"], store=False)
            else: M = [self.words(i, short) for i in which]; b.update(messages=M if e == "batch" else M[0], max_completion_tokens=length, logprobs=True, top_logprobs=SHOWN, return_tokens_as_token_ids=True)
            if e != "completions": b["chat_template_kwargs"] = dict(enable_thinking=think)
            out.append(((start + k * stagger, ENDPOINTS[e], b), [dict(id=name + (f"_{j}" if size > 1 else ""), prompt=self.prompt_ids(i, short, think), cut=e != "completions", length=length) for j, i in enumerate(which)]))
            if several: out[-1] = (out[-1][0], [dict(m, id=f"{name}.{j + 1}") for m in out[-1][1] for j in range(several)])
            self.log.append(dict(id=name, **{k: c[k] for k in ("endpoint", "who", "value", "near", "mode")}, group=c.get("group"), sent=c["sent"], declared={n: c["p"][n] for n in API}))
        return out

    def read(self, e, r, metas):
        """The answers of one response, as examine() reads them."""
        if isinstance(r, Exception): raise r
        token = lambda x: int(x[9:]) if x.startswith("token_id:") else x; own = lambda x: [token(x["token"]), x["logprob"], [[token(t["token"]), t["logprob"]] for t in x["top_logprobs"]]]
        if e == "completions": A = [([[token(t), x, [[token(k), v] for k, v in pairs(top)]] for t, x, top in zip(c["logprobs"]["tokens"], c["logprobs"]["token_logprobs"], c["logprobs"]["top_logprobs"])], c["finish_reason"]) for c in r["choices"]]
        elif e == "responses": A = [([own(x) for o in r["output"] for c in o.get("content") or [] for x in c.get("logprobs") or []], "length" if r.get("status") == "incomplete" else "stop")]
        else: A = [([own(x) for x in c["logprobs"]["content"]], c["finish_reason"]) for c in sorted(r["choices"], key=lambda c: c["index"])]
        used = (r.get("usage") or {}).get("output_tokens" if e == "responses" else "completion_tokens"); n = sum(len(x) for x, _ in A); whole = used is None or used == n; ended = not whole and len(A) == 1 and A[0][1] == "stop" and used == n + 1      # ended: some front ends count the end token but give no row for it
        return [dict(m, steps=[[t, exact(t, y, dict(map(tuple, top))), top] for t, y, top in x], finish=f, whole=whole, ended=ended) for (x, f), m in zip(A, metas)]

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
            try:
                x = self.read(c["endpoint"], a, metas)
                if c["value"] == "n":                                           # the first answer goes the way of all other groups; only the later ones are judged
                    if len(x) != len(metas): raise RuntimeError(f"{len(x)} answers came back for n = {len(metas)}")
                    x = x[1:]; metas = metas[:1]
                u = (a.get("usage") or {}).get("input_tokens" if c["endpoint"] == "responses" else "prompt_tokens"); self.uneven[c["endpoint"]] += u is not None and u != sum(len(m["prompt"]) for m in metas); n = rows_of(self.s, c["endpoint"]); c.setdefault("answers", []).extend(x if n == SHOWN else [dict(y, shown=n) for y in x])
            except Refused as x: c["refused"] = "refused: " + str(x)[:200]
            except Exception as x: c["refused"] = f"{type(x).__name__}: {str(x)[:200]}"


# ---------------------------------------------------------------- before the plan: what this server offers

def prepare(ask, D, conf, given=None):
    """Plain answers to choose tokens that matter, the end tokens, the thinking marks, and which endpoints give rows. Returns (picks, known, budget possible, endpoints, lines "not tested", reference answers, refused pairs of endpoint and value)."""
    s = ask.s; lost = []; plain = {n: (-1 if n == "top_k" else v) for n, v in API.items()}; base = dict(who="request", value="nothing", near="alone", mode="greedy", sent=dict(plain, temperature=0), p={}, length=48); base["p"] = holds(base["sent"], D, {}, {})
    good = []
    for e in ENDPOINTS:
        c = dict(base, endpoint=e, n=4, length=12, group="look"); ask.wave("alone", [c], []); rows = [a for a in c.get("answers", []) if a["steps"] and a["steps"][0][2]]
        few = rows_of(s, e)
        if rows and few >= LEAST: good.append(e)
        elif rows: lost.append(f"{e}: at most {few} log-probabilities; at least {LEAST} are needed")
        else: lost.append(f"{e}: {c.get('refused', 'no log-probabilities returned')}")
    if not [e for e in good if e != "responses"]: raise NoRows("this server returns no log-probabilities: " + "; ".join(lost))      # Responses alone names tokens by text, and the lists need token numbers
    main = max((e for e in good if e != "responses"), key=lambda e: rows_of(s, e)); c = dict(base, endpoint=main, n=24, group="look"); t = time.time(); ask.wave("alone", [c], []); ask.tick = min(max((time.time() - t) / 48 / math.ceil(24 / ask.room), 0.002), 0.05) if isinstance(s, Client) else getattr(s, "tick", 0.02); ref = c["answers"]
    known = dict(ends=(), all_ends=False); ends = (conf or {}).get("eos_token_id")
    if ends is not None: known = dict(ends=tuple(ends if isinstance(ends, list) else [ends]), all_ends=True)
    mass = Counter()
    for a in ref:
        for _, _, top in a["steps"]:
            for x, lp in top: mass[x] += math.exp(lp)
    known["vocabulary"] = (conf or {}).get("vocab_size") or 1 + max((t for t in mass if isinstance(t, int)), default=0)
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
        free = [t for t in order[:40] if [t] not in ids]; alone = {x[0] for x in ids}; two = Counter((a[0], b[0]) for x in ref for a, b in zip(x["steps"], x["steps"][1:]) if isinstance(a[0], int)); sure = []      # and words of two tokens: the neighbours that come most often in the plain answers
        for (a, b), _ in two.most_common(60):
            if a in alone or b in alone or a in known["ends"] or b in known["ends"]: continue
            try: w = s.post("/detokenize", dict(model=s.model, tokens=[a, b]))["prompt"].strip(); x = [s.post("/tokenize", dict(model=s.model, prompt=p + w, add_special_tokens=False))["tokens"] for p in ("", " ")] if w.isascii() and re.fullmatch(r"[A-Za-z]+[ ,.]{0,2}[A-Za-z]*", w) else []
            except Exception: break
            if x and [a, b] in x and len(x[0]) == len(x[1]) == 2 and x[0][0] != x[1][0] and w not in bad: bad.append(w); sure += x      # the server forbids both forms, with and without a space before
            if len(sure) == 2 * PAIRS: break
        ids += sure
        picks = dict(allowed_token_ids=sorted(order[:400:2]), bad_words=bad, bad_words_tokens=ids, logit_bias={str(free[0]): -100, str(free[1]): -100, str(free[2]): -2}, logit_bias_greedy={str(free[0]): -100, str(free[1]): -3, str(free[3]): 4}, min_tokens=MIN, thinking_token_budget=BUDGET)
    marks = [s.post("/tokenize", dict(model=s.model, prompt=x, add_special_tokens=False))["tokens"] for x in ("<think>", "</think>")]; budget = False
    if [len(x) for x in marks] != [1, 1]: lost.append("thinking_token_budget: <think> and </think> are not single tokens of this model")
    else:
        known["think"] = (marks[0][0], marks[1][0]); c = dict(base, endpoint=main, n=2, length=8, value="thinking_token_budget", sent=dict(base["sent"], thinking_token_budget=BUDGET), group="look"); ask.wave("alone", [c], []); budget = "answers" in c
        if not budget: lost.append("thinking_token_budget: " + c["refused"])
        elif not any(known["think"][0] in [x[0] for x in a["steps"]] for a in c["answers"]): budget = False; lost.append("thinking_token_budget: the model does not start its answers with <think>")
    closed = set(); front = getattr(s, "front", None)
    for e in [e for e in good if front and front.changed() and ask.uneven.get(e)]:      # the model got more than the words we know: the repetition penalty also counts the tokens of the prompt
        lost.append(f"{e}, repetition_penalty: the server counts other prompt tokens there than /tokenize")
        if D and D["repetition_penalty"] != 1: good.remove(e)
        else: closed.add((e, "repetition_penalty"))
    if "responses" in good:                                                     # some tokenizers drop the space before a word: then two tokens have the same text, and the penalties cannot be followed by text
        x = ask.prompt_ids(0, True); names = ask.names(x)
        if s.post("/detokenize", dict(model=s.model, tokens=x))["prompt"] != "".join(names[t] for t in x):
            lost.append("responses, penalties: it names tokens by their text, and with this tokenizer different tokens have the same text")
            if D and any(D[n] != API[n] for n in PENALTIES): good.remove("responses")
            else: closed |= {("responses", n) for n in PENALTIES}
    every = [(e, v) for e in good for v in (*API, *LISTS) if legal((e, "request", v, "alone", "sampled"), D, budget, closed)]; cells = [dict(fill((e, "request", v, "alone", "sampled"), D, picks, known), n=1, group="look") for e, v in every]; [c.update(length=4) for c in cells if c["value"] not in ("min_tokens", "thinking_token_budget")]
    for i in range(0, len(cells), min(ask.room, ONCE)): ask.wave("alone", cells[i:i + min(ask.room, ONCE)], [])      # one short request for each value at each endpoint: a value that is refused takes no place in the plan
    for (e, v), c in zip(every, cells):
        if c.get("refused", "").startswith("refused"): closed.add((e, v)); lost.append(f"{e}, {v}: {c['refused']}")
    return picks, known, budget, good, lost, ref, closed


def scale(ask, ref, numbers=True):
    """How large are the scores before normalization? A repetition penalty q turns the best token s into second place when (lp_s + c) / q < lp_u + c. One-token greedy requests with rising q find that point, in two rounds, the second between the two values of the first.
    (least, most, middle) size of the best score, with a factor of FACTOR on both sides; without any such point the widest range that makes sense."""
    at = []; plain = {n: (-1 if n == "top_k" else v) for n, v in API.items()}
    if not numbers: return WIDE

    def one_row(y):
        """(the token that came, its row best first) of a one-token answer."""
        if isinstance(y, Exception): return None
        l = y["choices"][0]["logprobs"]; return int(l["tokens"][0][9:]), sorted(((int(k[9:]), v) for k, v in pairs(l["top_logprobs"][0])), key=lambda x: -x[1])
    for i, a in product((9, 15, 21, 27, 33, 39, 45), ref):
        if i >= len(a["steps"]) or len(at) >= 24: continue
        out = [x[0] for x in a["steps"][:i]]; S = shown(a["steps"][i], a["cut"], a.get("shown")); old = set(out) | set(a["prompt"]); u = next((x for x in S if x[0] not in old), None)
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
    if len(size) < 3: return WIDE
    return (size[0] / FACTOR, size[-1] * FACTOR, size[len(size) // 2], len(size))


# ---------------------------------------------------------------- the verdict

def add(x, y):
    for k, v in y.items(): x[k] = v if k not in x else [a + b for a, b in zip(x[k], v)] if k in ("logs", "names", "against", "fit", "lost") else x[k] + v
    return x


def in_text(c, ask):
    """The declared values of a Responses group with tokens named by their text, as its rows name them."""
    q = lambda p: {**p, "bias": {names[t]: b for t, b in p["bias"].items()}, "allowed": None if p["allowed"] is None else frozenset(), "bad": (), "ends": tuple(names.get(t, t) for t in p.get("ends", ())), "think": tuple(names[t] for t in p["think"]) if p.get("think") else None}
    ids = {t for p in [c["p"]] + [u for _, u in c["U"]] for t in p["bias"]} | {t for a in c["answers"] for t in a["prompt"]} | set(c["p"].get("think") or ()); names = ask.names(ids)
    c["p"] = q(c["p"]); c["U"] = [(w, q(u)) for w, u in c["U"] if u["allowed"] is None and not u["bad"]]
    for a in c["answers"]: a["prompt"] = [names[t] for t in a["prompt"]]


def judge(c, D, others, ask, size, run):
    """All answers of one group, against the declared values and the rest."""
    A = c["answers"]; few = min((a.get("shown", SHOWN) for a in A), default=SHOWN); c.setdefault("U", rivals(c["p"], D or API, others, few)); c["not"] = None
    if any(isinstance(x[0], str) for a in A for x in a["steps"][:1]) and not any(isinstance(t, str) for a in A for t in a["prompt"][:1]): in_text(c, ask)
    late = not all(a["whole"] or a.get("ended") and c["value"] == "min_tokens" and all(c["p"][n] == API[n] for n in PENALTIES) for a in A) and (any(c["p"][n] != API[n] for n in PENALTIES) or c["value"] in ("min_tokens", "thinking_token_budget"))
    if late or not any(a["steps"] for a in A): c["not"] = "the rows do not cover the whole answer" if late else "no rows came back"; return
    n = len(A); greedy = c["mode"] == "greedy"; c["lost"] = losses(c, D); q = {**c["p"], "lost": [u for _, _, u in c["lost"]], "hidden_end": any(a.get("ended") for a in A)}      # hidden_end: this server gives no row for the end token. Then nothing is counted from the steps where the end may come: the rows of the others alone would be a choice made by the token
    for U in ([], c["U"]) if greedy else (c["U"],):                             # greedy: the other explanations are looked at only after a contradiction
        c["R"] = {}
        for x in run(examine, A, [q] * n, [U] * n, [size] * n, [greedy] * n): add(c["R"], x)
        if greedy and not c["R"]["bad"] and not enough(c["R"]): break
    R = c["R"]
    if few < SHOWN and not R["bad"] and not enough(R) and 2 * R["used"] < R["rows"] and (greedy or together(evidence(R)) < math.log10(DOUBT)): c["not"] = f"{few} log-probabilities show too little: {R['used']:,} of {R['rows']:,} tokens could be judged"


def bar(groups): return math.log10(max(BAR, SURE * groups / PART["rows"]))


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
        what = "; ".join(w for w, _ in fits[:3]) + ("" if best == 0 else f" (explains all but {best} rows)") if fits else "nothing that was tried"; what = named(bad) or what; c["may"] = [named(bad)] if named(bad) else [w for w, _ in fits]
        return "wrong", f"{len(bad)} of {R['rows']} tokens contradict the declared values" + (", and all of them fit without any penalty" if free and best == 0 and any(c["p"][n] != API[n] for n in PENALTIES) else ""), what, bad[0]
    # "was ignored" is the first explanation of a list or a length; others must be clearly better
    E = evidence(R); e = together(E); score = [a + b + math.log(SURE) * (w in IGNORED.values()) for a, b, w in zip(R["logs"], R["names"], names)]; i = max(range(len(names)), key=score.__getitem__); c["parts"] = E; c["evidence"] = round(e, 1); seen, only = told(R, E, groups); what = names[i] if (R["names"][i] > -6 * len(bad) if bad else R["logs"][i] > math.log(SURE)) else "nothing that was tried explains it"
    c["may"] = [] if what.startswith("nothing") else [w for w, x in zip(names, score) if x >= score[i] - math.log(SURE)]      # all explanations that the tokens do not tell apart, 1,000 to 1
    if bad and named(bad): c["may"] = [named(bad)]
    if bad: return "wrong", f"{len(bad)} of {R['rows']} tokens cannot come with the declared values", named(bad) or what, bad[0]
    never = [k for k, q in R["due"].items() if not R["came"][k] and q > NEVER + math.log(groups)]
    if never: k = max(never, key=R["due"].get); return "wrong", f"{'token ' if isinstance(k, int) else ''}{k} is allowed, but never came; a right server does that once in 10^{R['due'][k] / math.log(10):.0f} times", what, None
    if only: what = "no value that was tried explains it"
    return "wrong" if e >= bar(groups) else "again" if e >= math.log10(DOUBT) else "right", seen, what, None


def lonely(c, groups):
    """Is the group accused only by tokens that cannot come, all of them in one answer, and judged by their text, or, with penalties, fewer than AGREE of them? Such an accusation has to show again in fresh requests: a mistake in
    following one answer would look the same. Tokens outside a list or an early end need no such care."""
    if c["state"] != "wrong" or not c.get("R"): return False
    bad = c["R"]["bad"] + (c["R"]["weak"] if enough(c["R"]) else []); follows = any(isinstance(b["token"], str) for b in bad) or len(bad) < AGREE and any(c["p"][n] != API[n] for n in PENALTIES)
    return bool(bad) and follows and not any(b["name"] for b in bad) and len({b["id"] for b in bad}) == 1 and (c["mode"] == "greedy" or together(evidence(c["R"])) < bar(groups))


def text(c): return (f"{c['endpoint']}, the later answers of requests with n = {c['sent']['n']} and {', '.join(n for n in (*API, *LISTS) if n in c['sent'] and c['sent'][n] not in (API.get(n), -1))} set ({c['mode']}), {NEAR[c['near']]}" if c["value"] == "n" else f"{c['endpoint']}, {c['value']} {WHO[c['who']]} ({c['mode']}), {NEAR[c['near']]}" if c["near"] != "-" else f"{c['endpoint']}, {c['value']} set by the request ({c['mode']}), as a neighbour of groups with other values, " + dict(early="starting before them and ending after them", end="starting before them and ending first", late="joining later")[c["group"].split("-")[1]])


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
    """Fresh requests for the undecided groups, up to ROUNDS in all, and once for the accused ones. Both go into the report. c["again"]: did the fresh requests alone
    speak against the server, too: at least 10 to 1 with the product of all rounds still above the bar, or once more a token that cannot come (settle() needs this)."""
    for c in groups:
        if lonely(c, len(groups)): c["state"] = "again"; c["seen"] += ", all in one answer"; c["rounds"] = [("again", c["seen"], c["what"])]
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
            if c["state"] == "wrong": c["again"] = v[0] == "wrong" or v[0] == "again" and together(list(map(plus, c.get("parts", [0.0] * 3), n["parts"]))) >= bar(len(groups)); continue
            if v[0] != "wrong" and c["mode"] == "greedy": c.update(state="right", seen=f"suspicious ({c['seen']}), but not when asked again: not counted"); continue
            c["parts"] = P = list(map(plus, c.get("parts", [0.0] * 3), n.get("parts", [0.0] * 3))); both = together(P); c["evidence"] = round(both, 1); only = P[0] < min(bar(len(groups)), max(P))      # each of the three evidences is multiplied over the rounds
            if v[0] == "wrong" and (n["R"]["bad"] or enough(n["R"]) or both >= bar(len(groups))): c["state"], c["seen"], c["what"], c["example"] = v      # a later round accuses by itself only by tokens that cannot come
            elif both >= bar(len(groups)): c.update(state="wrong", seen=f"{'the tokens do not come as often as their chances say (goodness of fit)' if only else 'other values explain the tokens better than the declared ones'}, 10^{both:.1f} to 1 in {turn} rounds together", what="no value that was tried explains it" if only else c["what"])
            elif both < math.log10(DOUBT) or turn == ROUNDS: c.update(state="right", seen=f"suspicious ({'; '.join(x[1] for x in c['rounds'])}): 10^{both:.1f} in all, not counted")
            if c["state"] == "wrong": c["again"] = v[0] != "right"


def settle(groups, T):
    """One rule for all tests, on top of the bars: WRONG needs two sets of requests that do not share an answer. Either two findings (two groups, or a group and a test of the text), or one that its own fresh requests show again (c["again"],
    see repeat() and portions()). A finding that stands alone is told on the page and not counted. The other tests hold the rule by themselves: a comparison of the text rests on many questions, stop tokens and schemas are accused after two
    answers, one of them asked afresh, and judge_draws() asks both halves of the answers. The rule only takes accusations away, so the limit of 1 in 1,000 stays. It helps against an accident, not against a wrong assumption, which would come back."""
    bad = [c for c in groups if c["state"] == "wrong"]; T = T or {}; lists = [k for *_, k in T.get("lists", []) if k]; n = len(bad) + len(T.get("bad", [])) + len(lists)
    if n != 1: return
    for c in bad:
        if not c.get("again"): c.update(state="right", seen=f"suspicious ({c['seen']}), but no second set of requests shows it: not counted")
    if lists == [1]: T["state"] = "right"; T["lists"] = [(*x[:-1], 0) for x in T["lists"]]; T.setdefault("told", []).append("One answer held a token outside allowed_token_ids, and nothing else shows it: not counted as wrong")


def check(server, prompts, D, conf, out, picks=None, run=map, say=print, room=None, words=None, seed=1):
    """words: a function that asks and judges the part without log-probabilities, given the defaults; it runs while the rows are judged."""
    t0 = time.time(); ask = Asker(server, prompts); ask.seed = seed; ask.room = room or ask.room; few = ask.room < ONCE
    if D is None and conf is not None: D = {k: v for k, v in conf.items() if k in API and v is not None}; say(f"the server's defaults, from the model: {D}")
    D = None if D is None else {**API, **D}; 
    try: picks, known, budget, good, lost, ref, closed = prepare(ask, D, conf, picks)
    except NoRows as x:
        if not words: raise
        T = asked_too(server, prompts, words(D), ask, [], seed); return write(server, [], [], (0, 0, 0, 0), ask, None, D, out, 0, time.time() - t0, say, T, str(x))
    size = scale(ask, ref, "completions" in good); say(f"plain answers: {time.time() - t0:.0f} s, {ask.tick * 1000:.0f} ms a token; best scores {size[0]:.0f} to {size[1]:.0f} from {size[3]} points")
    if D is None: lost.append("values left out: the server's defaults are not known (give --defaults)")
    plan = [dict(fill(c, D, picks, known, few, rows_of(server, c[0])), group=f"g{i}") for i, c in enumerate(pairwise(D, budget, good, closed, seed))]; beside = [dict(f, group=f"n{i}") for i, f in enumerate(neighbours(picks, D, known))]
    beside = [f for f in beside if f["endpoint"] in good and not any((f["endpoint"], v) in closed for v in f["value"].split(" and "))]; others = [f["p"] for f in beside]; say(f"plan: {len(plan)} groups, {sum(c['n'] for c in plan)} answers")
    waves = in_waves(plan)
    for i, (near, cells) in enumerate(waves): ask.rounds(near, cells, beside); i % 5 or say(f"wave {i + 1} of {len(waves)}: {near}, {time.time() - t0:.0f} s")
    groups = plan + ask.extra; asked = time.time() - t0

    def first():
        for c in groups:
            if "answers" in c: judge(c, D, others, ask, size, run)
            c["state"], c["seen"], c["what"], c["example"] = ("not tested", c["refused"], "", None) if "refused" in c else ("not tested", c["not"], "", None) if c["not"] else verdict(c, len(groups)); c["rounds"] = [(c["state"], c["seen"], c["what"])]
    with ThreadPoolExecutor(1) as aside: judged = aside.submit(first); T = words(D) if words else None; judged.result()
    say(f"judged: {time.time() - t0:.0f} s")
    brief(ask, good, D, picks, known, closed, groups, others, size, run); later(ask, good, D, picks, known, closed, groups, lost, others, size, run, few); beam(ask, good, picks, known, groups, lost)      # before the repeats, so that two servers get the same requests here
    repeat(ask, groups, beside, D, picks, known, others, size, run)
    for c in groups:
        if "R" in c and c["state"] == "right" and c["mode"] == "greedy" and c["R"]["tells"] == 0 and (c["value"] in PENALTIES or c["value"] in ("logit_bias", "bad_words", "allowed_token_ids")) and c["who"] in ("request", "differs") and c["near"] != "-": lost.append(f"{text(c)}: no row where the value matters")
    other = [(c["endpoint"], s[0], came_as(s)) for c in groups for a in c.get("answers", []) for s in a["steps"] if isinstance(s[0], str) and came_as(s) != [s[0]]]
    if other: e, a, b = other[0]; lost.append(f"{e}: {count(len(other), 'returned token')} had another name than in the row beside it, for example {json.dumps(a, ensure_ascii=False)} for {json.dumps(b[0], ensure_ascii=False)}; which token came was found by its score" + (f", and left open {count(sum(len(x[2]) > 1 for x in other), 'time')}" if any(len(x[2]) > 1 for x in other) else ""))
    lost += [f"{text(c)}: {c['seen']}" for c in groups if c["state"] == "not tested"] + ["responses: allowed_token_ids, bad_words and min_tokens (the endpoint has no such fields)"] * ("responses" in good) + ([f"top_k {D['top_k']} of the server: judged only by how often tokens outside the row come, because a row shows {SHOWN} scores: a top_k close to it would look the same"] if D and D["top_k"] > SHOWN else [])
    for e in good:                                                              # an endpoint that gives fewer log-probabilities: one line for its groups
        n = rows_of(server, e); G = [c for c in groups if c["endpoint"] == e]; short = [c for c in G if c["state"] == "not tested" and c["seen"].startswith(f"{n} log-probabilities show")]
        if n < SHOWN: lost = [x for x in lost if x not in {f"{text(c)}: {c['seen']}" for c in short}]; lost.insert(0, f"{e}: it gives {n} log-probabilities, not {SHOWN}: {len(short)} of {len(G)} groups could not be judged" + (f" ({some((c['value'] for c in short), 9)})" if short else ""))
    if T: moving(T[0], drift(groups))
    portions(ask, good, groups, lost, run); T = asked_too(server, prompts, T, ask, good, seed); say(f"stop tokens, schema, many tokens in one setting: {time.time() - t0:.0f} s")
    return write(server, groups, lost, size, ask, picks, D, out, asked, time.time() - t0, say, T)


def later(ask, good, D, picks, known, closed, groups, lost, others, size, run, few):
    """Requests that ask for several answers (n): a server can lose a value in all answers but the first. Together the two groups set every sampling value and logit_bias, and only the later answers are judged."""
    e = next((e for e in ("chat", "completions") if e in good), None)
    for i, values_ in enumerate(MANY if e else ()):
        sent = {n: -1 if n == "top_k" else v for n, v in API.items()} | {n: v for n, v in values_.items() if (e, n) not in closed} | ({"logit_bias": picks["logit_bias"]} if i == 0 and (e, "logit_bias") not in closed else {})
        c = dict(endpoint=e, who="request", value="n", near="alone", mode="sampled", group=f"later{i}", sent=dict(sent, n=ANSWERS), p=holds(sent, D, picks, known), n=3 if few else 8, length=LENGTH["sampled"]); groups.append(c); ask.rounds("alone", [c], [])
        if "answers" in c and "refused" not in c: judge(c, D, others, ask, size, run)
        c["state"], c["seen"], c["what"], c["example"] = ("not tested", c["refused"], "", None) if "refused" in c else ("not tested", c["not"], "", None) if c["not"] else verdict(c, len(groups)); c["rounds"] = [(c["state"], c["seen"], c["what"])]


BRIEF = ("completions", "greedy", 2), ("completions", "greedy", 5), ("completions", "sampled", 8), ("chat", "greedy", 4), ("chat", "sampled", 3), ("chat", "greedy", 10), ("batch", "greedy", 6)


def brief(ask, good, D, picks, known, closed, groups, others, size, run):
    """Questions with an answer of one word, a small min_tokens and no penalty. The model wants to end at once, so the end token has nearly all the chance at the first step where it is allowed. Two contradictions, both read from the rows:
    an end before min_tokens, and another token at a step where the end is allowed and surely the best."""
    for e, mode, least in BRIEF:
        if e not in good or (e, "min_tokens") in closed: continue
        sent = {n: -1 if n == "top_k" else v for n, v in API.items()} | dict(min_tokens=least) | (dict(temperature=0) if mode == "greedy" else dict(top_p=0.9)); sent = {n: v for n, v in sent.items() if (e, n) not in closed}
        c = dict(endpoint=e, who="request", value="min_tokens", near="alone", mode=mode, group=f"brief-{e}-{least}", sent=sent, p=holds(sent, D, picks, known), n=8, length=least + 6); groups.append(c); ask.rounds("alone", [c], [])
        if "answers" in c and "refused" not in c: judge(c, D, others, ask, size, run)
        c["state"], c["seen"], c["what"], c["example"] = ("not tested", c["refused"], "", None) if "refused" in c else ("not tested", c["not"], "", None) if c["not"] else verdict(c, len(groups)); c["rounds"] = [(c["state"], c["seen"], c["what"])]


def portions(ask, good, groups, lost, run, answers=80, length=250, k=5, asked=8, each=3000, copies=50):
    """Many tokens in one setting, temperature 1 and top_k 5, for shifts that are too small for the other groups: 80 long answers (shares() of more.py: does every place among the allowed tokens get its share?), and 8 other prompts
    with 3,000 answers of 4 tokens each, so that the same places come again (same_place(): shifts that go another way in each place). After the repeats of the other groups. A round that speaks against the server, 10 to 1 or more, is asked again with other prompts,
    up to ROUNDS in all. WRONG: the product of the rounds reaches the bar and the last one alone speaks against the server, too (or tokens that cannot come, in two rounds)."""
    e = next((e for e in ("completions", "chat") if e in good), None); most = rows_of(ask.s, e) if e else 0; cut_ = e != "completions"; k = min(k, most - 1 - cut_)
    if more is None or k < 2: lost.append("many tokens in one setting: " + ("more.py is missing" if more is None else "too few log-probabilities")); return
    n = k + 2 + cut_ if most >= k + 2 + cut_ else most; sent = {x: v for x, v in API.items()} | dict(top_k=k); c = dict(endpoint=e, who="request", value="the shares of the tokens", near="alone", mode="sampled", group="portions", sent=sent, p={**NOTHING, **API, "top_k": k}, n=answers, what="", example=None, lost=[]); groups.append(c); room = min(ask.room, 120)

    def ask_(plan):
        """plan: [(prompt, tokens, answers in one request)]. The answers of each prompt, in the order of the plan."""
        out = {}
        for at in range(0, len(plan), room):
            J = []
            for i, long, m in plan[at:at + room]:
                b = dict(model=ask.s.model, **sent, ignore_eos=True, return_tokens_as_token_ids=True) | (dict(n=m) if m > 1 else {})
                J.append((0, ENDPOINTS[e], b | (dict(prompt=ask.prompt_ids(1000 + i), max_tokens=long, logprobs=n) if e == "completions" else dict(messages=ask.words(1000 + i), max_completion_tokens=long, logprobs=True, top_logprobs=n, chat_template_kwargs=dict(enable_thinking=False)))))
            for (i, long, m), y in zip(plan[at:], ask.s.play(J)):
                try: out.setdefault(i, []).extend(ask.read(e, y, [dict(id=f"many-{i}", prompt=[], cut=cut_, length=long)] * m))
                except Exception as x: c["refused"] = f"{type(x).__name__}: {str(x)[:200]}"
        return out
    little = ask.room < 100; rows = lambda a: [(w[0] if len(w) == 1 else tuple(w), shown([w[0], *x[1:]], a["cut"], n)) for x in a["steps"] for w in [came_as(x)]]; need = math.log10(SURE / PART["shares"]); total = 0.0; c.update(answers=[], rounds=[])      # little: a server with few places, fewer answers
    def one(turn):
        """One round with prompts of its own: (state, what was seen, what, evidence)."""
        at = answers * 2 * (turn - 1); P = range(at + answers, at + answers + asked); long = ask_([(i, length, 1) for i in range(at, at + answers)])
        same = ask_([(i, 4, copies) for _ in range(each // copies // (1 + little)) for i in P]) or ask_([(i, 4, 1) for _ in range(each // 4) for i in P])      # the second: a server without n
        parts = [dict(a, round=turn) for X in (long, same) for A in X.values() for a in A]
        if any(len(x[2]) > n + 1 for a in parts for x in a["steps"][:1]): return "not tested", "the server gives another number of log-probabilities than asked for", "", 0.0      # then shown() could not tell which tokens are the best ones
        if len(long) < answers / 2: return "not tested", c.get("refused", "no answer"), "", 0.0
        c.pop("refused", None); X = [[rows(a)] for A in long.values() for a in A] + [[rows(a) for a in A] for A in same.values()]; Y = [[rows(a) for a in A] for A in same.values()]
        r = more.joined(list(run(more.shares, X, [k] * len(X))), list(run(more.same_place, Y, [k] * len(Y)))); c["answers"] += parts
        if turn == 1 or r["never"] or r["evidence"] >= math.log10(DOUBT): c["portions"] = {x: r[x] for x in ("tokens", "skipped", "evidence", "shares", "places", "what", "gain")}
        if r["never"]: t, row = r["never"][0]; c["example"] = dict(token=t, row=row); return "wrong", f"{len(r['never']):,} of {r['tokens'] + r['skipped'] + len(r['never']):,} tokens cannot come with top_k {k}", f"top_k was ignored, or is larger than {k}", r["evidence"]
        if not r["tokens"]: return "not tested", "no token could be judged", "", 0.0
        e = r["evidence"]; return "wrong" if e >= need else "again" if e >= math.log10(DOUBT) else "right", f"over {r['tokens']:,} tokens at temperature 1 and top_k {k} the tokens do not come as often as their chances say, 10^{e:.1f} to 1" + (f"; most of all {r['what']}: on average {r['gain']:+.2%}" if r["shares"] > r["places"] else "; the shift goes another way in each place"), "no value that was tried explains it", e
    for turn in range(1, ROUNDS + 1):                                           # the evidences are multiplied; a round above 10 to 1 is followed by another, and one round alone never accuses
        v = one(turn); c["rounds"].append(v[:3]); total += v[3]; c.update(state="right", evidence=round(total, 1), bar=round(need, 1), seen="", what="")
        if v[0] == "not tested" and turn == 1: c.update(state="not tested", seen=v[1], rounds=[]); lost.append(f"many tokens in one setting: {v[1]}"[:200]); return
        if turn > 1 and v[0] != "right" and (total >= need or v[0] == c["rounds"][-2][0] == "wrong" and "cannot come" in v[1]): c.update(state="wrong", again=True, seen=v[1] + f" in round {turn}, 10^{total:.1f} to 1 in all {turn} rounds together", what=v[2]); return
        if v[0] == "not tested" or total < math.log10(DOUBT) and "cannot come" not in v[1]: break
    if len(c["rounds"]) > 1: c["seen"] = f"suspicious ({'; '.join(x[1] for x in c['rounds'])}): 10^{total:.1f} in all, not counted"


STATED = {"response_format with stop_token_ids": "xgrammar"}                    # a test that counts only with this structured_outputs_backend in --defaults


def asked_too(server, prompts, T, ask, good, seed):
    """The tests of more.py that read the text: stop tokens, stop strings, a JSON schema, and an endpoint without log-probabilities against chat. They join the report of the text, each p scaled so that all share the one bar of the text."""
    x, keep = T or (None, None)
    if more is None: x and x["not_asked"].append("stop tokens, JSON schema, single values at responses: more.py is missing"); return T
    x = x if x is not None else dict(state="not judged", why="", tests=[], bad=[], lists=[], tokens=0, seconds=0, not_asked=[]); [x.setdefault(k, v) for k, v in dict(tests=[], bad=[], lists=[], tokens=0, seconds=0, not_asked=[]).items()]; t0 = time.time(); room = min(ask.room if ask else 100, 100); bar_ = PART["text"] / SURE; out = []

    def post(path, b):
        r = server.post(path, b); u = (r.get("usage") or {}) if isinstance(r, dict) else {}; x["tokens"] += u.get("completion_tokens") or u.get("output_tokens") or 0; return r
    paths = [ENDPOINTS[e] for e in ("chat", "completions") if server.engine != "sglang" or e == "chat"]
    try: tests, quiet, log = more.ends(post, server.model, prompts, paths, room, seed, server.engine != "sglang")
    except Exception as y: tests, quiet, log = [], [f"stop tokens, JSON schema: {type(y).__name__}: {str(y)[:150]}"], []
    for z in tests:                                                             # a stop token beside a schema: not every backend of the stock engine holds it back, so it is wrong only where the operator has said that the backend is one that does
        only = z["wrong"] and z["value"] in STATED and getattr(server, "backend", None) != STATED[z["value"]]; out.append(dict(test=z["test"], family="asked", p=0.0 if z["wrong"] and not only else 1.0, note=z["note"], sent=z["sent"], **(dict(reported=True) if only else {})))
        if only: x.setdefault("told", []).append(f"REPORTED, not counted as wrong: {z['test']}: a stop token ended the JSON before it was complete ({z['note']}). The backend {STATED[z['value']]} holds stop tokens back until the JSON is complete, others may not; if this server runs {STATED[z['value']]}, add \"structured_outputs_backend\": \"{STATED[z['value']]}\" to --defaults and it counts")
    if server.engine != "sglang" and "responses" not in good:                    # with rows, the rows judge this endpoint
        word = None
        for w in (" the", " and", " one", "yes"):
            try: t = post("/tokenize", dict(model=server.model, prompt=w, add_special_tokens=False))["tokens"]
            except Exception: break
            if len(t) == 1: own = post("/detokenize", dict(model=server.model, tokens=t))["prompt"].strip()
            if len(t) == 1 and own: word = t[0], own; break
        try: tests, q, tell, l = more.apart(post, server.model, room, seed, word=word)
        except Exception as y: tests, q, tell, l = [], [f"responses, single values: {type(y).__name__}: {str(y)[:150]}"], [], []
        out += [dict(test=z["test"], family="apart", p=min(1.0, z["p"] * (len(more.ONE) + len(more.OTHERS) + 1) * PART["text"] / PART["apart"]), note=z["note"]) for z in tests]; quiet += q; log += l; x.setdefault("told", []).extend(tell)
        if tests and "responses" in x.get("empty", []): x["empty"].remove("responses"); x["not_asked"] = [y for y in x["not_asked"] if not y.startswith("responses: not judged at this endpoint")] + ["responses: most values left out, and values other than " + ", ".join(z["value"] for z in tests) + ": the short answers were empty"]
    x["tests"] += out; x["bad"] += [z for z in out if z["p"] <= bar_]; x["not_asked"] += quiet; x["seconds"] = round(x["seconds"] + time.time() - t0, 1)
    if any(z["p"] <= bar_ for z in out): x["state"] = "wrong"
    elif out and x["state"] == "not judged" and not x["why"]: x["state"] = "right"
    return x, dict(keep or {}, more=log)


def beam(ask, good, picks, known, groups, lost):
    """Beam search: one beam is a greedy answer; with several, each token must be allowed and among the best 2 x beams + 1 of its row, and the beams must come best first."""
    def one(e, width, allow):
        base = {n: (-1 if n == "top_k" else v) for n, v in API.items()}; places_ = rows_of(ask.s, e) - (e != "completions"); c = dict(endpoint=e, who="request", value="use_beam_search", near="alone", mode="greedy", group=f"beam-{e}-{width}", sent=dict(base, temperature=0, use_beam_search=True, **({"n": width} if width > 1 else {}), **({"allowed_token_ids": picks["allowed_token_ids"][::4]} if allow else {})), p={}, n=4, length=16)
        c["p"] = holds(c["sent"], API, picks, known); jobs = ask.build(c, 0, 0); found = []; answers = []; c.update(U=[], state="right", seen="", what="", example=None)
        for (_, _, b), r, m in zip([j for j, _ in jobs], ask.s.play([j for j, _ in jobs]), [m for _, m in jobs]):
            try: X = ask.read(e, r, m * width)
            except Exception as x: c.update(state="not tested", seen=f"beam search: {str(x)[:160] or type(x).__name__}"); break
            answers += X; score = [sum(s[1] for s in a["steps"]) / max(len(a["steps"]), 1) for a in X]
            for a in X:
                for i, s in enumerate(a["steps"]):
                    S = shown(s, a["cut"], a.get("shown")); place = sum(x > s[1] + TOL for t, x in S if not allow or t in c["p"]["allowed"])
                    if allow and not set(came_as(s)) & set(c["p"]["allowed"]): found.append((a, i, s, "this token is not in allowed_token_ids"))
                    elif place > (2 * width if width > 1 else 0): found.append((a, i, s, f"{place} tokens are better, with {width} beams"))
            if len(X) != width: found.append((m[0], 0, ["", 0, []], f"{len(X)} answers for {width} beams"))
            elif any(x < y - TOL for x, y in zip(score, score[1:])): found.append((X[0], 0, X[0]["steps"][0], f"the beams do not come best first: {[round(x, 3) for x in score]}"))
        c["answers"] = answers
        if c["state"] == "right" and not any(a["steps"] and a["steps"][0][2] for a in answers): c.update(state="not tested", seen="beam search returns no rows")
        elif not found and c["state"] == "right" and places_ <= (2 * width if width > 1 else 0): c.update(state="not tested", seen=f"beam search: {places_} sure places in a row cannot tell with {width} beams")
        elif found and c["state"] == "right": a, i, s, why = found[0]; c.update(state="wrong", seen=f"beam search: {len(found)} contradictions", example=dict(id=a["id"], step=i, token=s[0], why=why, row=s[2]))
        c["rounds"] = [(c["state"], c["seen"], "")]; return c
    for e, width in product([e for e in ("completions", "chat") if e in good], (1, 3)):
        c = one(e, width, width > 1); lists = width > 1
        if c["state"] == "not tested" and lists: lost.append(f"{e}, beam search with allowed_token_ids: {c['seen']}"); lists = False; c = one(e, width, False)
        if c["state"] == "wrong": c["rounds"] += one(e, width, lists)["rounds"]; c["again"] = c["rounds"][-1][0] == "wrong"
        groups.append(c)


# ---------------------------------------------------------------- the part without log-probabilities

def without(x, gone, why):
    """The report of the text without the tests that cannot be judged on this server. The others keep their p, which counts the removed ones too. Returns how many of the removed ones had accused."""
    out = [z for z in x.get("tests", []) if gone(z)]
    if not out: return 0
    x["tests"] = [z for z in x["tests"] if not gone(z)]; bad = [z for z in x["bad"] if gone(z)]; x["bad"] = [z for z in x["bad"] if not gone(z)]; x["not_asked"] = [why] + x["not_asked"]; x["state"] = "wrong" if x["bad"] or any(k for *_, k in x["lists"]) else "not judged" if x["why"] or not x["tests"] else "right"; return len(bad)


def on_board(z):
    """Does this test need scores that hold still? The boards do: their scores are measured once, at the start, and the 64 answers of a request count as 64 draws, although a score that moves moves for all of them. Not so the
    comparisons of single answers (left out against written out, endpoints, ordinary text), and that a bias of 99 decides."""
    return z["family"] in ("chances", "draws") and not z["test"].startswith("logit_bias of 99") or "board" in z["test"]


def moving(x, seen):
    """On some servers the scores of the same prompt move from request to request (quantized mixtures of experts, for example), by more than the 0.45 that the boards of the text allow for each token. Then the boards say nothing, whatever
    they show. seen: what shows that the scores moved, or ""."""
    if seen: without(x, on_board, f"boards (tokens with known chances, draws by seed): the scores of the same prompt move on this server ({seen}); that is no sampling value")


def drift(groups):
    """The first rows of answers to the same prompt: how many scores moved by more than 0.45, after the shift that all share? They come before bias, penalties and filters, so no wrong sampling value can move them. Returns a sentence if it is more than 1%."""
    X = {}; moved = pairs_ = 0
    for c in groups:
        if c["endpoint"] != "responses" and c["value"] not in ("min_tokens", "thinking_token_budget", "use_beam_search") and c["group"] != "portions":      # its prompts are not kept
            for a in c.get("answers", []):
                if a["steps"]: X.setdefault((c["endpoint"], *a["prompt"]), []).append(dict(map(tuple, a["steps"][0][2])))
    for first, *rest in X.values():
        for y in rest:
            d = sorted(first[t] - y[t] for t in first if t in y); m = d[len(d) // 2] if d else 0; pairs_ += len(d); moved += sum(abs(z - m) > 0.45 for z in d)
    return f"{moved / pairs_:.0%} of the log-probabilities of the first token moved by more than 0.45 when the prompt was sent again" if pairs_ and moved > 0.01 * pairs_ else ""


def nearly_empty(path, b, r):
    """(endpoint, [is this answer without token numbers and with hardly any text?]). Such an answer shows nothing: a model that always thinks, for example, spends the few tokens asked for on thinking, which Responses does not return."""
    e = next((k for k, v in ENDPOINTS.items() if v == path), None); n = next((b[k] for k in ("max_tokens", "max_completion_tokens", "max_output_tokens") if b.get(k)), 0)
    if not e or n < 4 or not isinstance(r, dict): return e, []
    if e == "responses": X = ["".join(c.get("text") or "" for o in r.get("output") or [] for c in o.get("content") or [])]
    else: X = [None if c.get("token_ids") else (c.get("text") if e == "completions" else (c.get("message") or {}).get("content")) or "" for c in r.get("choices") or []]
    return e, [x is not None and len(x) < n / 4 for x in X]      # a token has about four characters


def emptied(x, came):
    """Takes the tests out that compare the answers of an endpoint that gave mostly empty ones. came: {endpoint: what nearly_empty() said}. Empty answers are equal to each other and different from those of every other endpoint, and both say
    nothing. The tests over all endpoints stay: they count sets with a difference, and such an endpoint adds none."""
    x["empty"] = [e for e, X in came.items() if 2 * sum(X) > len(X)]
    for e in x["empty"]: without(x, lambda z: z["test"].startswith(e + ",") or e in ("responses", "chat") and z["test"].startswith("responses against chat"), f"{e}: not judged at this endpoint: the answers were empty ({sum(came[e])} of {len(came[e])})")


def ask_text(server, prompts, D, room=100, seed=1):
    """pathself2.py, as it is: about 100,000 tokens, 270 tests. SGLang, or a server that does not give the token numbers of a conversation: only its first part (pathself.py), each value left out against written out; for SGLang only
    at the chat endpoint, because the others do not fill in the model's defaults or have no seed, which is no defect. A field that such a server does not have is never sent. Returns (report, everything needed to judge again)."""
    try: import pathself as S, pathself2 as P
    except ImportError as x: return dict(state="not judged", why=f"the Python package {x.name} is missing"), None
    ours = server.engine == "sglang"; D = {n: v for n, v in (D or {}).items() if not ours or n not in PENALTIES[:2]}

    def once(path, b):
        t = time.time()
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(server.url + path, json.dumps(b).encode(), server.headers()), timeout=180).read())
        except urllib.error.HTTPError as e: raise S.Refused(f"{e.code} {e.read()[:150].decode(errors='replace')}")
        finally: getattr(server, "all", []).append((t, time.time()))
    front = getattr(server, "front", None) or Front(); scores = {}; came = {}

    def post(path, b):
        r = front.call(once, path, b); e, X = nearly_empty(path, b, r); came.setdefault(e, []).extend(X)
        if len(b.get("allowed_token_ids") or ()) == 2 and b.get("max_tokens") == 1 and b.get("temperature") == 0: scores.setdefault((tuple(b["prompt"]), *b["allowed_token_ids"]), []).append((path, b, r["choices"][0].get("token_ids")))      # the greedy questions that measure the scores of a board
        return r

    def held():
        """Do the greedy questions at both ends of the room, 0.45 above and below each measured score, answer as they must? They are the last two of each token, and asked in any case. After an accusation they are asked once more."""
        X = [x[-2:] for x in scores.values() if len(x) >= P.STEPS + 2]; bad = sum(x[2] == y[2] for x, y in X)
        if bad: return f"{bad} of {len(X)} were not where they had just been measured"
        if any(on_board(z) for z in x_["bad"]):
            def again(y):
                try: return post(*y[:2])["choices"][0].get("token_ids") != y[2]
                except Exception: return False
            with ThreadPoolExecutor(room) as pool: k = sum(pool.map(again, [y for pair in X for y in pair]))
            if k: return f"{k} of {2 * len(X)} questions about them got another answer at the end"
        return ""

    def careful(path, b):
        if path == "/tokenize" and "messages" not in b: return dict(tokens=[])
        if path == "/tokenize" or ours and path != ENDPOINTS["chat"] or "allowed_token_ids" in b: raise S.Refused("not asked: this server is " + ("SGLang" if ours else "one that does not give token numbers"))
        return post(path, b)
    small = ours
    try:
        if not ours:
            try: post("/tokenize", dict(model=server.model, messages=[dict(role="user", content="a")], chat_template_kwargs=dict(enable_thinking=False)))["tokens"]
            except (S.Refused, KeyError, TypeError): small = True
        if small:
            x = S.check(careful, server.model, prompts, D, 40000, room, seed); n = len(x["tests"]); keep = None; tests = [dict(test=z["test"], family="version 1", p=min(1.0, z["p"] * n), note=f"the odd one in {z['odd']} of {z['differ']} sets that differ, {z['sets']} asked") for z in x["tests"]]; ok = x["measured"]
            skipped = [k for k in x["not_asked"] if "not asked: this server" not in k] + ["only values left out against written out" + (", at the chat endpoint of SGLang; it lacks allowed_token_ids, bad_words and batch chat, and its other endpoints do not fill in the model's defaults or have no seed" if ours else ": this server does not give the token numbers of a conversation")]
        else: x, keep = P.check(post, server.model, prompts, D, room=room, seed=seed); tests = x["tests"]; ok = x["measured"] or not any(z["family"] == "version 1" for z in tests) and not x["missing"] and x["measured_families"]["pairs"] and x["lost"] <= 0.1 * sum(map(len, keep["lines"])); skipped = x["not_asked"]      # without defaults of its own there is nothing to leave out
    except Exception as e: return dict(state="not judged", why=f"{type(e).__name__}: {str(e)[:200]}"), None
    x_ = dict(state="wrong" if any(z["p"] <= PART["text"] / SURE for z in tests) or any(k for *_, k in x["lists"]) else "right" if ok else "not judged", why="" if ok else f"too many requests without an answer: {'; '.join(skipped)[:200]}", tests=tests, bad=[z for z in tests if z["p"] <= PART["text"] / SURE], lists=x["lists"], tokens=x["tokens"], seconds=x["seconds"], not_asked=skipped)
    if front.changed() and any(z["test"].startswith("responses against chat") for z in x_["tests"]):
        why = front.other_prompt(once, server.model)
        if why: without(x_, lambda z: z["test"].startswith("responses against chat"), why)
    emptied(x_, came)
    if not small: moving(x_, held())
    return x_, keep


# ---------------------------------------------------------------- the page: what was asked, what was applied

ROWS = 14; NEVER_TESTED = "streaming, tools, grammars other than one small JSON schema, whether the log-probabilities themselves are right"


class Workers:
    """map() over processes. If a process cannot be started or ends early, the same work is done once more by new ones, then in this process: the functions only compute, so the result is the same."""
    def __init__(self, n): self.n = n; self.lock = threading.Lock(); self.pool = self.new()

    def new(self): return ProcessPoolExecutor(self.n, mp_context=multiprocessing.get_context("spawn"))

    def __enter__(self): return self

    def __exit__(self, *x): self.pool.shutdown()

    def map(self, f, *X):
        X = list(zip(*X))
        for _ in range(2):
            pool = self.pool
            try: return list(pool.map(f, *zip(*X))) if X else []
            except (BrokenExecutor, BrokenPipeError, RuntimeError) as e:
                if type(e) is RuntimeError and "after shutdown" not in str(e): raise      # the other thread has replaced the pool meanwhile
                with self.lock:
                    if self.pool is pool: self.pool = self.new(); pool.shutdown(wait=False)
        return [f(*x) for x in X]


class Timed(Client):
    """Also notes when requests ran at each endpoint."""
    def __init__(self, *x, **y): super().__init__(*x, **y); self.when = {}; self.run = None; self.all = []

    def post(self, path, body):
        t = time.time()
        try: return super().post(path, body)
        finally: self.when.setdefault(path, []).append((t, time.time())); self.all.append((t, time.time()))


def silent(times, least=10):
    """(seconds in all, the longest) of the times of at least 10 s in which requests waited and not one was answered."""
    x = sorted((b, a) for a, b in times); low = math.inf; gaps = []
    for i in range(len(x) - 1, -1, -1): low = min(low, x[i][1]); gaps.append(x[i][0] - max(low, x[i - 1][0] if i else -math.inf))
    gaps = [g for g in gaps if g >= least]; return sum(gaps), max(gaps, default=0)


def busy(times):
    """Seconds in which at least one of these requests ran."""
    total = end = 0.0
    for a, b in sorted(times): total += max(b - max(a, end), 0.0); end = max(end, b)
    return total


def rows_of(server, endpoint): f = getattr(server, "front", None); return f.rows(endpoint) if f else SHOWN      # how many log-probabilities this endpoint gives


def cut(text, n): return text if len(text) <= n else text[:n - 3] + "..."


def some(words, most=4): words = list(dict.fromkeys(words)); return ", ".join(words[:most]) + (f" and {len(words) - most} more" if len(words) > most else "")


def plain_rows(steps):
    """Rows as the traffic part reads them. Texts become numbers that do not depend on which token came; two shown tokens with the same text cannot be told apart, so that row is left out."""
    num = lambda t: zlib.crc32(t.encode()) if isinstance(t, str) else t; return [(num(t), {**{num(k): v for k, v in top}, num(t): exact(t, own, dict(map(tuple, top)))}) for t, own, top in steps if len({k for k, _ in top}) == len(top)]


def reading(steps, p, shown_):
    """The sums over values of one answer. shown_: chat, batch chat and Responses give 20 places with the returned token among them, so there only the best 19 are sure."""
    global SHOWN
    SHOWN = shown_
    try: return examine_traffic(plain_rows(steps), p, "vllm", tries(p, "vllm"))[2]
    finally: SHOWN = 20


def heat(groups):
    """The temperature alone, without filters: the nearby values of rivals() that the tokens still allow, or None. The chances are compared given that the token is among those shown, so both sides are exact, up to
    LEAK for each row and 1% for rows with a little doubt: that much is taken off before a value counts as ruled out, 1,000 to 1."""
    t = groups[0]["p"]["temperature"]; logs = Counter({t: 0.0}); rows = sum(c["R"]["used"] for c in groups)
    for c in groups:
        for (_, u), x in zip(c["U"], c["R"]["logs"]):
            if u["temperature"] != t and all(u[k] == c["p"][k] for k in (*API, *NOTHING) if k != "temperature"): logs[u["temperature"]] += x
    out = [v for v, x in logs.items() if x <= -math.log(SURE) - 0.011 * rows]; low = max((v for v in out if v < t), default=None); high = min((v for v in out if v > t), default=None); left = [v for v in logs if (low is None or v > low) and (high is None or v < high)]
    return None if t == 1 or low is None and high is None else span(dict(allowed=(min(left), max(left)), beside=(low, high)), "temperature")


def applied(groups, run):
    """Which values the tokens of the right groups allow, for groups that use filters only: {(endpoint, who, value): in words}. Read by measure(), as in saved traffic; a description that never changes a verdict."""
    global SHOWN
    C = {}; out = {}; n_of = {c["endpoint"]: a["shown"] for c in groups for a in c.get("answers", [])[:1] if "shown" in a}
    for c in groups:
        p = c["p"]
        if c["state"] == "right" and c["near"] != "-" and c["mode"] == "sampled" and p["temperature"] <= 1 and c["value"] in ("temperature", "top_p", "top_k", "min_p") and all(p[n] == API[n] for n in PENALTIES): C.setdefault((c["endpoint"], c["who"], c["value"]), []).extend((a["steps"], {n: p[n] for n in OFF}) for a in c["answers"] if a.get("round", 1) == 1)
    sure = lambda e: n_of.get(e, 20) - (e != "completions"); jobs = [(s, p, sure(k[0])) for k, X in C.items() for s, p in X]; parts = iter(list(run(reading, *zip(*jobs)))) if jobs else iter(())
    for k, X in C.items():
        SHOWN = sure(k[0]); m = measure(None, X[0][1], "vllm", None, [next(parts) for _ in X]); SHOWN = 20; v = m["values"].get(k[2])
        if k[2] == "temperature": out[k] = heat([c for c in groups if (c["endpoint"], c["who"], c["value"]) == k and c["state"] == "right" and c["near"] != "-"]) or "fits"; continue
        out[k] = "fits" if not v or unmeasured(m) or m["open"] > m["tokens"] / 2 else "not clear" if not v["allowed"] or not v["allowed"][0] <= v["sent"] <= v["allowed"][1] else span(v, k[2])
    return out


def cell(groups, n, seen):
    """One place of the table: what was applied to the groups of one endpoint that ask for the same value."""
    bad = [c for c in groups if c["state"] == "wrong"]
    if bad:
        x = next(filter(None, (re.match(re.escape(n) + r" ([\d.e+-]+) \(", c["what"]) for c in bad)), None); return f"WRONG: {x[1]}" if x else "WRONG"
    ok = [c for c in groups if c["state"] == "right"]; less = untold(ok)
    return "-" if not ok else "not told apart from " + " or ".join(less) if less else seen.get((groups[0]["endpoint"], groups[0]["who"], n), "right")


def power(x): return f"10^{round(x, 1) + 0.0:.1f}"


def matrix(groups, D, when, seen):
    """[(what, asked, [one cell for each endpoint])]"""
    E = [e for e in ENDPOINTS if any(c["endpoint"] == e and c["state"] != "not tested" for c in groups)]; L = []; plan = [c for c in groups if c["near"] != "-"]
    for n in (*API, *LISTS, "use_beam_search", "the shares of the tokens"):
        main = any(c["value"] == n and c["who"] == "request" and c["state"] == "wrong" for c in plan)
        for title, who in ((n, "request"), (n + ", another value", "differs"), (n + ", switched off", "off"), (n + ", left out", "default")):
            G = [c for c in plan if c["value"] == n and c["who"] == who and c["state"] != "not tested"]; wrong = any(c["state"] == "wrong" for c in G)
            if not G or who in ("off", "differs") and (main or not wrong) or who == "default" and D[n] == API[n] and not wrong: continue      # they are judged too; a line for each would not fit on the page
            v = G[0]["sent"].get(n, D and D.get(n)); L.append((title, number(v) if n in API else f"{len(v)} entries" if isinstance(v, (list, dict)) else "" if v is True else str(v), [cell([c for c in G if c["endpoint"] == e], n, seen) for e in E]))
    each = lambda f: [f([c for c in groups if c["endpoint"] == e]) for e in E]; most = lambda C: max((c["evidence"] for c in C if "evidence" in c), default=None)
    G = [c for c in plan if c["value"] == "n" and c["state"] != "not tested"]
    if G: L.append(("n, the later answers", str(ANSWERS), [cell([c for c in G if c["endpoint"] == e], "n", seen) for e in E]))
    L += [("groups wrong / judged", "", each(lambda C: f"{sum(c['state'] == 'wrong' for c in C)} / {sum(c['state'] != 'not tested' for c in C)}")), ("tokens that cannot come", "", each(lambda C: f"{sum(len(c['R']['bad']) for c in C if 'R' in c and c['state'] == 'wrong'):,}")),
          ("highest evidence against", f"bar 10^{bar(len(groups)):.1f}", each(lambda C: "-" if most(C) is None else power(most(C)))), ("tokens", "", each(lambda C: f"{sum(len(a['steps']) for c in C for a in c.get('answers', [])):,}")),
          ("seconds with requests", "", [f"{busy(when[ENDPOINTS[e]]):.0f}" if ENDPOINTS[e] in when else "-" for e in E])]
    return E, L


def sentence(groups):
    """What is wrong, in one sentence, and then one line for each explanation."""
    bad = [c for c in groups if c["state"] == "wrong"]; tested = [c for c in groups if c["state"] != "not tested"]
    if not bad: return "Nothing wrong: the tokens fit the values that every judged request should get.", []
    own = [c for c in bad if c["near"] != "-"] or bad; plan = [c for c in tested if c["near"] != "-"]; has = lambda k, C: list(dict.fromkeys(c[k] for c in C)); part = lambda k: set(has(k, own)) < set(has(k, plan)); who = set(has("who", own)); kinds = {}; [kinds.setdefault(c["what"], []).append(c) for c in own]; kinds = sorted(kinds.items(), key=lambda x: -len(x[1]))
    where = [f"at {some(has('endpoint', own))}"] * part("endpoint") + [f"with {some(has('value', own))}"] * (part("value") and len(has("value", own)) < 4) + ["when the request leaves out " + ("the value" if who == {"default"} else "some values")] * (part("who") and who <= {"default", "differs"}) + ["when the request sets it"] * (part("who") and who <= {"request", "off"}) + ["only beside requests with other values"] * (part("near") and "alone" not in has("near", own))
    what, C = kinds[0]; again = sum(c["rounds"][0][0] == c["rounds"][1][0] == "wrong" for c in bad if c["rounds"][1:]); far = lambda c: (len(c["R"]["bad"]) if "R" in c else 0, c.get("evidence", 0))
    return f"WRONG: {len(bad)} of {len(tested)} groups of requests did not get the values they should" + (", " + ", ".join(where) if where else "") + ("; " + ("no value that was tried explains their tokens" if what.startswith(("no value", "nothing that")) else f"the server seems to have applied: {what}" if what else "what was applied instead is not clear") if 2 * len(C) >= len(own) else "; there is more than one explanation") + (f". {again} of {tried} were wrong again when repeated." if (tried := sum(len(c["rounds"]) > 1 and c["rounds"][1][0] != "" for c in bad)) else "."), \
        [cut(f"{x or 'not clear what was applied'}: {count(len(C), 'group')}, at {some(has('endpoint', C))}, with {some(has('value', C))}; the clearest: {c['value']}, {c['seen']}", 250) for x, C in kinds for c in [max(C, key=far)]]


def subjects(z):
    """What a test of the text is about: the values in its name, or what its family looks at."""
    return [n for n in (*API, *LISTS, *FORMS) if re.search(rf"\b{n}\b", z["test"].replace("bad words", "bad_words"))] or ["the random draws" if z["family"] == "draws" else "the values together"]


def findings(groups, draws, T):
    """[dict(value, by, groups, tests, line)]: what is wrong, by value, and which evidence shows it: text, rows (or draws, their third reading), or both."""
    X = {}; put = lambda k: X.setdefault(k, dict(groups=[], tests=[], draws=False)); bad = [c for c in groups if c["state"] == "wrong"]; T = T or {}
    for c in [c for c in bad if c["near"] != "-"] or bad: [put(n)["groups"].append(c) for n in c["value"].split(" and ")]
    for z in T.get("bad", []): [put(n)["tests"].append(z) for n in subjects(z)]
    for e, w, n, k in T.get("lists", []):
        if k: put("allowed_token_ids")["tests"].append(dict(test=f"{e}, {w}", family="version 1", p=0.0, note=f"{k} of {n} tokens are not in allowed_token_ids"))
    if draws["state"] == "wrong": put("the random draws")["draws"] = True
    out = []; far = lambda c: (len(c["R"]["bad"]) if "R" in c else 0, c.get("evidence", 0))
    for value, x in X.items():
        G, Z = x["groups"], x["tests"]; by = "both" if Z and (G or x["draws"]) else "text" if Z else "rows" if G else "draws"; say = []
        if G: c = max(G, key=far); say.append(f"{count(len(G), 'group')} at {some(c['endpoint'] for c in G)}: {c['what'] or 'not clear what was applied'} ({c['seen']})")
        if x["draws"]: say.append(f"{draws['what']} (10^{draws['evidence']:.1f} to 1)")
        if Z: z = min(Z, key=lambda z: z["p"]); say.append(f"{count(len(Z), 'comparison')} of the text, the clearest: {z['test']}: {z['note']}")
        out.append(dict(value=value, by=by, groups=[c["group"] for c in G], tests=[z["test"] for z in Z], line=f"{value} [{by}]: " + "; ".join(cut(y, 230 if len(say) == 1 else 130) for y in say)))
    return sorted(out, key=lambda x: (x["by"] != "both", -len(x["groups"]) - len(x["tests"])))


def cause(groups, T, draws, every=False):
    """One sentence: which values explain all of it, or that this is not known. Each wrong group has a set of explanations that its tokens do not tell apart (verdict()). Three rules keep names out that the evidence does not carry:
    - a value a little higher or lower is only a stand-in for any change of the chances; if nothing else explains a group, the group speaks for the value that it asks for, not for the stand-in;
    - a value is a cause if two groups or more speak for it, or all of them; one group alone is told apart, because the loss of one value often shows in a group that asks for another;
    - if the causes explain less than two thirds of the wrong groups, the cause is not known, and the page says so.
    The value that stands in most sets is taken, then the next one for the groups that are left.
    Groups of the neighbours in the same wave ("-") are left out at first, because one lost value may show in them as well; if the others alone give no cause, all wrong groups are read (every)."""
    wrong = [c for c in groups if c["state"] == "wrong"]; bad = [c for c in wrong if c["near"] != "-" and not every] or wrong; Z = (T or {}).get("bad", [])
    if not bad:      # the text only: a value is named only if every test that fails is about it, and the page says that this is all the text shows
        S = [set(subjects(z)) - {"the values together", "the random draws"} for z in Z]; same = sorted(set.intersection(*S)) if S and all(S) else []
        return "" if not Z else f"Cause: every failed test is about {' with '.join(same)}; the text alone does not show more." if same else "Cause: not known from the text alone; the values named below are those of the requests that show it."
    values = lambda w: {n for n in (*API, *LISTS) if re.search(rf"\b{n}\b", w)}
    def about(c):
        if c["value"] == "use_beam_search": return {c["value"]}
        clear = [w for w in c.get("may", []) if not w.endswith("(nearby)") and w != "almost greedy"]
        if c.get("may") and not clear: return values(c["value"])
        return {n for w in clear for n in values(w)} | {"all values together" for w in clear if "for all values" in w} | {"the values of another request" for w in clear if w == "all values of another request"}
    sets = [about(c) for c in bad]; left = [i for i, x in enumerate(sets) if x]; rate = len(bad); names = []; none = rate - len(left)
    while left:
        count_ = Counter(n for i in left for n in sorted(sets[i])); n = max(count_, key=lambda n: (count_[n], sum(n in values(bad[i]["value"]) for i in left))); mine = [i for i in left if n in sets[i]]; also = Counter(m for i in mine for m in sorted(sets[i]) if m != n and m in (*API, *LISTS)); near = [f"{m} would explain {k} of these too" for m, k in also.most_common(2) if k >= max(2, len(mine) - 1)]; names.append((n + (f" ({'; '.join(near)})" if near else ""), len(mine), sorted({bad[i]["endpoint"] for i in mine}))); left = [i for i in left if i not in mine]
    main = [x for x in names if x[1] > 1 or rate < 3]; alone = [x for x in names if x not in main]; hit = sum(k for _, k, _ in main); say = lambda L: "; ".join(f"{n} at {', '.join(e)} ({k} of {rate} groups)" for n, k, e in L); at = sorted({c["endpoint"] for c in bad}); only = f" All wrong groups are at {at[0]}." if len(at) == 1 and rate > 1 else ""
    rest = f" {len(wrong) - rate} wrong {'group' if len(wrong) - rate == 1 else 'groups'} of neighbours not used here." if len(wrong) > rate else ""
    if 3 * hit < 2 * rate:
        more_ = cause(groups, T, draws, True) if len(wrong) > rate else ""
        if more_ and not more_.startswith("Cause: not known"): return more_
        where = f"Look at what the server makes of a request at {at[0]}, before the sampler" if len(at) == 1 and rate > 2 else "Look at the sampler or the drafts rather than at a lost value"
        best = f" The best single explanation is {say(main[:1])}." if main else ""
        return f"Cause: not known. No value that was tried explains {f'more than {hit} of ' if hit else ''}the {rate} wrong groups; the values named below only show where it is seen. {where}.{best}{only}{rest}"
    return "Cause: " + ("one lost or wrong value explains it: " if len(main) == 1 else f"{len(main)} values together explain it: ") + say(main) + (f". One group alone points to: {', '.join(n for n, _, _ in alone)}" if alone else "") + (f". {none} of {rate} groups {'has' if none == 1 else 'have'} no explanation" if none else "") + "." + only + rest


def unjudged(lost):
    """The list of what was not judged, short: the same reason in one line."""
    rest = []; quiet = {}
    for x in dict.fromkeys(lost):
        m = re.match(r"(\w+), (\w+) .*: no row where the value matters$", x)
        if m: quiet.setdefault(m[2], []).append(m[1])
        else: rest.append(x)
    return rest + ["no row where the value matters: " + "; ".join(f"{n} at {some(e)}" for n, e in quiet.items())] * bool(quiet)


def table(head, lines): wide = [max(len(str(x)) for x in col) for col in zip(head, *lines)]; return ["```"] + ["  ".join(str(v).ljust(w) for v, w in zip(x, wide)).rstrip() for x in (head, *lines)] + ["```"]


def page(title, says, details, tables, notes, sure, most=4):
    """The whole report as text, at most one screen."""
    show = lambda L, n: [f"- {cut(x, 250)}" for x in L[:n]] + [f"- {len(L) - n} more in check.json"] * (len(L) > n)
    return "\n".join([title, "", says, *show(details, most), "", *(x for t in tables if t[1] for x in [*table(*t), ""]), "This run could not judge:", *show(notes, 6), "", sure])


def save(out, report, result, answers):
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(report + "\n"); open(os.path.join(out, "check.json"), "w", encoding="utf-8").write(json.dumps(result))
    if answers is not None:
        with gzip.open(os.path.join(out, "answers.json.gz"), "wt", encoding="utf-8", compresslevel=1) as f: f.write(json.dumps(answers))


def write(server, groups, lost, size, ask, picks, D, out, asked, seconds, say, T=None, why=""):
    """The verdict and the page. T: (report, answers) of the part without log-probabilities, or None if it was not asked for; why: the reason if there are no rows."""
    T, kept_ = T or (None, None); settle(groups, T); bad = [c for c in groups if c["state"] == "wrong"]; tested = [c for c in groups if c["state"] != "not tested"]; dead = [c for c in groups if "refused" in c and not c["refused"].startswith("refused")]; draws = judge_draws(groups)
    state = dict(text=T["state"] if T else "not judged", rows="wrong" if bad else "right" if tested and 2 * len(dead) <= len(groups) else "not judged", draws=draws["state"]); why = why or (dead[0]["refused"][:200] if dead and state["rows"] == "not judged" else ""); wrong = "wrong" in state.values(); none = set(state.values()) == {"not judged"}
    tokens = sum(len(a["steps"]) for c in groups for a in c.get("answers", [])); found = findings(groups, draws, T); word = {"wrong": "WRONG", "right": "nothing wrong", "not judged": "not judged"}
    blind = [e for e in (T or {}).get("empty", []) if not any(c["endpoint"] == e for c in tested)]; but = f" (not judged: {some(blind)})" if blind and not wrong and not none else ""      # empty answers in the text, and no rows either: the verdict does not cover this endpoint
    first = f"{'WRONG' if wrong else 'NOT CHECKED' if none else 'NOTHING WRONG'}{but}: {server.engine} {server.version}, model {server.model}; {tokens + (T or {}).get('tokens', 0):,} tokens, {seconds:.0f} s"
    if bad: says = sentence(groups)[0]
    elif wrong: says = "WRONG: " + " and ".join(f"the {n}" for n, x in state.items() if x == "wrong") + f" {'show' if [*state.values()].count('wrong') > 1 or state['draws'] == 'wrong' else 'shows'} it; the rows fit the values that every judged request should get." * bool(tested) + ("" if tested else " shows it; there are no rows.")
    else: says = "Nothing could be judged." if none else "Nothing wrong: the answers fit the values that every judged request should get." + f" Nothing is known about {some(blind)}: the answers there were empty." * bool(blind)
    why_ = cause(groups, T, draws) if wrong else ""; details = [why_] * bool(why_) + [x["line"] for x in found] + (T or {}).get("told", []) + [f"{len(dead)} groups got no answer: {c['refused'][:150]}" for c in dead[:1]] + [f"{count(n, 'group')} suspicious at first, but not shown again by other requests: not counted, see check.json" for n in [sum(c["state"] == "right" and c["seen"].startswith("suspicious") for c in groups)] if n]
    quiet, longest = silent(getattr(server, "all", [])); details += [f"For {quiet:.0f} of the {seconds:.0f} s the server answered no request at all although some were waiting (longest: {longest:.0f} s). That time is the server's, not the check's."] * (quiet > 0)
    front = getattr(server, "front", None); details += [front.said()] if front and front.said() else []
    run = getattr(server, "run", None); read = applied(groups, run) if run and groups else {}; E, L = matrix(groups, D, getattr(server, "when", {}), read) if tested else ([], [])
    top = [("text", word[state["text"]], f"{len(T['tests'])} comparisons, {len(T['bad']) + sum(bool(k) for *_, k in T['lists'])} wrong" if T and "tests" in T else "", f"{T['tokens']:,}" if T and "tokens" in T else "-", f"{T['seconds']:.0f}" if T and "seconds" in T else "-"),
           ("rows", word[state["rows"]], f"{len(tested)} groups of requests, {len(bad)} wrong" if tested else "", f"{tokens:,}" if tokens else "-", f"{asked:.0f}" if asked else "-"), ("draws", word[state["draws"]], f"evidence {power(draws['evidence'])}, bar {power(draws['bar'])}" if draws["tokens"] else "", f"{draws['tokens']:,} of the rows" if draws["tokens"] else "-", "-")]
    urgent = [x for x in (T or {}).get("not_asked", []) if x.startswith(("boards (tokens with", "responses against chat: not compared")) or ": not judged at this endpoint: " in x]; notes = [f"text: {x}" for x in [(T or {}).get("why"), *urgent] if x] + [f"rows and draws: {why}"] * bool(why and not tested) + unjudged(lost) + [f"text: {x}" for x in (T or {}).get("not_asked", []) if "its default is neutral" not in x and x not in urgent]
    if len(notes) > 5: notes = notes[:4] + ["never tested here: " + NEVER_TESTED] + notes[4:]             # what is never tested stays on the page
    else: notes.append("never tested here: " + NEVER_TESTED)
    sure = ("Asked: what was sent, or the server's default when the value was left out. Applied: the values that the tokens still allow, among those tried; \"right\" or \"fits\": judged, without a range. \"Not told apart from X\": the tokens fit, but too few of them speak against X, which would apply if the value were lost. " if tested else "") + f"A right server gets WRONG at most about once in {SURE:,} runs." \
        + (f" Defaults of the server taken as {json.dumps({n: v for n, v in D.items() if v != API.get(n)})}; if it was started with others, give them with --defaults." if D else " Values left out were not judged: the server's defaults are not known (give --defaults)." if D is None else "") + ("" if size[3] or not tested else " The repetition penalty is judged weakly: this server showed no point to measure its scores.")
    for c in groups:
        if c["state"] == "right": c["untold"] = untold([c])                     # the words only; check.json has them for each group
    report = page(first, says, details, [(["evidence", "verdict", "", "tokens", "seconds asked"], top), (["value", "asked", *("applied, " + e for e in E)], [(a, b, *c) for a, b, c in L])], notes, sure, 6); keys = ("group", "endpoint", "who", "value", "near", "mode", "sent", "state", "seen", "what", "example", "evidence", "parts", "untold", "n", "rounds", "may", "portions")
    save(out, report, dict(first=first, says=says, wrong=wrong, judged=not none, evidence=state, findings=found, cause=why_, text=T, draws=draws, engine=server.engine, version=server.version, model=server.model, defaults=D, scale=size, seed=getattr(ask, "seed", 1), asked=asked, seconds=seconds, silent=quiet, not_judged=list(dict.fromkeys(notes)), shared=common(groups), explanations=sentence(groups)[1], endpoints=E, table=L,
        groups=[{k: c[k] for k in keys if k in c} | dict(text=text(c), **{k: c.get("R", {}).get(k) for k in ("rows", "used", "tells")}) for c in groups], picks=picks, requests=ask.log if ask else []),
        [dict(group=c["group"], text=text(c), mode=c["mode"], **{k: a[k] for k in ("id", "finish", "steps")}, round=a.get("round", 1)) for c in groups for a in c.get("answers", [])] if groups else None)
    if kept_:
        with gzip.open(os.path.join(out, "text.json.gz"), "wt", encoding="utf-8", compresslevel=1) as f: f.write(json.dumps(kept_))
    say("\n" + report); return dict(first=first, wrong=wrong, none=none, evidence=state, groups=groups, lost=lost, seconds=seconds, plan=sum(c["near"] != "-" and c["value"] != "use_beam_search" for c in groups), draws=draws, text=T)


# ---------------------------------------------------------------- saved answers of real traffic

HARMLESS = set("model messages prompt input text input_ids max_tokens max_completion_tokens max_output_tokens max_new_tokens stream stream_options seed sampling_seed user n stop stop_token_ids logprobs top_logprobs return_logprob top_logprobs_num logprob_start_len return_text_in_logprobs "
               "return_tokens_as_token_ids return_token_ids ignore_eos request_id rid chat_template_kwargs skip_special_tokens spaces_between_special_tokens include_stop_str_in_output priority metadata store include add_special_tokens add_generation_prompt cache_salt service_tier sampling_params instructions".split())
NEUTRAL = dict(best_of=1, repetition_penalty=1, tool_choice="none", response_format=dict(type="text"), text=dict(format=dict(type="text")), length_penalty=1, truncate_prompt_tokens=None)


def declared(b, endpoint, D):
    """The seven values of a request; raises Refused with the reason why its answer cannot be judged."""
    b = {**b, **(b.get("sampling_params") or {})}; p = {}
    for n in OFF:
        v = b.get(n)
        if v is None and D is None: raise Refused("values left out, and the server's defaults are not known (give --defaults)")
        p[n] = D[n] if v is None else v
    if (b.get("repetition_penalty") or (D or API)["repetition_penalty"]) != 1: raise Refused("a repetition penalty")
    odd = [k for k, v in b.items() if k not in HARMLESS and k not in OFF and v not in (None, False, 0, "", [], {}) and NEUTRAL.get(k) != v and not (k == "tools" and b.get("tool_choice") == "none")]
    if odd: raise Refused(f"the field {odd[0]}")
    p["top_k"] = max(p["top_k"], 0); punished = p["presence_penalty"] or p["frequency_penalty"]
    if p["temperature"] == 0: return dict(p, top_p=1.0, top_k=0, min_p=0.0)
    if punished and (endpoint == "generate" or min(p["presence_penalty"], p["frequency_penalty"]) < 0): raise Refused("sampled answers with a presence or frequency penalty")
    if not 0.01 <= p["temperature"] <= 1: raise Refused("a temperature above 1, or between 0 and 0.01")
    return p


def length(b, endpoint):
    """How many log-probabilities a request asked for; at most 20 are used. A request that does not say it is taken as 20."""
    n = b.get({"completions": "logprobs", "generate": "top_logprobs_num"}.get(endpoint, "top_logprobs")); return min(n, 20) if isinstance(n, int) and not isinstance(n, bool) else 20


def returned(r, endpoint, p, n):
    """The answers of one response, with n log-probabilities for each token: [[(token, {token: log-probability})]]; raises Refused if rows are missing."""
    if endpoint == "generate":
        A = [[(own[1], {**(row := {x[1]: x[0] for x in top}), own[1]: exact(own[1], own[0], row)}) for own, top in zip(c["meta_info"]["output_token_logprobs"], c["meta_info"]["output_top_logprobs"])] for c in (r if isinstance(r, list) else [r])]; used = sum(c["meta_info"].get("completion_tokens", len(x)) for c, x in zip(r if isinstance(r, list) else [r], A))
    else:
        try: rows = Asker.read(None, endpoint, r, [{}] * 10 ** 4)
        except (KeyError, TypeError): raise Refused("no log-probabilities")
        if any(not x["whole"] for x in rows): raise Refused("the response does not show every token; all answers of these kinds are left out", True)
        texts = any(isinstance(s[0], str) for x in rows for s in x["steps"]); used = None
        if texts and endpoint == "completions": raise Refused("tokens named by their text (/v1/completions needs return_tokens_as_token_ids)")
        if texts and (p["presence_penalty"] or p["frequency_penalty"]): raise Refused("penalties with tokens named by their text")
        for s in (s for x in rows for s in x["steps"] if texts):
            came = came_as(s); s[0] = came[0]
            if len(came) > 1: raise Refused("the response does not say which token came; all answers of these kinds are left out", True)
        A = [plain_rows(x["steps"]) for x in rows]
    if not any(A): raise Refused("no log-probabilities")
    if used is not None and used != sum(map(len, A)): raise Refused("the response does not show every token; all answers of these kinds are left out", True)
    if n < LEAST: raise Refused(f"fewer than {LEAST} log-probabilities")
    if any(len(lp) < n for x in A for _, lp in x): raise Refused("rows with fewer log-probabilities than the request asked for")
    return A


def not_the_best(answer, p, engine):
    """Every step whose greedy token is not the best one after the penalties. SGLang: the row already contains them."""
    seen = {}; wrong = []
    for step, (token, lp) in enumerate(answer):
        after = {t: x - (penalty(p, seen.get(t, 0)) if engine == "vllm" else 0) for t, x in lp.items()}
        if after[token] < max(after.values()) - 1e-3: wrong.append(step)
        seen[token] = seen.get(token, 0) + 1
    return wrong


def door(b): return "generate" if "sampling_params" in b else "responses" if "input" in b else "completions" if "prompt" in b else "batch" if isinstance((b.get("messages") or [0])[0], list) else "chat"


def opened(x, engine, D):
    """One line of a log: (kind of request, start, end, seed or None, response, answers); raises Refused, with the endpoint and the values if all answers of this kind have to be left out."""
    x = json.loads(x) if isinstance(x, str) else x; n = 20
    if isinstance(x, list):                                                     # [client, prompt, values, start, end, answer as (token, row)]: raw traffic as our own runs save it
        e = "completions" if engine == "vllm" else "generate"; b = x[2]; t, end, r = x[3:6]
        if isinstance(r, str): raise Refused("the server gave an error")
        p = declared(b, e, D); A = [[(t_, {k: v for k, v in top}) for t_, top in r]]
    else:
        b, r = x["request"], x["response"]; e = str(x.get("endpoint") or door(b)); e = next((k for k, v in ENDPOINTS.items() if e.endswith(v)), e.strip("/")); t = x.get("start"); end = x.get("end")
        if e not in (*ENDPOINTS, "generate"): raise Refused(f"the endpoint {cut(e, 40)}")
        if (e == "generate") != (engine == "sglang"): raise Refused("OpenAI endpoints of SGLang" if engine == "sglang" else "/generate of SGLang (give --engine sglang)")
        if not isinstance(r, (dict, list)) or isinstance(r, dict) and r.get("error"): raise Refused("the server gave an error")
        p = declared(b, e, D); t = t if t is not None else r.get("created", r.get("created_at")) if isinstance(r, dict) else None; n = length(b, e)
        try: A = returned(r, e, p, n)
        except Refused as w:
            if w.args[0].startswith("penalties with"): raise Refused(("a penalty that the request sends" if any(b.get(k) for k in PENALTIES[:2]) else "a penalty in the server's defaults") + ", and tokens named by their text: they are judged only if the request asks for return_tokens_as_token_ids, or sends presence_penalty and frequency_penalty as 0")
            raise Refused(w.args[0], (e, tuple(p.items()))) if len(w.args) > 1 else w
    shown_ = n if e in ("completions", "generate") else n - 1                   # chat, batch chat and Responses give n places with the returned token among them, so there only the best n - 1 are sure
    b = {**b, **(b.get("sampling_params") or {})}; seed = b.get("seed", b.get("sampling_seed")); return (e, tuple(p.items()), shown_), t, end, seed, r, A


def lines_of(name, lines):
    if lines is not None: return lines
    with (gzip.open if name.endswith(".gz") else open)(name, "rt", encoding="utf-8") as f: return json.load(f)


def seeded(job):
    """The sampled requests with a seed in a part of a log: [(kind of request, seed, start, place)]."""
    at, name, lines, engine, D = job[:5]; out = []
    for i, x in enumerate(lines_of(name, lines)):
        if isinstance(x, str) and 'seed"' not in x: continue
        try: key, t, _, seed, _, _ = opened(x, engine, D)
        except (Refused, KeyError, TypeError, ValueError, AttributeError, IndexError): continue
        if seed is not None and dict(key[1])["temperature"]: out.append((key, str(seed), t, (at, i)))
    return out


def same_noise(found):
    """The places of the requests whose seed an earlier request of the same kind has used. An engine draws the same noise for the same seed, so such an answer is no new evidence, and a repeated request would count one answer many times.
    Which one stays is decided by the start and the seed, never by the tokens."""
    known = all(t is not None for _, _, t, _ in found); had = set(); out = set()
    for key, seed, t, at in sorted(found, key=lambda f: (f[2], f[3]) if known else f[3]):
        if (key, seed) in had: out.add(at)
        had.add((key, seed))
    return out


def read_log(job):
    """A part of a log: what is kept of each answer, the sums over values for each kind of request, and why requests were left out."""
    global SHOWN
    at, name, lines, engine, D, again = job; out = []; R = {}; left = Counter(); broken = Counter(); start = time.time()
    for i, x in enumerate(lines_of(name, lines)):
        try: key, t, end, seed, r, A = opened(x, engine, D)
        except Refused as w:
            left[w.args[0]] += 1
            if len(w.args) > 1: broken[w.args[1]] += 1
            continue
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as w: left[f"not readable ({type(w).__name__})"] += 1; continue
        e, p, SHOWN = key[0], dict(key[1]), key[2]; n = SHOWN + (e not in ("completions", "generate"))
        for j, a in enumerate(A):
            repeated = p["temperature"] > 0 and seed is not None and (j > 0 or (at, i) in again)      # the answers of one request may share its seed, too
            y = dict(key=key, start=t, end=end, at=(at, i), tokens=len(a), id=(r.get("id") if isinstance(r, dict) else None) or f"{os.path.basename(name)}:{i + 1}")
            if p["temperature"] and (p["presence_penalty"] or p["frequency_penalty"]):      # the penalties follow from the tokens before, so the judge of our own requests can do it
                q = {**NOTHING, **p, "repetition_penalty": 1.0}; y["exam"] = z = examine(dict(steps=[[t_, lp[t_], list(lp.items())] for t_, lp in a], prompt=(), cut=e not in ("completions", "generate"), shown=n, finish="length", id=y["id"]), q, rivals(q, {**API, **(D or {})}, [], n), WIDE, False); y["bad"] = [(f["step"], f["why"]) for f in z["bad"]]
                if repeated: del y["exam"]
            elif p["temperature"]:
                _, found, y["sums"], _ = examine_traffic(a, p, engine, tries(p, engine)); z = y["sums"].pop("ranges"); y["bad"] = [(f["step"], f["why"]) for f in found]
                if repeated: del y["sums"]
                else: R[key] = merge(R[key], z) if key in R else z
            else: y["bad"] = [(s, "not the best token") for s in not_the_best(a, p, engine)]
            if repeated: y["again"] = True
            if y["bad"]: s, why = y["bad"][0]; y["example"] = dict(id=y["id"], step=s, token=a[s][0], why=why, row=sorted(a[s][1].items(), key=lambda v: -v[1]))
            out.append(y)
    SHOWN = 20; return out, R, left, broken, time.time() - start


def punished(g, Y, p, n, D):
    """A kind of sampled requests with a presence or frequency penalty: the same evidence as for our own requests, once, at the end, with the bar 1,000. Which values were applied is not measured."""
    q = {**NOTHING, **p, "repetition_penalty": 1.0}; names = [w for w, _ in rivals(q, {**API, **(D or {})}, [], n)]; R = {}
    for y in Y:
        if "exam" in y: add(R, y["exam"])
    e = together(evidence(R)); bad = R["bad"]; i = max(range(len(names)), key=lambda i: R["logs"][i] + R["names"][i]); what = names[i] if (R["names"][i] > -6 * len(bad) if bad else R["logs"][i] > math.log(SURE)) else "no value that was tried explains it"
    g["evidence"] = round(e, 2) + 0.0; g["penalized"] = True; blind = not bad and e < math.log10(SURE) and 2 * R["used"] < R["rows"]; g["words"] = f"only {R['used']:,} of {R['rows']:,} tokens could be judged" if blind else f"the server seems to have applied: {what}" if bad or e >= math.log10(SURE) else "right"; g["short"] = "" if blind else "fits; no range"
    return e >= math.log10(SURE), blind


def kind(key, Y, R, engine, D=None):
    """One kind of request, answer after answer in the order of their start: accused at the first forbidden token, when other values explain the tokens 1,000 times better at any time, or by the goodness of fit at the end, if there are tokens enough for it (FLOOR)."""
    global SHOWN
    e, p, SHOWN = key[0], dict(key[1]), key[2]; own = ready = 0; sums = None; first = []; high = None; g = dict(endpoint=e, values=p, answers=len(Y), forbidden=sum(len(y["bad"]) for y in Y), wrong_answers=sum(bool(y["bad"]) for y in Y), evidence=None, example=next((y["example"] for y in Y if y["bad"]), None))
    for k, y in enumerate(Y):
        ready = max(ready, k if y["end"] is None else y["end"]); first += [((k if y["end"] is None else y["end"]), own + s + 1) for s, _ in y["bad"][:1]]; own += y["tokens"]
        if "sums" in y:
            sums = merge(sums, y["sums"]) if sums else y["sums"]; g["evidence"] = evidence_traffic(sums)
            if high is None and g["evidence"] >= 3: high = ready, own
    g["tokens"] = own; g["measured"] = None; at = first and [min(first)] or []; at += [high] if high else []
    if sums:
        g["measured"] = m = measure(None, p, engine, None, [dict(sums, ranges=R)]); words, lines = in_words_traffic(m, p, engine, g["forbidden"]); g["words"] = words.replace("**", ""); g["applied"] = lines
        if m["misfit"]: at.append((ready, own))
        blind = bool(unmeasured(m)); g["short"] = "" if blind else "fits; no range" if m["open"] > m["tokens"] / 2 else ", ".join(f"{n} {span(v, n)}" for n, v in m["values"].items() if v["allowed"])
    elif any("exam" in y for y in Y):
        over, blind = punished(g, Y, p, SHOWN + (e not in ("completions", "generate")), D); at += [(ready, own)] * over
    else: blind = False; g["words"] = "wrong tokens" if g["forbidden"] else "right"; g["short"] = "the best token, always"
    g["accused"] = min(at)[1] if at else None; g["state"] = "wrong" if at else "not measured" if blind else "right"; SHOWN = 20; return g


def said(g): p = g["values"]; return values(p) + "".join(f", {n} {number(p[n])}" for n in PENALTIES[:2] if p[n]) if "penalized" in g else "temperature 0" + "".join(f", {n} {number(p[n])}" for n in PENALTIES[:2] if p[n]) if not p["temperature"] else values(p)


def read_traffic(files, engine, D, out, processes, say=print):
    t0 = time.time(); jobs = []
    for f in files:
        with (gzip.open if f.endswith(".gz") else open)(f, "rt", encoding="utf-8") as x:
            if x.read(1) == "[": jobs.append((len(jobs), f, None, engine, D)); continue
            x.seek(0); part = []; n = 0
            for line in x:
                if line.strip(): part.append(line)
                if len(part) == 40: jobs.append((len(jobs), f, part, engine, D)); part = []
            if part: jobs.append((len(jobs), f, part, engine, D))
    answers = []; R = {}; left = Counter(); broken = Counter()
    with ProcessPoolExecutor(min(processes, max(len(jobs), 1)), mp_context=multiprocessing.get_context("spawn")) as pool:
        again = same_noise([f for x in pool.map(seeded, jobs) for f in x]); jobs = [(*j, {x for x in again if x[0] == j[0]}) for j in jobs]
        for i, (a, r, l, b, _) in enumerate(pool.map(read_log, jobs)):
            answers += a; left += l; broken += b; [R.update({k: merge(R[k], v) if k in R else v}) for k, v in r.items()]
            if i % 20 == 19: say(f"{i + 1} of {len(jobs)} parts read, {time.time() - t0:.0f} s")
    known = all(y["start"] is not None for y in answers); answers.sort(key=lambda y: (y["start"], y["at"]) if known else y["at"]); K = {}
    for y in answers: K.setdefault(y["key"], []).append(y)
    gone = {k: Y for k, Y in K.items() if k[:2] in broken}; G = [dict(kind(k, Y, R.get(k), engine, D), shown=k[2]) for k, Y in K.items() if k not in gone]; bad = [g for g in G if g["state"] == "wrong"]; judged = [g for g in G if g["state"] != "not measured"]; none = not judged
    for g in G:
        times = [(y["start"], y["end"]) for y in K[g["endpoint"], tuple(g["values"].items()), g["shown"]]]; g["seconds"] = busy(times) if all(None not in t for t in times) else None
    tokens = sum(g["tokens"] for g in judged); order = sorted(G, key=lambda g: (g["state"] != "wrong", g["endpoint"], -g["tokens"])); chance = min(1, (1 / SURE + FIT) * sum(g["measured"] is not None or "penalized" in g for g in judged))
    first = f"{'WRONG' if bad else 'NOT CHECKED' if none else 'NOTHING WRONG'}: saved answers of {engine}; {len(judged)} kinds of requests, {sum(g['answers'] for g in judged):,} answers, {tokens:,} tokens judged in {time.time() - t0:.0f} s; nothing was sent"
    says = "No answer in this log could be judged." if none else "Nothing wrong: the tokens fit the values that every judged request should get." if not bad else f"WRONG: {len(bad)} of {len(judged)} kinds of requests did not get the values they asked for: " + "; ".join(f"{g['endpoint']} with {said(g)}" for g in sorted(bad, key=lambda g: g["accused"])[:3]) + (f" and {len(bad) - 3} more" if len(bad) > 3 else "") + "."
    details = [f"{said(g)}: " + (f"{count(g['forbidden'], 'token')} in {count(g['wrong_answers'], 'answer')} cannot come with these values" if g["forbidden"] else "") + ("; " if g["forbidden"] and (g["measured"] or "penalized" in g) else "") + (g["words"] if g["measured"] or "penalized" in g else "") + f"; seen after {g['accused']:,} tokens" for g in order if g["state"] == "wrong"]
    lines = [(g["endpoint"], said(g) + ("" if g["shown"] >= 19 else f" ({g['shown']} shown)"), "WRONG" if g["state"] == "wrong" else g["short"] or "not measured", f"{g['forbidden']:,}", "-" if g["evidence"] is None else power(g['evidence']), f"{g['answers']:,}", f"{g['tokens']:,}", "-" if g["seconds"] is None else f"{g['seconds']:.0f}") for g in order[:ROWS]]
    lines = [[x.replace("temperature", "T") if isinstance(x, str) else x for x in l] for l in lines]
    notes = [f"{count(n, 'request')}: {w}" for w, n in left.most_common()] + [f"{count(sum(map(len, gone.values())), 'answer')} of the same kinds as responses that do not show every token"] * bool(gone) + [f"{count(n, 'answer')} to sampled requests with a seed that an earlier answer of the same kind had used: the same seed gives the same noise, so here only tokens that cannot come were looked for" for n in [sum("again" in y for y in answers)] if n] + [f"{g['endpoint']} with {said(g)}: {g['words']}" for g in G if g["state"] == "not measured"] + [f"{len(G) - ROWS} kinds of requests are judged but not shown above; see check.json"] * (len(G) > ROWS) \
        + [f"{count(n, 'kind')} of requests: too few tokens for the goodness of fit (total variance below {FLOOR}); judged by forbidden tokens and other values only" for n in [sum(bool(g["measured"] and g["measured"]["thin"]) for g in judged)] if n] + ["the penalties of SGLang: its rows come after them"] * any(g["values"][n] for g in G for n in PENALTIES[:2] if engine == "sglang") + ["whether the log-probabilities themselves are right"]
    sure = f"T: temperature. Applied: the values that the tokens still allow, among those tried. Forbidden: tokens that cannot come. Evidence against the values sent; accused from 10^3. A right server gets WRONG here with a chance of at most {chance:.2%}, 1.1 in 1,000 for each sampled kind." + ("" if known else " The log gives no start times: the lines are taken to be in the order in which the requests started.")
    report = page(first, says, details, [(["endpoint", "asked", "applied", "forbidden", "evidence", "answers", "tokens", "seconds"], lines)], notes, sure)
    save(out, report, dict(first=first, says=says, wrong=bool(bad), judged=not none, engine=engine, defaults=D, files=files, ordered_by_start=known, risk=chance, not_judged=notes, kinds=order, seconds=time.time() - t0), None); say("\n" + report); return dict(first=first, wrong=bool(bad), none=none, kinds=order)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("url", nargs="?", help="the server, such as http://127.0.0.1:8000"); a.add_argument("--log", nargs="+", metavar="FILE", help="read saved answers instead; nothing is sent"); a.add_argument("--defaults", help="the server's default sampling values, as JSON or a JSON file"); a.add_argument("--out", default="check_out"); a.add_argument("--text-only", action="store_true", help="for a server that returns no log-probabilities"); a.add_argument("--seed", type=int, default=1, help="another number: other prompts, another order, another plan")
    a.add_argument("--engine", choices=("vllm", "sglang"), default="vllm", help="with --log: who wrote the answers"); a.add_argument("--at-once", type=int, help="how many requests the server runs at a time (--max-num-seqs), if fewer than 100"); a.add_argument("--tokenizer", metavar="FOLDER", help="the model's tokenizer files, for a front end without /tokenize (needs the package transformers)"); a.add_argument("--chat-encoding", metavar="FILE", help="with --tokenizer, for a model without a chat template: the model's Python file with encode_messages; it is executed"); a.add_argument("--picks", help="check.json of an earlier run: the same tokens in the lists, so that two servers get the same plan")
    a.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.txt")); a.add_argument("--processes", type=int, default=min(16, os.cpu_count() or 1)); a = a.parse_args(); say = lambda x: print(x, flush=True, file=sys.stdout if x[0] == "\n" else sys.stderr)      # the page goes to the standard output, progress does not
    if bool(a.url) == bool(a.log): raise RuntimeError("give the address of a server, or --log with files")
    D = json.loads(a.defaults) if (a.defaults or "").lstrip().startswith("{") else json.load(open(a.defaults, encoding="utf-8")) if a.defaults else None
    backend = (D or {}).get("structured_outputs_backend"); D = None if D is not None and set(D) == {"structured_outputs_backend"} else D      # said by the operator, not a sampling value
    if D is not None: D = {k: v for k, v in D.items() if k in API and v is not None}
    if a.log: r = read_traffic(a.log, a.engine, None if D is None else {**API, **D}, a.out, a.processes, say); return 1 if r["wrong"] else 2 if r["none"] else 0
    if a.chat_encoding and not a.tokenizer: raise RuntimeError("--chat-encoding needs --tokenizer FOLDER")
    try: s = Timed(a.url, tokenizer=a.tokenizer, encoding=a.chat_encoding)
    except RuntimeError: s = Timed(a.url, engine="vllm", tokenizer=a.tokenizer, encoding=a.chat_encoding)                        # a front end without /version
    s.backend = backend; prompts = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip()]; k = (a.seed - 1) * 37 % len(prompts); prompts = prompts[k:] + prompts[:k]; picks = json.load(open(a.picks, encoding="utf-8")) if a.picks else None; picks = picks and picks.get("picks", picks); conf = s.model_files()

    def text_(D): x = ask_text(s, prompts, D, a.at_once or 100, a.seed); say(f"text: {x[0]['state']}, {x[0].get('seconds', 0):.0f} s"); return x
    if a.text_only or s.engine == "sglang":
        t = time.time(); D = {k: v for k, v in conf.items() if k in API and v is not None} if D is None and conf is not None else D
        T = asked_too(s, prompts, text_(D), None, [], a.seed); r = write(s, [], [], (0, 0, 0, 0), None, None, D, a.out, 0, time.time() - t, say, T, "not asked (--text-only)" if a.text_only else "SGLang returns its log-probabilities after the temperature and the penalties here; save answers of /generate and read them with --log --engine sglang")
    else:
        with Workers(a.processes) as pool: s.run = pool.map; r = check(s, prompts, D, conf, a.out, picks, pool.map, say, a.at_once, text_, a.seed)
    return 1 if r["wrong"] else 2 if r["none"] else 0


if __name__ == "__main__":
    try: sys.exit(main())
    except Exception as e: w = traceback.extract_tb(e.__traceback__)[-1]; print("The check did not run:", type(e).__name__, e, f"({os.path.basename(w.filename)}, line {w.lineno})", file=sys.stderr); sys.exit(2)
