#!/usr/bin/env python3
"""Requests that check.py 1.3.2 did not send. Used by check.py; needs only a function post(path, body) that returns the answer or raises an error.

ends()       stop tokens, stop strings and a JSON schema (alone, and with stop tokens), judged by reading the answer. Each is an assertion: a right server never breaks it.
             - a listed stop token stands only at the end of an answer;
             - a listed stop string is not in the text;
             - an answer that ended by itself obeys the schema, also with a stop token beside it. The stop token is one that this server used inside its own answers to the schema: vLLM promises to hold back the stop tokens of a request until
               the grammar is complete (compile_grammar() of its structured output), and to use other tokens until then. A server that ends there gives broken JSON. Other engines promise nothing of the kind: for them the stop tokens
               hold a character that no answer to the schema can hold, so they cannot come before its end.
             Accused: at least 2 answers break it, and at least 1 of the fresh ones when asked again. A server that refuses a field is "refused", never wrong.
apart()      for an endpoint without log-probabilities (Responses): is a value applied there as at chat? For each question one greedy answer and one with the value, side by side at each endpoint.
             Noted: how long do the two agree? top_k 1, min_p 0.999 and top_p 0.0001 leave one token, so the second is greedy too: if the value is lost, it leaves the first one sooner than at chat.
             A strong penalty makes it leave soon; if the penalty is lost, the two agree longer than at chat. Two plain greedy answers show the same for temperature 0.
             PROOF. If both endpoints apply the values to the same prompt, the two lengths of a question come from the same law, so among the questions with different lengths each endpoint has the longer one with chance 1/2 (sign test, exact).
             Rounding, equal scores and a server that does not repeat itself touch both endpoints alike, so nothing is assumed about them. The prompt tokens must be equal at both, or nothing is judged.
             Both must also show the same part of an answer: if one hides the thinking and the other does not, equal answers have texts of different length. Thinking marks are cut off, and if one endpoint still has the longer plain text
             in most questions (sign test, 1 in 100), and only one of the two counts more tokens than its texts have, nothing is judged. If both do, or neither does, both show the same part, and the lengths differ because a value is lost
             and the server's default takes its place.
             The number of tokens until a text comes is measured first (limit_of()): a model that thinks shows no text before that.
             logit_bias of 100 on one word: a text with other words cannot come. allowed_token_ids: the interface has no such field, so that it is ignored is only told, never a defect.
shares()     many tokens in one setting (temperature 1, top_k 5): does each place among the allowed tokens get its share? Finds a mean change of the chances of about 2% that goes the same way everywhere.
same_place() for changes that go another way in each place: a few prompts, each asked many times for a few tokens, so that the same places come again and again.
             PROOF. In each step the row gives the chances q of the allowed tokens. For a score x of the tokens that the row and the tokens before decide, and a number a, exp(a x(token)) / sum of q exp(a x) has the mean 1 on a
             right server, whatever came before. So has the product over all steps, and the mean of such products over the scores and numbers. In same_place() the factor is g(token) / q(token), where g is a guess that is fixed
             before the token is seen and whose chances add up to 1; its mean is the sum of g, so 1 too (the draws of different answers are independent, so it does not matter that they ran at the same time). Such a number exceeds 1 / r with a chance of at most r, at any number of tokens.
             THE REPEAT (portions() in check.py). Round 1 gives the evidence A. If A is below 10, the test ends: right. Otherwise the same is asked afresh, with other prompts, and gives B; if A B is still between 10 and the bar, or B alone is below 10
             while A B is above, a third and last round gives C. This rule is fixed, and it looks only at what came before. The server is accused only when the product of the rounds so far is at least 1 / r.
             On a right server the mean of B is at most 1 whatever A was, because its tokens are drawn afresh and the proof above holds for any past. So the mean of A B, given A, is at most A, and that of A B C, given A and B, at most A B: the
             products are a supermartingale that starts at 1. Stopping it by a rule that looks only at the past keeps the mean at or below 1, and the chance that it EVER reaches 1 / r is at most r (Ville). So the rounds share one part r of the
             risk, and it does not matter that a round is asked only when the one before looked bad. The further demand, that the last round alone says at least 10 to 1, can only take accusations away.
             ORDER OF A ROW. The scores of a token must not depend on the token that came. So the row's own numbers are used, never the second copy beside the answer, and scores closer than 1e-5 are equal and stand in the order of their numbers (level())."""
import json, math, random, re, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

CHAT, COMPLETIONS, RESPONSES = "/v1/chat/completions", "/v1/completions", "/v1/responses"
PLAIN = dict(temperature=0, top_p=1.0, top_k=-1, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
STORY = "Write a very strange short story around this, with unusual words: "
SCHEMA = dict(type="object", properties=dict(a=dict(type="integer", enum=[1, 2, 3]), b=dict(type="boolean"), c=dict(type="string", enum=["sad", "glad"])), required=["a", "b", "c"], additionalProperties=False)
LETTERS = set('{}[]":,.-+0123456789 \t\r\n' + "abc" + "true" + "false" + "sad" + "glad")      # every character that an answer to SCHEMA can hold (more than needed)
TOPICS = "a cat, the sea, an old train, rain, a red door, bread, the moon, a quiet street, a lost key, winter, a small bird, coffee, a tall tree, a broken clock, the desert, a green hat, music, a slow river, a bridge, snow, a garden, an empty room, fire, a kite, the night, a stone, a letter, a boat, honey, a market, thunder, a mirror, a library, dust, a mountain, a lamp, an island, a shadow, a horse, tea".split(", ")
LEAST = 2; LIMITS = 48, 256, 1024, 2048; TOKENS = 160_000


class Refusal(Exception):
    """The server answered with an error to a request that has this field."""


def many(post, jobs, room):
    """[(path, body)] -> [answer or exception], in order."""
    def one(j):
        try: return post(*j)
        except Exception as x: return x
    if not jobs: return []
    with ThreadPoolExecutor(max(1, min(room, len(jobs)))) as pool: return list(pool.map(one, jobs))


def part(r, path):
    """(text, token numbers or None, how it ended, tokens, hidden thinking?) of an answer."""
    u = r.get("usage") or {}
    if path == RESPONSES: return "".join(c.get("text") or "" for o in r.get("output") or [] if o.get("type", "message") == "message" for c in o.get("content") or []), None, "length" if r.get("status") == "incomplete" else "stop", u.get("output_tokens"), any(o.get("type") == "reasoning" for o in r.get("output") or [])
    c = r["choices"][0]; m = c.get("message") or {}; return (c.get("text") if path == COMPLETIONS else m.get("content")) or "", c.get("token_ids"), c.get("finish_reason"), u.get("completion_tokens"), bool(m.get("reasoning") or m.get("reasoning_content"))


# ---------------------------------------------------------------- stop tokens, stop strings, a JSON schema

def obeys(text):
    """Is this a whole answer to SCHEMA?"""
    try: x = json.loads(text)
    except ValueError: return False
    return isinstance(x, dict) and set(x) == {"a", "b", "c"} and type(x["a"]) is int and x["a"] in (1, 2, 3) and type(x["b"]) is bool and x["c"] in ("sad", "glad")


def breaks(kind, r, path, given):
    """What a right server never does, in words, or "". None: this answer says nothing."""
    text, ids, end, _, thinks = part(r, path)
    if kind == "stop_token_ids":
        if not ids: return None
        i = next((i for i, t in enumerate(ids[:-1]) if t in given), None); return "" if i is None else f"token {ids[i]} is a stop token, but {len(ids) - 1 - i} more tokens came after it"
    if kind == "stop": s = next((s for s in given if s in text), None); return "" if s is None else f"the text holds the stop string {s!r}"
    if thinks: return None                                                      # the grammar starts after the thinking, which this answer did not leave
    if end == "stop": return "" if obeys(text) else f"the answer ended by itself, but does not obey the schema: {text[:60]!r}"
    odd = sorted(set(text) - LETTERS); return f"the text holds {odd[0]!r}, which no answer to the schema can hold: {text[:60]!r}" if odd else ""


def ends(post, model, prompts, paths, room=64, seed=1, holds=True):
    """holds: does this engine promise to hold back stop tokens until the grammar is complete?   [(test, broken, judged, example)] and the lines "not judged". paths: the endpoints, chat first."""
    r = random.Random(seed); some = r.sample(prompts, min(10, len(prompts))); out = []; quiet = []; K = dict(enable_thinking=False)
    def body(path, i, **more):
        q = STORY + some[i % len(some)]; b = dict(model=model, **{**PLAIN, **more})
        b.update(dict(prompt=q, max_tokens=48) if path == COMPLETIONS else dict(messages=[dict(role="user", content=q)], max_completion_tokens=48, chat_template_kwargs=K)); return b
    plain = [part(x, p) for p in paths for x in many(post, [(p, body(p, i, return_token_ids=True)) for i in range(len(some))], room) if isinstance(x, dict)]
    if not plain:                                                               # a server without return_token_ids
        plain = [part(x, p) for p in paths for x in many(post, [(p, body(p, i)) for i in range(len(some))], room) if isinstance(x, dict)]
    if not plain: return [], ["stop tokens, stop strings, JSON schema: plain requests got no answer"], []
    came = Counter(t for _, ids, *_ in plain for t in set(ids or ())); first = Counter(ids[0] for _, ids, *_ in plain if ids); word = {}
    def text(t):
        if t not in word:
            try: word[t] = post("/detokenize", dict(model=model, tokens=[t]))["prompt"]
            except Exception: word[t] = ""
        return word[t]
    usual = [t for t, n in came.most_common(30) if n >= 2][:4] or [t for t, _ in came.most_common(4)]
    outside = [t for t in dict.fromkeys([t for t, _ in first.most_common(8)] + [t for t, _ in came.most_common(30)]) if set(text(t)) - LETTERS and "\ufffd" not in text(t) and "<" not in text(t)][:8]
    words = [w for w, _ in Counter(w for x, *_ in plain for w in set(re.findall(r"(?<= )[a-z]{2,} (?=[a-z])", x))).most_common(3)]; form = dict(type="json_schema", json_schema=dict(name="form", schema=SCHEMA, strict=True))
    kinds = [("stop_token_ids", p, dict(stop_token_ids=usual, return_token_ids=True), usual) for p in paths if usual] + [("stop", p, dict(stop=words), words) for p in paths if words]
    if CHAT in paths: kinds += [("response_format", CHAT, dict(response_format=form, return_token_ids=True), None)]
    if not usual: quiet.append("stop_token_ids: this server does not give the token numbers of its answers")
    ways = [dict(temperature=0)] * 4 + [dict(temperature=1.0)] * 4; name = {CHAT: "chat", COMPLETIONS: "completions"}; log = []
    def ask(which, at):
        J = [(k, (p, body(p, at + i, **more, **w))) for k in which for _, p, more, _ in [kinds[k]] for i, w in enumerate(ways)]; X = defaultdict(list)
        for (k, (p, b)), y in zip(J, many(post, [j for _, j in J], room)): X[k].append((b, y)); log.append((p, b, y if isinstance(y, dict) else str(y)[:200]))
        return X
    def read(k, X): kind, p, _, given = kinds[k]; return [(b, breaks(kind, y, p, given), y) for b, y in X if isinstance(y, dict)]
    A = ask(range(len(kinds)), 0); bad = {}
    if CHAT in paths:                                                           # the stop token beside the schema: known only now
        X = [part(y, CHAT) for _, y in A[len(kinds) - 1] if isinstance(y, dict)]; full = [x for x in X if x[1] and not x[4]]; inner = Counter()
        if holds and len(full) >= 6:
            try: same = [post("/detokenize", dict(model=model, tokens=x[1][:-1]))["prompt"].strip() for x in full]      # nothing hidden before the text, such as thinking, in which a stop token may well end the answer
            except Exception: same = []
            if len(same) == len(full) and all(y and x[0].strip().startswith(y[:40]) for x, y in zip(full, same)): inner = Counter(t for x in full for t in set(x[1][:12])) - Counter({t: 99 for x in full for t in x[1][-2:]})
        stop = [t for v in (("1", "2", "3"), ("true", "false")) for t in [t for t, _ in inner.most_common() if text(t).strip() in v][:len(v) - 1]] or outside      # values that the answers really have, and at least one other value of each field left free: a token that the JSON cannot do without (a name of a field) would leave a right server nothing to write, and vLLM 0.35.0 then answers 500
        if stop: kinds.append(("response_format with stop_token_ids", CHAT, dict(response_format=form, stop_token_ids=stop), None)); A |= ask([len(kinds) - 1], 0)
        elif X: quiet.append("chat, response_format with stop_token_ids: this server does not give the token numbers of its answers")
    for k, (kind, p, _, _) in enumerate(kinds):
        Y = read(k, A[k]); told = [y for y in Y if y[1] is not None]
        if not Y: quiet.append(f"{name[p]}, {kind}: refused: {next((str(y)[:120] for _, y in A[k]), '')}")
        elif not told: quiet.append(f"{name[p]}, {kind}: the answers do not show it")
        elif kind == "stop" and not any(w in x for x, *_ in plain for w in words): quiet.append(f"{name[p]}, stop: the plain answers do not hold the strings")
        else: bad[k] = [y for y in told if y[1]], len(told)
    again = [k for k, (B, _) in bad.items() if len(B) >= LEAST]; Z = ask(again, 5) if again else {}
    for k, (B, n) in bad.items():
        kind, p, _, _ = kinds[k]; more = [y for y in read(k, Z[k]) if y[1]] if k in again else []; wrong = bool(more) and len(B) >= LEAST
        out.append(dict(test=f"{name[p]}, {kind}", value=kind, broken=len(B), judged=n, again=len(more) if k in again else None, wrong=wrong, note=f"{len(B)} of {n} answers break it" + (f", {len(more)} of {len(ways)} when asked again; {B[0][1]}" if k in again else ""), sent=B[0][0] if B else None))
    return out, quiet, log


# ---------------------------------------------------------------- an endpoint without log-probabilities, against chat

ONE = dict(temperature=dict(temperature=0), top_k=dict(temperature=1.5, top_k=1), min_p=dict(temperature=1.5, min_p=0.999), top_p=dict(temperature=1.5, top_p=0.0001))                   # with these the third answer is greedy too
OTHERS = dict(presence_penalty=dict(presence_penalty=2.0), frequency_penalty=dict(frequency_penalty=2.0), repetition_penalty=dict(repetition_penalty=1.5))      # with these it is not


AGAIN = 0.02                                                                    # below this a comparison is asked a second time


def half(n, k): return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n      # P(at least k of n) at chance 1/2


def flips(D):
    """P(a sum at least that of D), if every difference may as well have had the other sign: exact, by counting. This is what holds for two endpoints that answer alike, whatever the size of the differences. A difference counts by its size in characters, at most 200: an answer that stays the same to its end says more than one that leaves the greedy path a word later."""
    D = [max(-200, min(200, d)) for d in D if d]; want = sum(D); P = {0: 1}
    for d in map(abs, D):
        Q = defaultdict(int)
        for x, c in P.items(): Q[x + d] += c; Q[x - d] += c
        P = Q
    return sum(c for x, c in P.items() if x >= want) / 2 ** len(D)


def agree(x, y): n = min(len(x), len(y)); return next((i for i in range(n) if x[i] != y[i]), n)


def question(i): return f"Write one short sentence about {TOPICS[i % len(TOPICS)]}."


def request(model, path, q, limit, kwargs, **values):
    b = dict(model=model, **{**PLAIN, **values}); K = {} if kwargs is None else dict(chat_template_kwargs=kwargs)
    return b | K | (dict(input=q, max_output_tokens=limit, store=False) if path == RESPONSES else dict(messages=[dict(role="user", content=q)], max_completion_tokens=limit))


def limit_of(post, model, room):
    """The smallest limit at which at least 3 of 4 answers of Responses hold a text: (limit or None, tokens of an answer, what was seen)."""
    for n in LIMITS:
        X = many(post, [(RESPONSES, request(model, RESPONSES, question(i), n, dict(enable_thinking=False))) for i in range(8)], room); Y = [part(x, RESPONSES) for x in X if isinstance(x, dict)]
        if len(Y) < 6: return None, 0, f"refused: {next((str(x)[:150] for x in X if not isinstance(x, dict)), '')}"
        if 4 * sum(bool(t.strip()) for t, *_ in Y) >= 3 * len(Y): return n, sum(y[3] or n for y in Y) / len(Y), ""
    return None, 0, f"most answers hold no text within {LIMITS[-1]:,} tokens"


def apart(post, model, room=64, seed=1, tokens=TOKENS, word=None, given=None):
    """(tests, lines "not judged", lines to tell, log). word: (token number, text) of one word that is one token. given: a limit already known."""
    quiet = []; tell = []; log = []; n, size, why = given or limit_of(post, model, room)
    if not n: return [], [f"responses, single values: {why}"], [], log
    n = LIMITS[min(LIMITS.index(n) + 1, len(LIMITS) - 1)] if n > LIMITS[0] else n; q = question(0); mine = dict(enable_thinking=False)      # one step more room: a few answers think longer
    try: want = post(RESPONSES, request(model, RESPONSES, q, 16, mine))["usage"]["input_tokens"]
    except Exception as x: return [], [f"responses, single values: the prompt tokens are not known ({str(x)[:100]})"], [], log
    theirs = None
    for k in (dict(enable_thinking=False), None, dict(enable_thinking=True)):
        try: ok = post(CHAT, request(model, CHAT, q, 16, k))["usage"]["prompt_tokens"] == want
        except Exception: ok = False
        if ok: theirs = [k]; break
    if not theirs: return [], ["responses, single values: not judged, the same words are another number of prompt tokens at chat"], [], log
    arms = {"a": {}, **ONE, **OTHERS}; count = max(0, min(len(TOPICS), int(tokens / (2 * len(arms) * max(size, 1)))))
    if count < 20: return [], [f"responses, single values: an answer takes {size:.0f} tokens, too many for the comparison with chat"], [], log
    def ask(J, look):                                                           # one question at a time, both endpoints side by side in random order
        r = random.Random(seed + 7919 * look); block = {i: r.random() for i in range(count)}; J.sort(key=lambda j: (block[j[0]], r.random())); H = {}; jobs = [(e, request(model, e, question(i), n, mine if e == RESPONSES else theirs[0], **arms[a])) for i, e, a in J]
        for j, (p, b), y in zip(J, jobs, many(post, jobs, room)):
            log.append((p, b, y if isinstance(y, dict) else str(y)[:200]))
            if isinstance(y, dict): t, _, _, k, _ = part(y, p); H[j] = t.split("</think>")[-1].strip(), k
            else: H[j] = str(y)
        return H
    H = ask([(i, e, a) for i in range(count) for e in (RESPONSES, CHAT) for a in arms], 0)
    say = lambda x: x[0] + "\0" + str(x[1])                                     # equal texts of different length in tokens differ at the end: the hidden thinking differs
    both = lambda H, a: [i for i in full if all(isinstance(H.get((i, e, a)), tuple) for e in (RESPONSES, CHAT))]
    def apartness(H, a, P):                                                     # for each question, how much longer the answer keeps to the plain one at the endpoint where it should not
        O = [[agree(say(H[i, e, "a"]), say(H[i, e, a])) for e in (RESPONSES, CHAT)] for i in P]; return [(y - x) if a in ONE else (x - y) for x, y in O]
    out = []; full = [i for i in range(count) if all(isinstance(H[i, e, a], tuple) for e in (RESPONSES, CHAT) for a in "a") and H[i, RESPONSES, "a"][0].strip()]
    long = [len(H[i, RESPONSES, "a"][0]) - len(H[i, CHAT, "a"][0]) for i in full]; k = sum(x > 0 for x in long), sum(x < 0 for x in long); other = sum(k) > 0 and 2 * half(sum(k), max(k)) < 0.01      # do the plain texts differ in length, always in the same direction?
    def hides(e):                                                               # does this endpoint count more tokens than its texts have? None: not known
        try: X = [(H[i, e, "a"][1], len(post("/tokenize", dict(model=model, prompt=H[i, e, "a"][0], add_special_tokens=False))["tokens"])) for i in full]; return 2 * sum(n - m > 3 + 0.05 * n for n, m in X) > len(X)
        except Exception: return None
    if other and ((a := hides(RESPONSES)) is None or a != hides(CHAT)): return [], ["responses, single values: not judged, chat shows another part of the answer (one of them hides the thinking)"], [], log
    for a in (*ONE, *OTHERS):
        P = both(H, a)
        if len(P) < 0.7 * max(len(full), 1) or not P: quiet.append(f"responses against chat, {a}: refused: {next((H[i, e, a] for i in range(count) for e in (RESPONSES, CHAT) if isinstance(H[i, e, a], str)), 'too few answers')[:120]}"); continue
        D = apartness(H, a, P); p = min(1.0, 2 * flips(D)); same = [sum(H[i, e, "a"] == H[i, e, a] for i in P) for e in (RESPONSES, CHAT)]; n_ = len(P)
        if 1e-9 < p <= AGAIN:                                                   # hardly an accident, but too few questions differ to say so: the same questions once more, everything new. Two looks, each at half the risk
            G = ask([(i, e, x) for i in P for e in (RESPONSES, CHAT) for x in ("a", a)], 1); P2 = [i for i in both(G, a) if all(isinstance(G[i, e, "a"], tuple) for e in (RESPONSES, CHAT))]
            D += apartness(G, a, P2); p = min(p, 2 * flips(D)); same = [x + sum(G[i, e, "a"] == G[i, e, a] for i in P2) for x, e in zip(same, (RESPONSES, CHAT))]; n_ += len(P2)
        k = sum(d > 0 for d in D); differ = sum(d != 0 for d in D)
        out.append(dict(test=f"responses against chat, {a}", value=a, p=p, judged=n_, discordant=differ, note=f"the answer with {a} {'leaves' if a in ONE else 'keeps to'} the plain greedy one {'sooner' if a in ONE else 'longer'} than at chat in {k} of {differ} questions that differ; it is the same answer in {same[0]} of {n_} at responses and {same[1]} at chat"))
        if 2 * same[1] > n_ and a in OTHERS: quiet.append(f"responses against chat, {a}: at chat it rarely changes the answer, so this cannot show a loss")
    if other and any(z["p"] <= 1e-4 for z in out if z["value"] in OTHERS): out = [z for z in out if z["value"] in OTHERS]      # a penalty is lost: the plain answers of the two endpoints are other texts, and with other margins they are not equally steady
    if any(z["value"] == "temperature" and z["p"] <= 1e-4 for z in out): out = [z for z in out if z["value"] not in ONE or z["value"] == "temperature"]      # without temperature 0 the plain answers are not greedy, and the filters cannot be judged against them
    if word:
        t, w = word; alone = lambda x: not x.replace(w.strip(), "").strip()
        for a, more in (("logit_bias", dict(logit_bias={str(t): 100})), ("allowed_token_ids", dict(allowed_token_ids=[t]))):
            jobs = [(RESPONSES, request(model, RESPONSES, question(i), n, mine, **more)) for i in range(8)]; Y = many(post, jobs, room); log += [(*j, y if isinstance(y, dict) else str(y)[:200]) for j, y in zip(jobs, Y)]; X = [part(y, RESPONSES)[0] for y in Y if isinstance(y, dict)]
            if not X: quiet.append(f"responses, {a}: refused: {str(Y[0])[:120]}"); continue
            k = sum(not alone(x) for x in X); note = f"{k} of {len(X)} answers hold other words than the one that it leaves"
            if a == "logit_bias": out.append(dict(test="responses, logit_bias of 100 on one word", value=a, p=0.0 if k >= 3 else 1.0, judged=len(X), note=note))
            elif k >= 3: tell.append(f"responses takes allowed_token_ids without an error and ignores it ({note}). The interface has no such field, so this is not counted as wrong")
    return out, quiet, tell, log


# ---------------------------------------------------------------- many tokens in one setting

STEPS = [s * x for x in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32) for s in (-1, 1)]
SCORES = ["the rank among the allowed tokens", "the log of the chance", "the best token", "the second-best token", "the third-best token", "the fourth-best token", "the fifth-best token", "a token that is already in the answer", "a token with an odd number"]


def scores(ids, q, old):
    """For each score a value from 0 to 1 of each allowed token, best first. Only the row and the tokens before decide them."""
    n = len(q); R = range(n); return [[i / max(n - 1, 1) for i in R], [max(1 + math.log(max(x, 1e-9)) / 7, 0.0) for x in q], *([float(i == j) for i in R] for j in range(5)), [float(t in old) for t in ids], [float(isinstance(t, int) and t % 2) for t in ids]]


def level(row):
    """The row with scores closer than 1e-5 taken as equal, and equal ones by number, so that a rounding error never decides which of two comes first."""
    out = []; at = 0
    for i in range(1, len(row) + 1):
        if i == len(row) or row[i - 1][1] - row[i][1] >= 1e-5: out += sorted(row[at:i], key=lambda x: str(x[0])) if i - at > 1 else row[at:i]; at = i
    return out


def shares(answers, k):
    """answers: [[(token, [(token, log-probability), ...]), ...]], each row best first (equal scores by number) with at least k + 1 tokens, asked at temperature 1 with top_k = k.
    One dict: tokens, evidence (log10), what, gain, never: tokens that top_k forbids. A row with equal scores at the cut is left out, whichever token came. token can be a tuple: the answer does not say which of these came (a front end that
    hides the names of special tokens). Each sum then takes the one that speaks most for the server; the true one is among them, so no sum is higher than with its name."""
    total = [[0.0] * len(STEPS) for _ in SCORES]; gain = [0.0] * len(SCORES); used = skipped = 0; never = []
    for a in answers:
        old = set()
        for token, row in a:
            if len(row) <= k or row[k - 1][1] - row[k][1] < 1e-4: skipped += 1; old.add(token); continue
            row = level(row); ids = [t for t, _ in row[:k]]; w = [math.exp(x - row[0][1]) for _, x in row[:k]]; Z = sum(w); q = [x / Z for x in w]
            J = [ids.index(t) for t in (token if isinstance(token, tuple) else (token,)) if t in ids]
            if not J: never.append((token, row)); old.add(token); continue
            used += 1
            for i, x in enumerate(scores(ids, q, old)):
                mean = sum(a * b for a, b in zip(q, x)); gain[i] += x[J[0]] - mean; T = total[i]
                if max(x) == min(x): continue
                for s, h in enumerate(STEPS): T[s] += min(h * x[j] for j in J) - math.log(sum(a * math.exp(h * b) for a, b in zip(q, x)))
            old.add(token)
    return dict(tokens=used, skipped=skipped, never=never, total=total, gain=gain)


PRIOR = 100, 400, 1600, 6400       # how much the declared chances weigh against the tokens that came before, in tokens


def same_place(answers, k):
    """The same prompt asked many times: answers as for shares(), all of one prompt. In each place (the prompt and the tokens before) the next token is guessed from the declared chances and from what came in this place in the answers before.
    Finds shifts that go another way in each place, which cancel in shares(). [log of the product of guess / chance] for each PRIOR."""
    total = [0.0] * len(PRIOR); seen = defaultdict(Counter); used = 0
    for a in answers:
        before = ()
        for token, row in a:
            can = [t for t, _ in row[:k] if t in (token if isinstance(token, tuple) else (token,))]
            if len(row) > k and row[k - 1][1] - row[k][1] >= 1e-4 and can:
                w = {t: math.exp(x - row[0][1]) for t, x in row[:k]}; Z = sum(w.values()); C = seen[before]; n = sum(C[t] for t in w); used += 1
                for i, p in enumerate(PRIOR): total[i] += min(math.log((C[t] + p * w[t] / Z) / ((n + p) * w[t] / Z)) for t in can)
                C[can[0]] += 1
            before += (token,)
    return total, used


def joined(parts, places=()):
    """The sums of shares() over parts of the answers and of same_place() over the prompts, and the evidence: the mean of all these products, half of the weight for each of the two."""
    mean = lambda X: max(X) + math.log(sum(math.exp(x - max(X)) for x in X) / len(X)); total = [[sum(p["total"][i][s] for p in parts) for s in range(len(STEPS))] for i in range(len(SCORES))]; gain = [sum(p["gain"][i] for p in parts) for i in range(len(SCORES))]
    n = sum(p["tokens"] for p in parts); i = max(range(len(SCORES)), key=lambda i: max(total[i])); one = mean([x for t in total for x in t]); two = mean([sum(t[j] for t, _ in places) for j in range(len(PRIOR))]) if places else one
    return dict(tokens=n, skipped=sum(p["skipped"] for p in parts), never=[x for p in parts for x in p["never"]], evidence=mean([one, two]) / math.log(10), shares=one / math.log(10), places=two / math.log(10), what=SCORES[i], gain=gain[i] / max(n, 1))
