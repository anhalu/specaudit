#!/usr/bin/env python3
"""plainprobe.py - plain conformance probe for an OpenAI-compatible vLLM server.

Every probe sends a few requests with an extreme value whose right outcome is
certain (or nearly so), or leaves a value out and expects the same answer as
sending the declared default. No statistics: each rule is a fixed count.
Each probe is sent twice: alone (one request at a time) and all together.
All together, batching moves the last digits of the scores, so an equal seed may
now and then give another text; there the same-answer rules ask for a majority.

  python plainprobe.py --url http://127.0.0.1:8000 --model M --seed 1 \
     --defaults '{"temperature":0.6,"top_p":0.95,"top_k":20}' --out r.json
Exit code: 0 nothing wrong, 1 at least one WRONG, 2 the probe could not run.
"""
import argparse, json, random, sys, time, urllib.error, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

NEUTRAL = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
           "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}
PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty")
PATHS = {"completions": "/v1/completions", "chat": "/v1/chat/completions",
         "responses": "/v1/responses", "batch": "/v1/chat/completions/batch"}
SURE = ["The capital of France is", "Monday, Tuesday, Wednesday,", "1, 2, 3, 4, 5, 6,",
        "A, B, C, D, E,", "January, February, March,"]
OPEN = ["Write a short story about a dragon.", "My favourite place in the world is",
        "Once upon a time there was", "Some ideas for a birthday present:",
        "The strangest dream I ever had was"]
LOOP = ["yes yes yes yes yes yes yes yes", "dog dog dog dog dog dog dog dog",
        "Repeat after me: la la la la la la la la", "one two one two one two one two",
        "Tell me about cats. Cats are"]
WORDS = [" dog", " cat", " red", " blue", " house", " water"]
OK, WRONG, UNSURE = "ok", "WRONG", "cannot tell"


class Answer:
    def __init__(self, texts=(), tokens=None, code=200, error=""):
        self.texts, self.tokens, self.code, self.error = tuple(texts), tokens, code, error

    @property
    def text(self):
        return self.texts[0] if self.texts else ""


class Server:
    def __init__(self, url, model, timeout):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout
        self.fields = {}
        spec = self.http("/openapi.json")[1] or {}
        for ep, path in PATHS.items():
            post = spec.get("paths", {}).get(path, {}).get("post") if spec else None
            if spec and not post:
                continue
            if not post:                       # no public schema: assume everything is there
                if ep != "batch":
                    self.fields[ep] = None
                continue
            body = post.get("requestBody", {}).get("content", {}).get("application/json", {})
            self.fields[ep] = self.props(spec, body.get("schema", {})) or None

    def props(self, spec, s):
        if "$ref" in s:
            s = spec["components"]["schemas"][s["$ref"].split("/")[-1]]
        out = set(s.get("properties", {}))
        for k in ("allOf", "anyOf", "oneOf"):
            for x in s.get(k, []):
                out |= self.props(spec, x)
        return out

    def has(self, ep, field):
        return self.fields[ep] is None or field in self.fields[ep]

    def http(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, {"error": e.read()[:300].decode("utf8", "replace")}
        except Exception as e:                 # refused, reset, timeout
            return 0, {"error": repr(e)}

    def token_id(self, word):
        code, r = self.http("/tokenize", {"model": self.model, "prompt": word,
                                          "add_special_tokens": False})
        t = r.get("tokens") if code == 200 else None
        return t[0] if t and len(t) == 1 else None

    def ask(self, spec):
        ep, prompt, n_tok, params = spec
        p = {k: v for k, v in params.items() if v is not None and self.has(ep, k)}
        p["model"] = self.model
        msg = [{"role": "user", "content": prompt}]
        if ep == "completions":
            p.update(prompt=prompt, max_tokens=n_tok)
        elif ep == "chat":
            p.update(messages=msg, max_tokens=n_tok)
        elif ep == "batch":
            p.update(messages=[msg, msg], max_tokens=n_tok)
        else:
            p.update(input=prompt, max_output_tokens=n_tok, store=False)
        code, r = self.http(PATHS[ep], p)
        if code != 200:
            return Answer(code=code, error=str(r.get("error"))[:300])
        use = r.get("usage") or {}
        if ep == "completions":
            return Answer([c["text"] for c in r["choices"]], use.get("completion_tokens"))
        if ep in ("chat", "batch"):
            ch = sorted(r["choices"], key=lambda c: c.get("index", 0))
            return Answer([(c["message"].get("reasoning") or c["message"].get("reasoning_content") or "")
                           + (c["message"].get("content") or "") for c in ch],
                          use.get("completion_tokens"))
        t = "".join(c.get("text") or "" for o in r.get("output", []) for c in (o.get("content") or []))
        return Answer([t], use.get("output_tokens"))


# ---- judges: list of answers -> (verdict, note) --------------------------------

def guarded(judge):
    """Errors first: a crash is WRONG, a refusal (4xx) cannot be judged."""
    def f(a, together=False):
        bad = [x for x in a if x.code != 200]
        if any(x.code == 0 or x.code >= 500 for x in bad):
            return WRONG, "server error: " + bad[0].error[:160]
        if bad:
            return UNSURE, "refused: " + bad[0].error[:160]
        return judge(a, together) if judge in (all_same, omitted_equals_sent) else judge(a)
    return f


def same_as_first_two(groups):
    """groups: per prompt, first two answers are temperature 0, the rest must equal them."""
    def j(a):
        i, miss, n = 0, 0, 0
        for g in groups:
            part, i = a[i:i + g], i + g
            if part[0].texts != part[1].texts:
                continue
            n += g - 2
            miss += sum(x.texts != part[0].texts for x in part[2:])
        if not n:
            return UNSURE, "temperature 0 is itself not repeatable"
        return (WRONG if miss > 1 else OK), f"{miss} of {n} differ from the temperature 0 answer"
    return guarded(j)


def all_same(a, together=False):
    c = Counter(x.texts for x in a).most_common(1)[0][1]
    return (WRONG if len(a) - c > (len(a) // 2 if together else 1) else OK), f"{len(a) - c} of {len(a)} differ from the usual answer"


def spread(least, most):
    def j(a):
        d = len({x.text for x in a})
        return (OK if least <= d <= most else WRONG), f"{d} different answers in {len(a)}, right is {least} to {most}"
    return guarded(j)


def only_words(words, need=None):
    def j(a):
        bad = [t for x in a for t in x.texts if not t.strip() or set(t.split()) - set(words)]
        return (WRONG if bad else OK), f"{len(bad)} answers with another word" + (f", e.g. {bad[0][:40]!r}" if bad else "")
    return guarded(j)


def omitted_equals_sent(a, together=False):
    """triples: value sent, value sent again, value left out."""
    n = len(a) // 3
    rep = sum(a[3 * i].texts != a[3 * i + 1].texts for i in range(n))
    omi = sum(a[3 * i].texts != a[3 * i + 2].texts for i in range(n))
    note = f"left out differs from sent {omi} of {n}, sent twice differs {rep} of {n}"
    if omi >= (9 if together else 3) and omi >= 3 * rep:
        return WRONG, note
    return (UNSURE if rep > n // 4 else OK), note


def penalty_changes(a):
    """triples: no penalty, strong penalty, strong penalty again (temperature 0)."""
    n = len(a) // 3
    same = [(a[3 * i].texts == a[3 * i + 1].texts, a[3 * i].texts == a[3 * i + 2].texts) for i in range(n)]
    k, split = sum(x + y for x, y in same), sum(x != y for x, y in same)
    bad = k > n or split
    return (WRONG if bad else OK), f"{k} of {2 * n} answers not changed by the strong penalty, {split} prompts only sometimes"


def word_gone(word):
    def j(a):
        if word.strip() not in a[0].text.split():
            return UNSURE, f"{word!r} is not in the plain answer"
        k = sum(word.strip() in t.split() for x in a[1:] for t in x.texts)
        return (WRONG if k else OK), f"{k} of {len(a) - 1} answers still contain {word!r}"
    return guarded(j)


# ---- probes --------------------------------------------------------------------

def build(srv, ep, declared, seed):
    rnd = random.Random(f"{seed}-{ep}")
    sure, opn, loop = rnd.sample(SURE, 2), rnd.sample(OPEN, 2), rnd.sample(LOOP, 4)
    base = 1000 * seed
    out = []

    def add(field, name, specs, judge):
        missing = [f for f in ([field] if field in NEUTRAL else field.split("+")) if not srv.has(ep, f)
                   and f not in ("all defaults",)]
        if missing:
            out.append((ep, field, name, [], lambda a, t: (UNSURE, "not a field of this endpoint")))
        else:
            out.append((ep, field, name, specs, judge))

    def P(**kw):
        return {**NEUTRAL, **kw}

    # a default that this endpoint gives no way to switch off
    stuck = [f for f in NEUTRAL if not srv.has(ep, f) and declared[f] != NEUTRAL[f]]

    def like_greedy(field, **kw):
        specs = []
        for q in sure:
            specs += [(ep, q, 6, P(temperature=0.0, seed=base + i)) for i in range(2)]
            specs += [(ep, q, 6, P(seed=base + 10 + i, **kw)) for i in range(8)]
        add(field, "extreme value equals temperature 0", specs, same_as_first_two([10, 10]))

    # temperature
    add("temperature", "0 repeated gives one answer",
        [(ep, sure[0], 12, P(temperature=0.0, seed=base + i)) for i in range(12)], guarded(all_same))
    hot = [(ep, sure[0], 3, P(temperature=100.0, seed=base + i)) for i in range(20)]
    if stuck:
        add("temperature", "100 gives noise", [], lambda a, t: (UNSURE, f"cannot switch off {stuck}"))
    else:
        add("temperature", "100 gives noise, all other values neutral", hot, spread(18, 20))
    # top_p, top_k, min_p at a high temperature
    like_greedy("top_p", temperature=5.0, top_p=1e-6)
    like_greedy("top_k", temperature=5.0, top_k=1)
    like_greedy("min_p", temperature=5.0, min_p=1.0)
    others = [f for f in stuck if f != "top_k"]
    if not others:
        add("top_k", "3 at temperature 100 gives 3 first tokens",
            [(ep, sure[1], 1, P(temperature=100.0, top_k=3, seed=base + i)) for i in range(20)], spread(2, 4))
        k = declared["top_k"]
        omit = lambda n: [(ep, sure[1], 1, P(temperature=100.0, top_k=None, seed=base + i)) for i in range(n)]
        if k in (0, -1):
            add("top_k", "left out: no cut", omit(20), spread(15, 20))
        elif 1 < k <= 30:
            add("top_k", f"left out: {k} first tokens at temperature 100", omit(2 * k),
                spread(max(2, k // 3), k + 2))

    # value left out = declared value sent (same seed)
    for f in ("temperature", "top_p", "top_k", "min_p"):
        specs = []
        for i in range(10):
            q, s = opn[i % 2], base + 50 + i
            sent = (ep, q, 40, P(seed=s, **{f: declared[f]}))
            specs += [sent, sent, (ep, q, 40, P(seed=s, **{f: None}))]
        add(f, "left out equals declared default sent, same seed", specs, guarded(omitted_equals_sent))
    specs = []
    for i in range(10):
        q, s = opn[i % 2], base + 70 + i
        sent = (ep, q, 40, {**declared, "seed": s})
        specs += [sent, sent, (ep, q, 40, {"seed": s})]
    out.append((ep, "all defaults", "all left out equals all declared defaults sent, same seed", specs,
                guarded(omitted_equals_sent)))

    # penalties
    for f, strong in (("presence_penalty", 2.0), ("frequency_penalty", 2.0), ("repetition_penalty", 100.0)):
        specs = []
        for q in loop[:2] + opn:               # a loop may survive -2, a free text does not stay the same
            s = (ep, q, 64, P(temperature=0.0, **{f: strong}))
            specs += [(ep, q, 64, P(temperature=0.0)), s, s]
        add(f, "strong value changes the answer", specs, guarded(penalty_changes))
        specs = []
        for q in loop + opn:
            sent = (ep, q, 64, P(temperature=0.0, **{f: declared[f]}))
            specs += [sent, sent, (ep, q, 64, P(temperature=0.0, **{f: None}))]
        add(f, "left out equals declared default sent, temperature 0", specs, guarded(omitted_equals_sent))
    add("repetition_penalty", "100 stops a repeated word",
        [(ep, LOOP[1], 40, P(temperature=0.0))] +
        [(ep, LOOP[1], 40, P(temperature=0.0, repetition_penalty=100.0)) for _ in range(5)],
        guarded(lambda a: (UNSURE, "no loop in the plain answer") if a[0].text.count(" dog") < 6 else
                ((WRONG if max(x.text.count(" dog") for x in a[1:]) > 2 else OK),
                 f"repeats {a[0].text.count(' dog')} times without, {max(x.text.count(' dog') for x in a[1:])} with")))

    # token lists; two different words at once, so that a mix-up between requests shows
    ids = [(w, srv.token_id(w)) for w in WORDS]
    ids = [(w, t) for w, t in ids if t is not None]
    rnd.shuffle(ids)
    if len(ids) >= 3:
        for w, t in ids[:2]:
            add("logit_bias", f"+100 forces{w}",
                [(ep, opn[i % 2], 8, P(seed=base + i, logit_bias={str(t): 100})) for i in range(8)],
                only_words([w.strip()] + [w.strip() * j for j in range(2, 9)]))
            add("allowed_token_ids", f"one-token list gives{w}",
                [(ep, opn[i % 2], 8, P(seed=base + i, allowed_token_ids=[t])) for i in range(8)],
                only_words([w.strip()]))
        (w1, t1), (w2, t2), (w3, t3) = ids[:3]
        add("allowed_token_ids", "two-token list",
            [(ep, opn[i % 2], 12, P(temperature=5.0, seed=base + i, allowed_token_ids=[t2, t3])) for i in range(8)],
            only_words([w2.strip(), w3.strip()]))
        add("min_tokens+logit_bias+stop_token_ids", "10 tokens before a forced stop token",
            [(ep, opn[0], 20, P(seed=base + i, stop_token_ids=[t1], logit_bias={str(t1): 100},
                                min_tokens=10)) for i in range(5)],
            guarded(lambda a: (WRONG if any((x.tokens or 0) < 10 * (len(x.texts) or 1) for x in a) else OK,
                               f"lengths {[x.tokens for x in a]}")))
    dog = srv.token_id(" dog")
    if dog is not None:
        add("logit_bias", "-100 removes a word",
            [(ep, LOOP[1], 24, P(temperature=0.0))] +
            [(ep, LOOP[1], 24, P(temperature=0.0, logit_bias={str(dog): -100})) for _ in range(5)],
            word_gone(" dog"))
    add("bad_words", "a banned word is gone",
        [(ep, LOOP[1], 24, P(temperature=0.0))] +
        [(ep, LOOP[1], 24, P(temperature=0.0, bad_words=["dog"])) for _ in range(5)], word_gone(" dog"))

    # seed and n
    add("seed", "same seed, same answer",
        [(ep, opn[0], 24, P(seed=base + 7)) for _ in range(8)], guarded(all_same))
    add("seed", "other seeds, other answers",
        [(ep, opn[0], 24, P(seed=base + i)) for i in range(12)], spread(10, 12))
    add("n", "4 different answers at temperature 1",
        [(ep, opn[1], 24, P(n=4, seed=base + i)) for i in range(4)],
        guarded(lambda a: (OK if all(len(x.texts) >= 4 and len(set(x.texts)) >= 3 for x in a) else WRONG,
                           f"different answers per request {[len(set(x.texts)) for x in a]}")))
    add("n", "4 equal answers with top_k 1",
        [(ep, sure[0], 6, P(n=4, temperature=5.0, top_k=1, seed=base + i)) for i in range(4)],
        guarded(lambda a: (OK if all(len(x.texts) >= 4 and len(set(x.texts)) == 1 for x in a) else WRONG,
                           f"different answers per request {[len(set(x.texts)) for x in a]}")))
    if ep == "batch":                          # n is documented as 1 there
        out[:] = [o for o in out if o[1] != "n"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--defaults", default="{}", help="declared defaults, JSON; missing means neutral")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--endpoints", default="completions,chat,responses,batch")
    ap.add_argument("--parallel", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    srv = Server(a.url, a.model, a.timeout)
    declared = {**NEUTRAL, **{k: v for k, v in json.loads(a.defaults).items() if k in NEUTRAL}}
    eps = [e for e in a.endpoints.split(",") if e in srv.fields]
    probes = [p for ep in eps for p in build(srv, ep, declared, a.seed)]
    if not probes or srv.ask((eps[0], "Hello", 2, {})).code != 200:
        print("the server does not answer")
        return 2
    rows = []

    def judge(mode, p, answers):
        v, note = p[4](answers, mode == "together")
        rows.append({"mode": mode, "endpoint": p[0], "field": p[1], "probe": p[2], "verdict": v, "note": note,
                     "answers": [list(x.texts) for x in answers] if v == WRONG else None})

    for p in probes:
        judge("alone", p, [srv.ask(s) for s in p[3]])
    jobs = [(i, j, s) for i, p in enumerate(probes) for j, s in enumerate(p[3])]
    random.Random(a.seed).shuffle(jobs)
    with ThreadPoolExecutor(a.parallel) as ex:
        got = dict(zip([(i, j) for i, j, _ in jobs], ex.map(lambda x: srv.ask(x[2]), jobs)))
    for i, p in enumerate(probes):
        judge("together", p, [got[i, j] for j in range(len(p[3]))])

    print(f"{'endpoint':12} {'field':42} verdict")
    table = {}
    for r in rows:
        table.setdefault((r["endpoint"], r["field"]), []).append(r)
    for (ep, f), rs in table.items():
        vs = {r["verdict"] for r in rs}
        v = WRONG if WRONG in vs else OK if OK in vs else UNSURE
        print(f"{ep:12} {f:42} {v}")
        for r in rs:
            if r["verdict"] == WRONG or (v == UNSURE and r["mode"] == "alone"):
                print(f"{'':14}[{r['mode']}] {r['probe']}: {r['note']}")
    wrong = sum(r["verdict"] == WRONG for r in rows)
    sec = time.time() - t0
    print(f"{len(rows)} probe results, {wrong} WRONG, {2 * len(jobs)} requests, {sec:.0f} s")
    if a.out:
        json.dump({"seed": a.seed, "seconds": sec, "requests": 2 * len(jobs), "wrong": wrong,
                   "declared": declared, "rows": rows}, open(a.out, "w"), indent=1)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
