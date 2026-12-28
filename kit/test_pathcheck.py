#!/usr/bin/env python3
"""pathcheck.py against a made-up server that needs no GPU: a random network over 900 tokens, a batch with slots, the endpoints of vLLM, all sampling values honoured. The kinds of runs differ in the defaults, equal scores, 8 slots or many, refused values. BROKEN holds variants with one fault each.
    test_pathcheck.py [right runs, default 200] [runs of each broken variant, default 2]     (needs numpy)      test_pathcheck.py --http: one right and one broken run over real HTTP
    Environment: ROUNDED=1: strong peaks and log-probabilities rounded as in 32-bit sums; FIRST: the number of the first right run; JOBS: how many at a time; MARKS: "draw", "blank" or "no row": see Fake"""
import itertools, json, os, re, sys, tempfile, threading, time, zlib
from collections import Counter
from multiprocessing import Pool
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import pathcheck as pc
from answercheck import Refused
VERDICT = pc.verdict; V = 900; THINK, UNTHINK, EOS, EOS2 = 890, 891, 892, 893
WORD = ["".join(x) for x in itertools.product("bdfgklmnprst", "aeiou", "bdfgklmnprst")][:445]
LEADS = [b"\xe2\x80", b" \xf0\x9f", b"\xc3"]; PARTS = [bytes([x]) for x in range(0x80, 0x8e)]                             # pieces of characters, as in real vocabularies: the same piece ends many characters
BYTES = [((" " if i % 2 else "") + WORD[i // 2]).encode() for i in range(870)] + LEADS + PARTS + ["\u2002".encode(), "\u2003".encode(), "À".encode()] + [x.encode() for x in ("<think>", "</think>", "<|end|>", "<|stop|>", ".", ",", "\n", "é")] + [b"\xf0", b"\xf1"]
FIRST_, MORE, PARTS_AT = list(range(870, 873)), list(range(873, 887)), 873; decode = lambda ids: b"".join(BYTES[t] for t in ids).decode("utf-8", "replace"); TEXT = [decode([t]) for t in range(V)]; ID = {t: i for i, t in enumerate(TEXT)}
assert len(BYTES) == V


def in_context(t, before):
    """The name of a token in vLLM where log-probabilities carry texts (engine/logprobs.py): a piece of a character is "" until the character is complete, and then the whole character."""
    if not TEXT[t].endswith("\ufffd"): return TEXT[t]
    for n in range(1, min(len(before), 4) + 1):
        c = before[-n:]; full = decode(c + [t])
        if full.endswith("\ufffd"): continue
        k = len(c)
        while k and TEXT[c[k - 1]].endswith("\ufffd"): k -= 1
        return full[len(decode(c[:k])):]
    return ""


QWEN = dict(temperature=0.6, top_p=0.95, top_k=20); FULL = dict(temperature=0.7, top_p=0.9, top_k=12, min_p=0.05, presence_penalty=0.3, frequency_penalty=0.2, repetition_penalty=1.1); WIDE = dict(temperature=0.9, top_p=0.85, top_k=40, min_p=0.04, presence_penalty=0.6, frequency_penalty=0.4, repetition_penalty=1.15)
g = np.random.default_rng(5); NOISE = g.normal(0, 2.0, (4096, V)).astype(np.float32); POPULAR = (-1.1 * np.log(1 + g.permutation(V))).astype(np.float32)
QUICK = getattr(pc, "QUICK", ("Answer with the single word yes.",))


def tokens(text): return [ID.get(x, zlib.crc32(x.encode()) % 870) for x in re.findall(r"<[^>]*>| ?[A-Za-z]+|.|\n", text)]


def pieces(text):
    """An answer cut into tokens again: tokens() takes words that stand without a space between them for one."""
    global CUT; CUT = CUT or re.compile("|".join(re.escape(x) for x in sorted({x for x in TEXT if x}, key=len, reverse=True)) + "|.", re.S); return [ID.get(x, 0) for x in CUT.findall(text)]


CUT = None; COMMON = [int(t) for t in np.argsort(-POPULAR) if t < 870][:40]; MATES = {t: next(u for u in COMMON[5:] + COMMON if u % 2 and u // 2 != t // 2 and (u * 7 + t) % 3 == 0) for t in COMMON[4:24]}


class Request:
    def __init__(self, p, prompt, length, ignore_eos): self.p = p; self.prompt = prompt; self.length = length; self.ignore_eos = ignore_eos; self.out = []; self.steps = []; self.count = np.zeros(V, np.float32); self.inp = np.zeros(V, bool); self.inp[prompt] = True; self.finish = None; self.short = any(tokens(x) == prompt[:-2] for x in QUICK); self.stops = (); self.stop = (); self.form = None; self.given = ()


class Fake(pc.Client):
    tick = 0.01

    def __init__(self, seed=0, defaults=QWEN, fault="", ids=False, conf=True, coarse=True, slots=1000, refuse=(), rounded=False, hide=None, open_=False, marks=""):
        self.marks = marks                                                      # the model also draws its end tokens in the middle, and: "blank": a front end that returns them as "" at Responses but names them in the row; "no row": gives no row for the token that ends an answer
        self.open_ = open_                                                      # with hide: chat shows the thinking
        self.hide = hide                                                        # Responses gives no log-probabilities, and this many tokens of hidden thinking come before its text
        self.rounded = rounded                                                  # one token often has nearly the whole chance, and the log-probabilities are wrong together by up to 3e-6, as in 32-bit sums: with a ban of that token, what is left is mostly error
        self.slots = slots; self.refuse = refuse; self.coarse = coarse; self.r = np.random.default_rng(seed); self.defaults = dict(defaults); self.fault = fault; self.ids = ids; self.conf = conf; self.model = "fake"; self.engine = "vllm"; self.version = "0"; self.old = {}

    def model_files(self): return dict(self.defaults, eos_token_id=[EOS, EOS2]) if self.conf else None

    # ------------------------------------------------ the way of the values

    def values(self, e, b, j=0, k=0):
        """j: which conversation of a batch chat; k: which answer, with n above 1."""
        f = self.fault; p = {}; lost = f[len(LATER):] if k and f.startswith(LATER) else ""
        if lost: b = {} if lost == "all values" else {n: v for n, v in b.items() if n != lost}
        for n, api in pc.API.items():
            v = b.get(n, api if n == lost else None)
            if f == "zero counts as left out" and not v: v = None
            if f == "the engine's default counts as left out" and v == api: v = None
            if f == "chat forgets min_p" and e == "chat" and n == "min_p": v = None
            if f == "batch chat forgets presence_penalty" and e == "batch" and n == "presence_penalty": v = None
            if f == "batch chat: only the first conversation gets the values" and e == "batch" and j: v = None
            if f == "completions swaps presence and frequency" and e == "completions" and n in pc.PENALTIES[:2]: v = b.get(pc.PENALTIES[n == pc.PENALTIES[0]])
            p[n] = v if v is not None else api if f == "Responses ignores the server's top_k" and e == "responses" and n == "top_k" or f == "server's temperature ignored when left out" and n == "temperature" else self.defaults.get(n, api)
        p["top_k"] = max(p["top_k"], 0) + (f == "top_k one too many" and p["top_k"] > 0)
        p["bias"] = {int(t): x for t, x in (b.get("logit_bias") or {}).items()}; p["allowed"] = b.get("allowed_token_ids"); p["min_tokens"] = b.get("min_tokens") or 0; p["budget"] = b.get("thinking_token_budget"); p["bad"] = []
        for w in b.get("bad_words") or []:
            x, y = tokens(w), tokens(" " + w); p["bad"] += [x] + [y] * (len(x) == len(y) and x[0] != y[0] and f != "bad_words miss the form with a space")
        p["odd"] = f == "one conversation of a batch chat hardly draws the second-best token" and e == "batch" and j == 1
        if e == "responses": p.update(allowed=None, min_tokens=0, bad=[])      # no such fields
        if f in NEW and f.startswith(DROPS) and e == "responses":
            n = f[len(DROPS):]
            if n == "logit_bias": p["bias"] = {}
            else: p[n] = max(self.defaults.get(n, pc.API[n]), 0)
        if f == "min_tokens ignored in chat" and e == "chat": p["min_tokens"] = 0
        if f == "logit_bias ignored in batch chat" and e == "batch": p["bias"] = {}
        if f == "allowed_token_ids loses its most likely token" and p["allowed"]: p["allowed"] = [t for t in p["allowed"] if t != max(p["allowed"], key=lambda t: POPULAR[t])]
        if f == "thinking budget four times too long" and p["budget"]: p["budget"] *= 4
        if f == "min_tokens stops 5 early": p["min_tokens"] = max(p["min_tokens"] - 5, 0)
        if p["temperature"] == 0: p.update(top_p=1.0, top_k=0, min_p=0.0)
        return p

    # ------------------------------------------------ the network and the sampler

    def scores(self, q):
        s = (q.prompt + q.out)[-10:]; x = 17 + NOISE[(s[-1] * 31 + s[-2] * 17 + len(q.out)) % 4096] + POPULAR; x = x.copy(); x[s] += 2.5; x[THINK:EOS2 + 1] = 0
        if self.coarse: x = np.round(x * 8) / 8                                 # scores in steps of 1/8, as bf16 gives between 16 and 32: many tokens have equal scores
        if not q.out and q.think: x[THINK] = 40
        if TEXT[s[-1]].endswith("\ufffd") and in_context(PARTS_AT, q.out) != in_context(PARTS_AT, []) or s[-1] in FIRST_: x[MORE] += 12       # an open character is nearly always completed
        elif NOISE[(s[-1] * 13 + s[-2] * 7 + len(q.out)) % 4096, 0] > 2: x[FIRST_] += 9                                                 # and now and then one begins
        if s[-1] in MATES: x[MATES[s[-1]]] += 6                                 # words that often stand together
        if q.short and len(q.out) > 1: x[EOS] = x.max() + 1
        elif self.marks and NOISE[(s[-1] * 11 + s[-3] * 3 + len(q.out)) % 4096, 1] > 1: x[[EOS, EOS2]] = x.max() - (0.5, 0.5 if self.coarse else 1)
        h = NOISE[(s[-1] * 7 + s[-2] * 5 + len(q.out)) % 4096]
        if self.rounded and h[1] > 0: x[x.argmax()] += 6 + 3 * abs(h[2]) + 4 * abs(h[3])
        return x

    def token(self, q, x, p, greedy_beside):
        f = self.fault; x = x.copy(); i = len(q.out); T = p["temperature"]; count = q.count + (self.old.get(q.slot, 0) if f == "a reused slot keeps the counts of the answer before" else 0)
        if f == "temperature before the penalties" and T: x /= T
        if p["allowed"]: y = np.full(V, -np.inf, np.float32); y[p["allowed"]] = x[p["allowed"]]; x = y
        if f != "logit_bias only at the first token" or i == 0:
            for t, b in p["bias"].items(): x[t] += b
        if i < p["min_tokens"] + (f == "the end is allowed one token after min_tokens" and p["min_tokens"] > 0): x[[EOS, EOS2]] = -np.inf
        r = p["repetition_penalty"]; on = count > 0; old = on if f == "repetition_penalty forgets the prompt" else on | q.inp
        if r != 1: x = np.where(old, np.where(x > 0, x / r, x * r), x)
        x = x - p["frequency_penalty"] * count - p["presence_penalty"] * on
        for w in p["bad"]:
            before = q.out[:-1] if f == "bad_words of two tokens look one token too far back" else q.out
            if len(w) == 1 or before[-(len(w) - 1):] == w[:-1]: x[w[-1]] = -np.inf
        if p["budget"] is not None and THINK in q.out and UNTHINK not in q.out and i - q.out.index(THINK) - 1 >= p["budget"]: return UNTHINK
        if T == 0: return int(x.argmax())
        if f == "a greedy neighbour switches the temperature off" and greedy_beside: T = 1
        if f == "temperature before the penalties": T = 1
        o = np.argsort(-x, kind="stable"); y = x[o].astype(np.float64) / T; w = np.exp(y - y[0]); k = p["top_k"] or V; w[k:] = 0
        if p["min_p"]: w[w < p["min_p"]] = 0
        if p["top_p"] < 1: c = np.cumsum(w); w[1:][c[:-1] > p["top_p"] * c[-1]] = 0
        if f == "the second-best token comes a third as often" or p.get("odd"): w[1] *= 1 / 3 if not p.get("odd") else 0.1
        if f == "the last allowed token is lost" and (w > 0).sum() > 1 and (w == 0).any() and p["top_p"] < 1: w[(w > 0).sum() - 1] = 0
        if f == "draft and target share their noise" and i % 4 != 3:             # three of four tokens are drafts: a weaker model with the same filters proposes, and the token after a refused draft is drawn with the noise of that draft
            h = NOISE[(q.out[-1] * 11 + i if q.out else i) % 4096][:V]; dr = x + 0.5 * h; d = np.argsort(-dr, kind="stable"); z = np.zeros(V); a = d[:k]; z[a] = np.exp((dr[a] - dr[a[0]]) / T); z /= z.sum(); P = np.zeros(V); P[o] = w / w.sum(); g_ = self.r.gumbel(size=V)
            with np.errstate(divide="ignore"):
                t = int((np.log(z) + g_).argmax())
                return t if self.r.random() * z[t] < P[t] else int((np.log(np.maximum(P - z, 0)) + g_).argmax())
        c = np.cumsum(w); return int(o[min(np.searchsorted(c, self.r.random() * c[-1], side="right"), V - 1)])

    def step(self, active):
        greedy = any(q.p["temperature"] == 0 for q in active); f_ = self.fault
        for q in list(active):
            x = self.scores(q); lp = x - x.max(); lp = lp - np.log(np.exp(lp).sum()); t = self.token(q, x, q.p, greedy); top = np.argpartition(-lp, 20)[:20]; lp = np.minimum(lp + 3e-6 * abs(NOISE[(t * 3 + len(q.out)) % 4096, 4]).clip(0, 1), 0) if self.rounded else lp; top = top[np.argsort(-lp[top])]
            q.steps.append((t, float(lp[t]), [(int(u), float(lp[u])) for u in top])); q.out.append(t); q.count[t] += 1
            if not q.ignore_eos and t in (EOS, EOS2) or t in q.stops and f_ != "stop_token_ids ignored" or q.stop and any(x in decode(q.out) for x in q.stop) and f_ != "stop strings ignored": q.finish = "stop"
            elif len(q.out) >= q.length: q.finish = "length"

    def play(self, jobs):
        """All requests on one clock, in slots; a request joins and leaves the batch as time goes by."""
        wait = []; result = [None] * len(jobs); parts = {}
        for i, (at, path, b) in enumerate(jobs):
            e = next(k for k, v in pc.ENDPOINTS.items() if v == path)
            if b.get("use_beam_search"): result[i] = self.beam(e, b); continue
            if (b.get("thinking_token_budget") is not None) and self.fault == "no reasoning parser": result[i] = Refused("no --reasoning-parser"); continue
            if any(b.get(n) for n in self.refuse): result[i] = Refused("not supported here"); continue
            size = b.get("max_tokens") or b.get("max_completion_tokens") or b.get("max_output_tokens")
            if (b.get("min_tokens") or 0) > size: result[i] = Refused("min_tokens must be less than or equal to max_tokens"); continue
            ms = b["messages"] if e == "batch" else [b.get("messages")]; think = (b.get("chat_template_kwargs") or {}).get("enable_thinking", False); parts[i] = []
            for j, m, k in [(j, m, k) for j, m in enumerate(ms) for k in range(b.get("n") or 1)]:
                ids = (tokens(b["prompt"]) if isinstance(b["prompt"], str) else b["prompt"]) if e == "completions" else self.template(m if m else [dict(content=b["input"])], think)
                q = Request(self.values(e, b, j, k), ids, b.get("max_tokens") or b.get("max_completion_tokens") or b.get("max_output_tokens"), b.get("ignore_eos", False)); q.think = ids[-1] == ID["\n"]; q.stops = frozenset(b.get("stop_token_ids") or ()); q.stop = tuple(b.get("stop") or ()); q.form = b.get("response_format"); q.length += (self.hide or 0) * 0; wait.append((at, i, q)); parts[i].append(q)
        wait.sort(key=lambda x: x[0]); now = 0.0; active = []; f = self.fault; free = list(range(self.slots))
        while wait or active:
            while wait and free and (wait[0][0] <= now or not active):
                at, _, q = wait.pop(0); now = max(now, at)
                q.slot = free.pop(0); active.append(q)
                if f == "a new request resets the repetition_penalty of the others":
                    for o in active[:-1]: o.p = dict(o.p, repetition_penalty=1.0)
            self.step(active); now += self.tick; done = [q for q in active if q.finish]
            for q in done:
                k = active.index(q); self.old[q.slot] = q.count; free.insert(0, q.slot); last = active[-1]
                if last is not q:
                    if f == "a moved row takes the top_p and top_k of the row it replaces": last.p = dict(last.p, top_p=q.p["top_p"], top_k=q.p["top_k"])
                    active[k] = last
                active.pop()
        for i, qs in parts.items():
            many = jobs[i][2].get("top_logprobs") or jobs[i][2].get("logprobs"); many = many if isinstance(many, int) and many > 1 else 20
            result[i] = self.answer(next(k for k, v in pc.ENDPOINTS.items() if v == jobs[i][1]), [([(t, x, top[:many]) for t, x, top in q.steps], q.finish) for q in qs], qs, many)
        return result

    def template(self, messages, think): return tokens(messages[0]["content"]) + ([ID["."], ID["\n"]] if think else [ID["\n"], ID["."]])

    def content(self, q):
        """The text of an answer, as an engine gives it: without the end token and what follows a stop string; with a schema the answer to it."""
        f = self.fault
        if q.form and f != "the schema is ignored": x = '{"a": %d, "b": %s, "c": "%s"}' % (1 + q.out[0] % 3, ("true", "false")[q.out[1] % 2], ("sad", "glad")[q.out[2] % 2]); at = next((i for i, c in enumerate(x) if ord(c) + PIECES in q.stops), len(x)); return x[:at] if f == "stop tokens are let into the grammar" else x, "stop"      # a right server writes the same with other tokens
        t = decode([x for x in q.out if x not in (EOS, EOS2)]); at = min((t.find(x) for x in q.stop if x in t), default=-1) if f != "stop strings ignored" else -1; return (t[:at] if at >= 0 else t), q.finish

    def answer(self, e, A, qs=None, many=20):
        n = lambda t: f"token_id:{t}"; full = lambda t, x, top: [(t, long_(x))] + [(u, long_(y)) for u, y in top if u != t]; name = (lambda t, before: n(t)) if e != "responses" or self.ids and not self.marks else in_context; own = (lambda t, before: "" if t in (EOS, EOS2) else name(t, before)) if e == "responses" and self.marks == "blank" else name; usage = dict(prompt_tokens=sum(len(q.prompt) for q in qs), input_tokens=sum(len(q.prompt) for q in qs)) if qs and e != "completions" else dict(prompt_tokens=len(qs[0].prompt)) if qs else {}; C = [self.content(q) for q in qs or ()]; usage |= dict(completion_tokens=sum(len(s) for s, _ in A), output_tokens=sum(len(s) for s, _ in A))
        if self.marks == "no row": A = [(s[:-1] if f == "stop" and s and s[-1][0] in (EOS, EOS2) else s, f) for s, f in A]
        if e == "completions": return dict(choices=[dict(index=i, finish_reason=f, logprobs=dict(tokens=[n(t) for t, _, _ in s], token_logprobs=[short(x) for _, x, _ in s], top_logprobs=[{n(u): y for u, y in full(*a)} for a in s]), **(dict(text=C[i][0], token_ids=qs[i].out) if qs else {})) for i, (s, f) in enumerate(A)], usage=usage)
        rows = [[dict(token=own(t, b), logprob=short(x), top_logprobs=[dict(token=name(u, b), logprob=y) for u, y in full(t, x, top)[:many]]) for i, (t, x, top) in enumerate(s) for b in [[y[0] for y in s[max(i - 4, 0):i]]]] for s, _ in A]      # the returned token first, cut at 20, as vLLM does
        if e == "responses" and self.hide is not None: out = [t for t in qs[0].out[self.hide:] if t not in (EOS, EOS2)]; return dict(status="completed" if A[0][1] == "stop" else "incomplete", output=[dict(type="reasoning", content=[])] + [dict(type="message", content=[dict(text=decode(out))])] * bool(out), usage=usage)
        if e == "responses": return dict(status="incomplete", output=[dict(content=[dict(logprobs=rows[0])])], usage=usage)
        return dict(choices=[dict(index=i, finish_reason=C[i][1] if qs and qs[i].form else f, logprobs=dict(content=r), **(dict(message=dict(content=C[i][0]) if self.hide is None or self.open_ or qs[i].form or qs[i].stop else dict(content=decode([x for x in qs[i].out[self.hide:] if x not in (EOS, EOS2)]), reasoning="..."), token_ids=[ord(c) + PIECES for c in C[i][0]] + [EOS] if qs[i].form and self.fault != 'the schema is ignored' else qs[i].out) if qs else {})) for i, (r, (_, f)) in enumerate(zip(rows, A))], usage=usage)

    def beam(self, e, b):
        n = b.get("n", 1); ids = b["prompt"] if e == "completions" else self.template(b["messages"], False); q = Request(self.values(e, b), ids, 0, True); q.think = False; beams = [([], 0.0, [])]; allowed = b.get("allowed_token_ids") if self.fault != "beam search ignores allowed_token_ids" else None
        for _ in range(b.get("max_tokens") or b["max_completion_tokens"]):
            C = []
            for out, s, steps in beams:
                q.out = out; x = self.scores(q); lp = x - x.max(); lp = lp - np.log(np.exp(lp).sum()); ok = sorted(allowed or range(V), key=lambda t: -lp[t])[:2 * n]; top = [(int(t), float(lp[t])) for t in ok]; C += [(out + [t], s + y, steps + [(t, y, top)]) for t, y in top]
            beams = sorted(C, key=lambda c: -c[1])[:n]
        return self.answer(e, [(s, "length") for _, _, s in beams])

    def post(self, path, b):
        if path == "/tokenize": return dict(tokens=self.template(b["messages"], b["chat_template_kwargs"]["enable_thinking"]) if "messages" in b else tokens(b["prompt"]) if len(b["prompt"]) < 40 else pieces(b["prompt"]))
        if path == "/detokenize": return dict(prompt="".join(chr(t - PIECES) if t >= PIECES else decode([t]) for t in b["tokens"]) if any(t >= PIECES for t in b["tokens"]) else decode(b["tokens"]))
        with LOCK: r = self.play([(0, path, b)])[0]
        if isinstance(r, Exception): raise r
        return r


SHORT = bool(os.environ.get("SHORT")); short = (lambda x: float(str(np.float32(x)))) if SHORT else (lambda x: x); long_ = (lambda x: float(np.float32(x))) if SHORT else (lambda x: x)      # a front end that writes the score of the returned token short and the same score in the row long
MARKS = os.environ.get("MARKS", ""); LOCK = threading.Lock(); PIECES = 5_000_000; LATER = "the answers after the first lose "; DROPS = "Responses ignores "
BROKEN = [*(LATER + n for n in (*pc.API, "logit_bias", "all values")), "zero counts as left out", "the engine's default counts as left out", "chat forgets min_p", "batch chat forgets presence_penalty", "batch chat: only the first conversation gets the values", "completions swaps presence and frequency", "Responses ignores the server's top_k", "server's temperature ignored when left out", "top_k one too many",
          "bad_words miss the form with a space", "min_tokens ignored in chat", "min_tokens stops 5 early", "logit_bias ignored in batch chat", "logit_bias only at the first token", "allowed_token_ids loses its most likely token", "thinking budget four times too long", "repetition_penalty forgets the prompt", "temperature before the penalties",
          "a reused slot keeps the counts of the answer before", "a moved row takes the top_p and top_k of the row it replaces", "a new request resets the repetition_penalty of the others", "a greedy neighbour switches the temperature off", "the last allowed token is lost", "beam search ignores allowed_token_ids", "the second-best token comes a third as often", "one conversation of a batch chat hardly draws the second-best token"]
NEW = ["the end is allowed one token after min_tokens", "bad_words of two tokens look one token too far back", "stop_token_ids ignored", "stop strings ignored", "the schema is ignored", "stop tokens are let into the grammar", "draft and target share their noise", *(DROPS + n for n in ("top_k", "min_p", "top_p", *pc.PENALTIES, "logit_bias"))]      # found from version 1.4 on


def run(a):
    seed, fault, kind = a; t = time.time(); prompts = [l.strip() for l in open(os.path.join(H, "prompts.txt"), encoding="utf-8") if l.strip()]; defaults = (QWEN, FULL, WIDE)[kind % 3]; conf = kind % 5 != 4; slots = 8 if kind % 4 == 2 else 1000
    s = Fake(seed, defaults, fault, ids=kind % 2 == 0, conf=conf, coarse=kind % 7 < 5, slots=slots, refuse=("min_p", "logit_bias") if kind % 8 == 2 and not fault else (), rounded=bool(os.environ.get("ROUNDED")), marks=MARKS, hide=None if MARKS else 20 if fault in NEW and fault.startswith(DROPS) or kind % 6 == 3 and (not fault or fault in NEW) else None, open_=kind % 12 == 9)
    s.backend = "xgrammar" if fault == "stop tokens are let into the grammar" or kind % 2 else None      # said by the operator in --defaults: without it a stop token beside a schema is only reported
    parts = []; old = VERDICT                                                   # the three evidences of every judged group, to see that they are as rare on right servers as they must be
    pc.verdict = lambda c, groups: (old(c, groups), parts.append(c["parts"]) if "parts" in c else None)[0]
    with tempfile.TemporaryDirectory() as d:
        try: r = pc.check(s, prompts, dict(defaults) if kind % 4 == 1 else None, s.model_files(), d, say=lambda *x: None, room=slots)
        except Exception as e: import traceback; return seed, fault, kind, None, traceback.format_exc()[-600:], time.time() - t, 0, 0
        report = open(d + "/report.md").read(); J = json.load(open(d + "/check.json")); T = J["text"] or dict(tests=[], bad=[]); said = [z["test"] + ": " + z["note"][:100] for z in T["bad"]] + [J["cause"][:260]]; page_ = os.environ.get("PAGES")
        if page_: os.makedirs(page_, exist_ok=True); open(f"{page_}/{seed}.md", "w").write(fault + "\n" + report); json.dump({k: v for k, v in J.items() if k != "requests"}, open(f"{page_}/{seed}.json", "w"))
    G = r["groups"]; wrong = [(pc.text(c)[:110], c["what"][:90]) for c in G if c["state"] == "wrong"]; high = max(c.get("evidence", 0) for c in G if c["group"] != "portions")
    again = sum(len(c.get("rounds", [])) > 1 for c in G); return seed, fault, kind, r["wrong"], (r["first"].split("; ")[-1][:110], wrong[:2], said, high) if fault or r["wrong"] else (high, r["plan"], sum(len(c.get("answers", [])) for c in G), sum(c["R"]["used"] for c in G if "R" in c), len(r["lost"]), again, parts, [(pc.text(c)[:110], c["seen"][:200]) for c in G if any("all in one answer" in x[1] for x in c.get("rounds", []))]), time.time() - t, len(wrong), report.count("\n")


def http():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    for fault in ("", "chat forgets min_p"):
        fake = Fake(3, QWEN, fault); lock = threading.Lock()

        class Door(BaseHTTPRequestHandler):
            def log_message(self, *x): pass
            def reply(self, x, code=200): d = json.dumps(x).encode(); self.send_response(code); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
            def do_GET(self): self.reply({"/v1/models": dict(data=[dict(id="fake", root="/nowhere", owned_by="vllm")]), "/version": dict(version="0.0")}.get(self.path, {}), 200 if self.path in ("/v1/models", "/version") else 404)
            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if isinstance(b.get("prompt"), str) and self.path == "/v1/completions" and not b["prompt"].startswith("Write a very strange"): return self.reply(dict(error="no text prompts"), 400)      # the text tests of pathself.py need seeds, which this server does not have; more.py does not
                with lock: x = fake.post(self.path, b)
                self.reply(x)
        ThreadingHTTPServer.request_queue_size = 512; web = ThreadingHTTPServer(("127.0.0.1", 0), Door); threading.Thread(target=web.serve_forever, daemon=True).start(); d = tempfile.mkdtemp(); json.dump(QWEN, open(d + "/defaults.json", "w"))
        rc = os.system(f"{sys.executable} {H}/pathcheck.py --url http://127.0.0.1:{web.server_port} --defaults {d}/defaults.json --out {d} --processes 8 > {d}/log 2>&1") >> 8; print(f"HTTP, {fault or 'right server'}: exit code {rc}"); print(open(d + "/log").read()[:3000 if fault else 1500]); print(sorted(os.listdir(d)))
        if rc != bool(fault): sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--http"]: http(); sys.exit()
    right, each = (int(x) for x in (sys.argv[1:] + ["200", "2"][len(sys.argv) - 1:])[:2]); first = int(os.environ.get("FIRST", 0)); jobs = [(i, "", i) for i in range(first, first + right)] + [(1000 + i, f, i) for f in (NEW if os.environ.get("ONLY") == "new" else BROKEN + NEW) for i in range(each)]; bad = 0; caught = Counter(); cost = []; R = []; crash = 0
    with Pool(int(os.environ.get("JOBS", os.cpu_count()))) as pool:
        for seed, fault, kind, wrong, info, sec, n, _ in pool.imap_unordered(run, jobs):
            cost.append(sec); crash += wrong is None
            if len(cost) % 25 == 0: print(f"{len(cost)} of {len(jobs)} runs done", flush=True)
            if wrong is None: print("CRASH", seed, fault, kind, info, flush=True)
            elif fault: caught[fault] += wrong; print(f"{'caught' if wrong else 'MISSED'} | {fault} | defaults {('qwen', 'full', 'wide')[kind % 3]}{', 8 slots' if kind % 4 == 2 else ''} | {n} groups | {info}", flush=True)
            elif wrong: bad += 1; print("FALSE ACCUSATION", seed, kind, info, flush=True)
            else: R.append(info); [print("one answer, not again:", seed, x, flush=True) for x in info[7]]
    print(f"\nright server: {bad} accusations in {right} runs; crashes {crash}; highest evidence in any group, by run: {sorted((x[0] for x in R), reverse=True)[:12]} (log10; 1 leads to a second round)")
    if R: print(f"plan: {sorted({x[1] for x in R})} groups; answers a run {min(x[2] for x in R)} to {max(x[2] for x in R)}; rows judged {min(x[3] for x in R)} to {max(x[3] for x in R)}; groups repeated a run: {sum(x[5] for x in R) / len(R):.2f}; groups with tokens that cannot come, all in one answer, and not again: {sum(len(x[7]) for x in R)}")
    P = [e for x in R for e in x[6]]
    for i, n in enumerate(("other values", "places, all answers", "places, one answer")):
        if P: print(f"{n}: {len(P)} groups, mean {np.mean([10 ** e[i] for e in P]):.3f} (at most 1 expected), " + ", ".join(f"above {10 ** k:,}: {sum(e[i] >= k for e in P)} (at most {len(P) / 10 ** k:.0f})" for k in (1, 2, 3)) + f", highest 10^{max(e[i] for e in P):.1f}")
    print(f"seconds a run: {sum(cost) / len(cost):.0f}"); [print(f"{caught[f]} of {each}  {f}") for f in (NEW if os.environ.get("ONLY") == "new" else BROKEN + NEW)]; sys.exit(bool(bad or crash))
