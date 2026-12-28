#!/usr/bin/env python3
"""known.py against the made-up server of test_pathcheck.py: losses that are listed, repaired, partly repaired, lost now and then, and NEW losses on top of listed ones. Needs numpy; no GPU, no server.
usage: test_known.py KIND [runs of each case, default 4] [first seed, default 1]     KIND: rules (a second, no server), clean, repaired, new, all. ONLY: a word in the names of the cases to run.  JOBS: how many at a time.  One line of JSON for each run, then the counts."""
import gzip, json, os, sys, tempfile, time
from collections import Counter, defaultdict
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import known as K, check as c
sys.modules.setdefault("pathcheck", c); sys.modules.setdefault("answercheck", c)
KEEP = "the last allowed token is lost"


def lossy():
    """The made-up server with losses in the form of the list. share: how often a request is hit. A loss may also change a value a little: applied is a number, or {"times": f}."""
    import test_pathcheck as t

    class Lossy(t.Fake):
        def __init__(self, seed, defaults, losses, **k): super().__init__(seed, defaults, **k); self.losses = losses

        def values(self, e, b, j=0, k=0):
            top = c.ENDPOINTS[e]; hot = b.get("temperature", self.defaults.get("temperature", 1)) != 0; full = {**c.API, **self.defaults}
            for x in self.losses:
                if "value" in x and x["value"] != "seed" and e in x["endpoints"] and (x["value"] in b) == (x["when"] == "set") and self.r.random() < x.get("share", 1):
                    n = x["value"]
                    if isinstance(x["applied"], dict): b = {**b, n: (b.get(n, full[n]) - (n == "repetition_penalty")) * x["applied"]["times"] + (n == "repetition_penalty")} if hot or n != "temperature" else b
                    else: b = K.turned(x, b)
            p = super().values(e, b, j, k); p["drop"] = any("condition" in x for x in self.losses) and p["temperature"] and p["min_p"] > 0 and p["top_p"] < 1; return p

        def step(self, active): self.active = active; super().step(active)

        def token(self, q, x, p, greedy):
            self.fault = KEEP if p["drop"] else ""
            if any("mix" in y for y in self.losses) and len(self.active) > 1 and self.r.random() < 0.3:
                o = self.active[int(self.r.integers(len(self.active)))].p["allowed"]
                if o: p = dict(p, allowed=o)
            try: return super().token(q, x, p, greedy)
            finally: self.fault = ""
    return t, Lossy


R = ["responses"]; not_on = lambda n, e=R, when="set": dict(name=f"{n} {when} at {', '.join(e)}", value=n, endpoints=e, when=when, applied="not applied")
APART = [not_on(n) for n in ("top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "logit_bias")]; RESP = [dict(x, report="one") for x in APART]; TOKEN = dict(name="the lost token", condition=["min_p", "top_p"], takes="tokens away"); MIX = dict(name="the list of another request", mix="allowed_token_ids")
BOTH = ["completions", "chat", "batch"]; DEFAULTS = [dict(not_on("temperature", ["chat"], "left out"), report="two"), dict(not_on("top_p", ["chat"], "left out"), report="two"), not_on("logit_bias", BOTH)]; FIXED = [dict(name="top_k is 30", value="top_k", endpoints=["completions"], when="set", applied=30), not_on("allowed_token_ids", ["chat", "batch"])]
LISTS = dict(responses=RESP, apart=APART, token=[TOKEN], defaults=DEFAULTS, fixed=FIXED, mix=[MIX], everything=RESP + [TOKEN] + DEFAULTS)
new = lambda n, e, when, applied, **k: dict(name="new", value=n, endpoints=e, when=when, applied=applied, **k)
EVERY = [*c.ENDPOINTS]
NEW = [("top_p not applied at Responses", new("top_p", R, "set", "not applied")), ("top_k not applied at completions", new("top_k", ["completions"], "set", "not applied")), ("default of top_k lost at chat", new("top_k", ["chat"], "left out", "not applied")), ("default of temperature lost at Responses", new("temperature", R, "left out", "not applied")), ("min_tokens not applied at chat", new("min_tokens", ["chat"], "set", "not applied")), ("frequency_penalty not applied at chat", new("frequency_penalty", ["chat"], "set", "not applied"))]
NEW += [(f"temperature x {f} everywhere", new("temperature", EVERY, "set", dict(times=f))) for f in (1.02, 1.05, 1.1, 1.2, 1.5)] + [(f"temperature x {f} at Responses", new("temperature", R, "set", dict(times=f))) for f in (1.05, 1.1, 1.2, 1.5, 2.0)] + [(f"top_p x {f} at Responses", new("top_p", R, "set", dict(times=f))) for f in (0.98, 0.95, 0.9, 0.8, 0.6)] + [(f"presence_penalty x {f} at chat", new("presence_penalty", ["chat"], "set", dict(times=f))) for f in (0.9, 0.8, 0.5)] + [(f"min_p x {f} everywhere", new("min_p", EVERY, "set", dict(times=f))) for f in (0.9, 0.7, 0.5, 0.2)]


def one(a):
    """One run of check.py against the made-up server, saved, and judged again with a list."""
    kind, case, seed, losses, L, more = a; t0 = time.time(); t, Lossy = lossy(); prompts = [l.strip() for l in open(os.path.join(H, "prompts.txt"), encoding="utf-8") if l.strip()]; k = (seed - 1) * 37 % len(prompts); prompts = prompts[k:] + prompts[:k]
    try:
        s = Lossy(seed, (t.QWEN, t.FULL, t.WIDE)[seed % 3], losses, ids=seed % 2 == 0, coarse=seed % 7 < 5)
        with tempfile.TemporaryDirectory() as d:
            c.check(s, prompts, None, s.model_files(), d, say=lambda *x: None, seed=seed); r, A = K.load(d, None)
        ask = c.Asker(s, prompts); A = K.with_prompts(A, ask); known = dict(ends=(t.EOS, t.EOS2), all_ends=True, vocabulary=t.V, think=(t.THINK, t.UNTHINK)); out = []
        if os.environ.get("SHOW"): out.append(dict(kind=kind, case=case, list="show", seed=seed, crash="shown", red=[(g["group"], g["text"], g["was"], g["state"], g["laws"], g["seen"], g["what"]) for g in K.judge_again(r, A, K.read_list(dict(losses=L)), ask, known)["groups"] if g["was"] == "wrong"]))
        for name, some in [("", L), *more]:
            x = K.judge_again(r, A, K.read_list(dict(losses=some)), ask, known); tested = [g for g in x["groups"] if g["state"] != "not tested"]
            out.append(dict(kind=kind, case=case, list=name, seed=seed, check=r["wrong"], check_groups=x["check"]["groups"], red=x["red"], code=x["code"], groups=len(tested), red_groups=sum(g["state"] == "wrong" for g in tested), left_out=sum(g["state"] == "left out" for g in tested), can_hide=sum(bool(g["touched"]) and g["laws"] == 1 for g in tested), laws=max(g["laws"] for g in tested), open=sum(bool(g.get("open")) for g in tested), replay=sum("replay" in g for g in tested), names=dict(x["names"].most_common(4)), states={e["name"]: e["state"] for e in x["entries"]}, example=next((f"{g['text']}: {g['what']} ({g['seen']})"[:250] for g in tested if g["state"] == "wrong"), ""), seconds=round(time.time() - t0)))
        return out
    except Exception: import traceback; return [dict(kind=kind, case=case, list="", seed=seed, crash=traceback.format_exc()[-900:])]


def cases(kind):
    """(kind, case, losses of the server, list, other lists for the same answers)."""
    if kind == "clean": return [(kind, f"list {n}, as listed", L, L, [("empty", []), *((f"without {x['name']}", [y for y in L if y is not x]) for x in (L if n in ("responses", "defaults", "token") else []))]) for n, L in LISTS.items()] + [(kind, "no loss, empty list", [], [], [])]
    if kind == "repaired": return [(kind, f"list {n}, all repaired", [], L, []) for n, L in LISTS.items()] + [(kind, "list apart, top_k and logit_bias repaired", [x for x in APART if x["value"] not in ("top_k", "logit_bias")], APART, []), (kind, "list apart, every loss hits half of the requests", [dict(x, share=0.5) for x in APART], APART, []), (kind, "list responses, every loss hits half of the requests", [dict(x, share=0.5) for x in RESP], RESP, []), (kind, "list defaults, every loss hits half of the requests", [dict(x, share=0.5) for x in DEFAULTS], DEFAULTS, [])]
    return [(kind, f"{name}, on top of list everything", LISTS["everything"] + [x], LISTS["everything"], []) for name, x in NEW] + [(kind, f"{name}, alone", [x], [], []) for name, x in NEW]


def rules():
    """The laws, the text and the list itself, without a server."""
    P = dict(allowed_token_ids=[1, 2, 3, 4], bad_words_tokens=[], logit_bias={"5": -100}); D = dict(c.API, temperature=0.6, top_p=0.95, top_k=20); ok = []; say = lambda what, x: (ok.append(bool(x)), print("ok " if x else "BAD", what))
    n = lambda e, sent, L: len(K.laws(e, sent, L, D, P, {})); say("a value lost at another endpoint gives no second law", n("chat", dict(top_k=4), RESP) == 1); say("lost at this one: two laws", n("responses", dict(top_k=4), RESP) == 2); say("a value sent equal to the default: one law", n("responses", dict(top_k=20), RESP) == 1); say("greedy: a lost filter changes nothing", n("responses", dict(temperature=0, top_k=4), RESP) == 1); say("two losses: four laws; two if they have one cause", n("responses", dict(top_k=4, min_p=0.1), APART) == 4 and n("responses", dict(top_k=4, min_p=0.1), RESP) == 2)
    say("a lost default holds the engine's own", K.laws("chat", {}, DEFAULTS, D, P, {})[-1][1]["temperature"] == 1 and K.laws("chat", {}, DEFAULTS, D, P, {})[-1][1]["top_p"] == 1)
    X = lambda e, s: K.laws(e, s, [TOKEN], D, P, {}); say("a defect hits only when all its values are on", K.struck([TOKEN], "chat", X("chat", dict(min_p=0.1))) == [0] and not K.struck([TOKEN], "chat", X("chat", dict(min_p=0.1, top_p=1.0))) and not K.struck([TOKEN], "chat", X("chat", dict(min_p=0.1, temperature=0))))
    B = lambda L, test, family="version 1": K.breaks(L, D, dict(test=test, family=family), {}, P); seed = [not_on("seed")]
    say("a lost seed breaks sampled answers against chat", B(seed, "responses against chat, top_p written out") == [0]); say("but not left out against written out at one endpoint", not B(seed, "responses, top_p left out")); say("a lost top_k breaks what sends another one", B(APART, "responses against chat, top_p written out") == [0]); say("but not what sends the default", not B(RESP, "responses against chat, top_k written out"))
    say("a lost default breaks left out against written out there", B(DEFAULTS, "chat, top_p left out") == [1] and B(DEFAULTS, "all endpoints, top_p left out") == [1] and not B(DEFAULTS, "completions, top_p left out")); say("a lost bias breaks the boards", B(DEFAULTS, "logit_bias of 99 decides a greedy answer", "chances") == [2] and B(DEFAULTS, "chances, board top_p: as written", "chances") == [2] and not B(DEFAULTS, "a tiny min_p, ordinary text: top_p", "pairs"))
    say("the lost token breaks a tiny min_p beside top_p, not one beside top_k", B([TOKEN], "a tiny min_p, ordinary text: top_p", "pairs") == [0] and not B([TOKEN], "a tiny min_p, ordinary text: top_k", "pairs") and B([TOKEN], "a tiny min_p, ordinary text: all together", "pairs") == [0] and not B([TOKEN], "chances, board top_k: as written", "chances") and B([TOKEN], "chances, board all three: as written", "chances") == [0]); say("a comparison nobody knows is broken by anything", B([TOKEN], "something new", "pairs") == [0])
    for bad in ([dict(name="a")], [dict(name="a", value="top_k", endpoints=R, when="set")], [dict(name="a", value="top_q", endpoints=R, when="set", applied="not applied")], [dict(name="a", value="min_tokens", endpoints=R, when="left out", applied="not applied")], [RESP[0], dict(RESP[0], name="b", applied=3)], [dict(RESP[0], note="x")], [dict(name="a", mix="logit_bias")]):
        try: K.read_list(dict(losses=bad)); say(f"refused: {bad}", False)
        except ValueError as x: say(f"refused: {x}", True)
    for f in sorted(os.listdir(os.path.join(H, "known-lists"))): K.read_list(json.load(open(os.path.join(H, "known-lists", f)))); say(f"read: {f}", True)
    return not all(ok)


if __name__ == "__main__":
    kind = sys.argv[1]; each, first = (int(x) for x in (sys.argv[2:] + ["4", "1"][len(sys.argv) - 2:])[:2])
    if kind == "rules": sys.exit(rules())
    jobs = [(k, case, seed, losses, L, more) for seed in range(first, first + each) for k in (("clean", "repaired", "new") if kind == "all" else (kind,)) for k, case, losses, L, more in cases(k) if os.environ.get("ONLY", "") in case]; T = defaultdict(list); crash = 0
    with Pool(int(os.environ.get("JOBS", os.cpu_count()))) as pool:
        for out in pool.imap_unordered(one, jobs):
            for x in out: print(json.dumps(x), flush=True); crash += "crash" in x; T[x["kind"], x["case"], x["list"]].append(x)
    print()
    for (k, case, name), X in sorted(T.items()): X = [x for x in X if "crash" not in x]; print(f"{k} | {case}{' | list ' + name if name else ''} | red {sum(x['red'] for x in X)} of {len(X)} | check.py wrong {sum(x['check'] for x in X)} | out of date {sum(x['code'] == 3 for x in X)} | red groups {sum(x['red_groups'] for x in X)}, left out {sum(x['left_out'] for x in X)} of {sum(x['groups'] for x in X)} | replay differs {sum(x['replay'] for x in X)} | {dict(Counter(n for x in X for n in x['names']).most_common(4))}")
    print(f"crashes: {crash}"); sys.exit(bool(crash))
