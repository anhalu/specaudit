#!/usr/bin/env python3
"""cause.py against the made-up server of test_pathcheck.py; needs numpy, no GPU. test_cause.py [runs of each fault, default 2] [first seed]; NAMES: only these faults, separated by semicolons; ONLY=1: without the right server"""
import os, sys, tempfile, time
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import check as K, types
sys.modules.setdefault("pathcheck", K)
import test_check as TC


def load():
    d = tempfile.mkdtemp(); TC.shim(d); sys.path.insert(0, d); sys.modules.pop("pathcheck", None); import test_pathcheck as T; return T


SIX = ("top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "logit_bias")
# name: (what the server does, defaults, the causes that may be named, those that must be named)
CASES = {"Responses loses six values": (dict(temperature=1.0, top_p=0.95, top_k=20), set(SIX), {"min_p"}),
         "min_p with top_p loses the last token": (dict(temperature=1.0, top_p=0.95, top_k=20), {"min_p"}, {"min_p"}),
         "three losses": (dict(temperature=0.6, top_p=0.95, top_k=20, frequency_penalty=0.2), {"frequency_penalty", "logit_bias", "allowed_token_ids"}, {"frequency_penalty", "logit_bias"}),
         "two defaults lost at chat": (dict(temperature=0.6, top_p=0.95, repetition_penalty=1.05), {"temperature", "top_p"}, {"temperature"}),
         "chat forgets min_p": (dict(temperature=0.7, top_p=0.8, top_k=20), {"min_p"}, {"min_p"}),
         "min_tokens ignored in chat": (dict(temperature=0.7, top_p=0.8, top_k=20), {"min_tokens"}, {"min_tokens"}),
         "completions swaps presence and frequency": (dict(temperature=0.7, top_p=0.8, top_k=20), {"presence_penalty", "frequency_penalty"}, {"presence_penalty"}),
         "the answers after the first lose top_p": (dict(temperature=0.7, top_k=20), {"top_p"}, {"top_p"}),
         "server's temperature ignored when left out": (dict(temperature=0.6, top_p=0.95, top_k=20), {"temperature"}, {"temperature"}),
         "a new request resets the repetition_penalty of the others": (dict(temperature=0.7, top_p=0.8, top_k=20), {"repetition_penalty"}, set()),
         "top_k one too many": (dict(temperature=0.7, top_p=0.8, top_k=20), {"top_k"}, {"top_k"}),
         "": (dict(temperature=0.7, top_p=0.8, top_k=20), set(), set())}


def run(a):
    name, seed = a; T = load(); import check as C, cause; D, may, must = CASES[name]; D = {**C.API, **D}

    class Server(T.Fake):
        def values(self, e, b, j=0, k=0):
            if name == "Responses loses six values" and e == "responses": b = {n: v for n, v in b.items() if n not in SIX}
            if name == "three losses" and e in ("chat", "completions"): b = {n: v for n, v in b.items() if n != "logit_bias"}; b.setdefault("frequency_penalty", 0.0)
            if name == "two defaults lost at chat" and e == "chat": b = {"temperature": 1.0, "top_p": 1.0, **b}
            return super().values(e, b, j, k)

        def token(self, q, x, p, beside):
            if name.startswith("min_p with"): self.fault = "the last allowed token is lost" if p["min_p"] and p["top_p"] < 1 else ""
            if name == "three losses":
                if p["allowed"]: self.list = p["allowed"], id(q)
                elif getattr(self, "list", None) and any(o.p["allowed"] for o in self.live): p = dict(p, allowed=self.list[0])      # the list of a neighbour reaches the others
            return super().token(q, x, p, beside)

        def step(self, active): self.live = list(active); super().step(active)
    t = time.time(); s = Server(seed, D, name if name in T.BROKEN else ""); P = [l.strip() for l in open(H + "/prompts.txt", encoding="utf-8") if l.strip()]; d = tempfile.mkdtemp(); no = lambda *x: None
    try:
        C.check(s, P, dict(D), s.model_files(), d, say=no, room=64, seed=seed); import json; J = json.load(open(d + "/check.json")); mid = time.time()
        if name == "three losses": W = sorted((g for g in J["groups"] if g["state"] == "wrong"), key=lambda g: g["endpoint"] != "responses"); J["groups"] = [g for g in J["groups"] if g["state"] != "wrong"] + W[:24]      # about 70 are accused; all of them take four minutes. Those at Responses first: there a wrong cause was named once
        r = cause.causes(s, P[185:] + P[:185], J, d, say=no, room=64, seed=seed + 500)
    except Exception: import traceback; return name, seed, None, traceback.format_exc()[-1500:], 0, 0
    got = {c["value"] for c in r["causes"]}; return name, seed, "WRONG CAUSE" if got - may else "missed" if must - got else "good", r["text"], mid - t, time.time() - mid


if __name__ == "__main__":
    each, first = (int(x) for x in (sys.argv[1:] + ["2", "1"][len(sys.argv) - 1:])[:2]); jobs = [(n, first + i) for i in range(each) for n in (os.environ["NAMES"].split(";") if os.environ.get("NAMES") else CASES) if n or not os.environ.get("ONLY")]; N = {}
    with Pool(int(os.environ.get("JOBS", os.cpu_count()))) as pool:
        for name, seed, state, text, a, b in pool.imap_unordered(run, jobs): N[name, state] = N.get((name, state), 0) + 1; print(f"=== {state or 'CRASH'} | {name or 'right server'} | seed {seed} | check {a:.0f} s, cause {b:.0f} s\n{text}\n", flush=True)
    print(N); sys.exit(any(s in (None, "WRONG CAUSE") for _, s in N))
