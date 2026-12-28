#!/usr/bin/env python3
"""The text part of saved runs of kit/check.py, as the check.py of --kit would end it, without a server. For version 1.1 against the frozen program: the tests themselves are the same code (pathself.py, pathself2.py),
so the saved tests are taken as they are, and what is new is applied to them: boards are "not judged" when the saved greedy questions that measured them contradict each other (held() of check.py, first rule), or when the
first rows of repeated prompts moved (drift()). The third rule of held() asks the server again and cannot be read from saved answers. The saved answers of the text are also judged again from text.json.gz, to see that the
saved tests are what the code gives. Responses against chat: the prompt tokens both report for the same words, from the saved exchanges.
usage: text_again.py --kit <folder with check.py> --out <file.json> [--processes N] <run folder>..."""
import argparse, copy, gzip, json, os, sys
from concurrent.futures import ProcessPoolExecutor
a = argparse.ArgumentParser(); a.add_argument("--kit", required=True); a.add_argument("--out", required=True); a.add_argument("--processes", type=int, default=4); a.add_argument("folders", nargs="+"); a = a.parse_args(); sys.path.insert(0, a.kit)
import check as c, pathself2 as P
PROMPTS = [l.strip() for l in open(os.path.join(a.kit, "prompts.txt"), encoding="utf-8") if l.strip()]


def short(T): return dict(state=T["state"], tests=len(T.get("tests", [])), bad=sorted(z["test"] for z in T.get("bad", [])), lists=sum(bool(k) for *_, k in T.get("lists", [])), why=T.get("why", ""))


def one(d):
    d = d.rstrip("/"); r = json.load(open(d + "/check.json")); T = r.get("text"); out = dict(folder=d, model=os.path.basename(str(r.get("model"))), version=r.get("version"), saved=dict(wrong=r.get("wrong"), judged=r.get("judged"), evidence=r.get("evidence")))
    if not T or "tests" not in T: return dict(out, old=T and dict(state=T.get("state"), why=T.get("why", "")), new=T and dict(state=T.get("state"), why=T.get("why", "")), note="no text tests saved")
    held = ""; same = None; pairs = differ = 0
    try: k = json.load(gzip.open(d + "/text.json.gz", "rt"))
    except Exception: k = None
    if k and "lines" in k:
        scores = {}; mine = lambda b: b.get("endpoint", "completions") == "completions" and len(b.get("allowed_token_ids") or ()) == 2 and b.get("max_tokens") == 1 and b.get("temperature") == 0 and "prompt" in b      # as post() in ask_text() of check.py
        for p, b, x in k.get("exchanges", []):
            if p == "/v1/completions" and mine(b) and "choices" in x and not isinstance(b["prompt"], str): scores.setdefault((tuple(b["prompt"]), *b["allowed_token_ids"]), []).append(x["choices"][0].get("token_ids"))
        many = P.Line.many

        def kept(self, bodies, room=None):
            bodies = list(bodies); y = many(self, bodies, room)
            for b, o in zip(bodies, self.log[-1]):
                if not isinstance(o, str) and mine(b): scores.setdefault((tuple(b["prompt"]), *b["allowed_token_ids"]), []).append(o[0])
            return y
        P.Line.many = kept; s = k["seed"]; n = (s - 1) * 37 % len(PROMPTS)
        try: x, _ = P.check(None, k["model"], PROMPTS[n:] + PROMPTS[:n], k["defaults"], tokens=k["tokens"], room=k["room"], seed=s, saved=k); same = sorted((z["test"], z["family"], z["p"]) for z in x["tests"]) == sorted((z["test"], z["family"], z["p"]) for z in T["tests"])
        except Exception as e: same = f"{type(e).__name__}: {str(e)[:100]}"
        finally: P.Line.many = many
        X = [v[-2:] for v in scores.values() if len(v) >= P.STEPS + 2]; bad = sum(x == y for x, y in X); held = f"{bad} of {len(X)} were not where they had just been measured" if bad else ""; out["questions"] = len(X)
        C = {}; R = {}
        for p, b, x in k.get("exchanges", []):
            u = x.get("usage") if isinstance(x, dict) else None
            if not u: continue
            if p == "/v1/chat/completions" and isinstance(b.get("messages"), list) and b["messages"] and isinstance(b["messages"][0], dict): C[b["messages"][0]["content"]] = u.get("prompt_tokens")
            if p == "/v1/responses" and isinstance(b.get("input"), str): R[b["input"]] = u.get("input_tokens")
        pairs = len(set(C) & set(R)); differ = sum(C[w] != R[w] for w in set(C) & set(R))
    drift = ""
    if hasattr(c, "drift") and os.path.exists(d + "/answers.json.gz"):
        I = {g["group"]: g for g in r["groups"]}; G = {}
        for x in json.load(gzip.open(d + "/answers.json.gz", "rt")):
            g = I[x["group"]]; n, _, j = x["id"][5:].partition("_"); G.setdefault(x["group"], dict(endpoint=g["endpoint"], value=g["value"], answers=[]))["answers"].append(dict(steps=x["steps"], prompt=[(int(n) * 7 + int(j or 0)) % len(PROMPTS)]))
        drift = c.drift(list(G.values()))
    new = copy.deepcopy(T)
    if hasattr(c, "emptied") and k:                                             # version 1.2: endpoints with mostly empty answers
        came = {}
        for p, b, x in k.get("exchanges", []): e, X = c.nearly_empty(p, b, x); came.setdefault(e, []).extend(X)
        c.emptied(new, came); out["empty"] = {e: [sum(X), len(X)] for e, X in came.items() if X}
    if hasattr(c, "moving"):
        if k and "lines" in k: c.moving(new, held)
        c.moving(new, drift)
    gone = [z for z in T["tests"] if z["test"] not in {y["test"] for y in new["tests"]}]
    return dict(out, old=short(T), new=short(new), held=held, drift=drift, replay_same=same, removed=len(gone), removed_bad=sorted(z["test"] for z in gone if z in T["bad"]), responses=dict(same_words=pairs, other_prompt_tokens=differ), bad_responses=sorted(z["test"] for z in new["bad"] if z["test"].startswith("responses against chat")), left_on_board=sum(c.on_board(z) for z in new["tests"]) if hasattr(c, "on_board") else None)


if __name__ == "__main__":
    with ProcessPoolExecutor(a.processes) as pool: O = list(pool.map(one, a.folders))
    json.dump(O, open(a.out, "w")); print(f"{len(O)} folders; text state changed in {sum(x['old'] != x['new'] for x in O)}; saved tests not reproduced in {sum(x.get('replay_same') not in (True, None) for x in O)}")
