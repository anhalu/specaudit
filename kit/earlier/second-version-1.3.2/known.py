#!/usr/bin/env python3
"""Judges the saved answers of one run of check.py again, with a list of losses that the operator already knows and that wait for a repair. Red is only what the list does not explain. Nothing is sent to a server; check.py is used as it is.
usage: known.py RUN_FOLDER --list known.json --tokenizer FOLDER [--model FOLDER] [--chat-encoding FILE] [--out FOLDER]
exit code: 0 nothing beyond the list, 1 something the list does not explain, 2 not judged, 3 like 0, but a listed loss is no longer seen, so the list is out of date

THE LIST is written before the run: {"losses": [entry, ...]}. Three kinds of entries, each with "name", and if wanted "why" (words for the page) and "report": entries with the same report have one cause, so they are lost together and repaired together:
  a value    {"value": "top_k", "endpoints": ["responses"], "when": "set" or "left out", "applied": "not applied" or a number}
             "set": the request sends the value and the server applies another one ("not applied": its own default; a list is ignored). "left out": the server should apply its default ("not applied": the engine's own default holds).
             The value "seed" (set, not applied) is no part of the rows; only comparisons of the text look at it.
  a defect   {"condition": ["min_p", "top_p"], "endpoints": [...], "takes": "tokens away"}: no value explains it; it hits sampled requests for which all these values are switched on. With "takes", a token that cannot come still accuses.
  a mixture  {"mix": "allowed_token_ids"}: a request may get the list of another request that runs beside it.
RULE FOR THE ROWS. The list gives each group of requests its laws: what was asked, and the same with any part of the listed losses that touches it lost (losses of one report only together). A group is red if every one of them is contradicted, each at the bar of check.py.
So a group that is repaired, lost as listed, or partly repaired is not red; anything else is, also a value that is lost only now and then. A group that a defect or a mixture can touch, and that contradicts all laws, is left out and listed; it is still
red if tokens came in two answers that cannot come under any law and any list of the plan. THE TEXT: a comparison is left out if the list breaks what it compares. THE DRAWS: groups with more than one law are left out."""
import argparse, gzip, hashlib, json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check as c
PROGRAM = "62ec268a176d29cb9934f296c556012acf7864f47b0c39cde511aac3cc4ea222"      # check.py 1.3.2
OWN = dict(allowed_token_ids="allowed", bad_words="bad", logit_bias="bias", min_tokens="min_tokens", thinking_token_budget="budget"); MOST = 10


# ---------------------------------------------------------------- the list

def read_list(x):
    """The entries, checked: a list that is not understood is refused, never guessed."""
    L = [dict(e) for e in x["losses"]]; names = [e.get("name") for e in L]; fields = dict(value={"value", "endpoints", "when", "applied"}, condition={"condition", "endpoints", "takes"}, mix={"mix"})
    if None in names or len(set(names)) < len(names): raise ValueError("every entry needs a name of its own")
    for e in L:
        kind = [k for k in fields if k in e]
        if len(kind) != 1 or set(e) - fields[kind[0]] - {"name", "why", "report"}: raise ValueError(f"{e['name']}: give one of value, condition, mix, and only their fields")
        if set(e.get("endpoints", ())) - set(c.ENDPOINTS): raise ValueError(f"{e['name']}: unknown endpoint")
        if kind == ["value"]:
            number = isinstance(e.get("applied"), (int, float)) and not isinstance(e["applied"], bool)
            if e["value"] not in (*c.API, *c.LISTS, "seed") or not e.get("endpoints") or e.get("when") not in ("set", "left out") or not (e.get("applied") == "not applied" or number and e["value"] not in ("allowed_token_ids", "bad_words", "logit_bias", "seed")): raise ValueError(f"{e['name']}: value, endpoints, when (set, left out) and applied (not applied, or a number) are needed")
            if e["when"] == "left out" and e["value"] not in c.API: raise ValueError(f"{e['name']}: only sampling values have a default to lose")
        if kind == ["condition"] and (not e["condition"] or set(e["condition"]) - {*c.API, *c.LISTS} or e.get("takes", "tokens away") != "tokens away"): raise ValueError(f"{e['name']}: the condition names sampling values; takes is \"tokens away\" or left out")
        if kind == ["mix"] and e["mix"] != "allowed_token_ids": raise ValueError(f"{e['name']}: only allowed_token_ids can be given as mixed")
    pairs = Counter((e["value"], p, e["when"]) for e in L if "value" in e for p in e["endpoints"])
    if pairs and max(pairs.values()) > 1: raise ValueError(f"two entries for the same value, endpoint and case: {max(pairs, key=pairs.get)}")
    return L


def unit(L, i): return L[i].get("report") or i


def hits(e, endpoint, sent): return "value" in e and endpoint in e["endpoints"] and (e["value"] in sent) == (e["when"] == "set")


def turned(e, sent):
    """The request that a right server would answer in the same way."""
    n = e["value"]
    if e["applied"] != "not applied": return {**sent, n: e["applied"]}
    if e["when"] == "left out": return {**sent, n: -1 if n == "top_k" else c.API[n]}
    return {k: v for k, v in sent.items() if k != n}


def key(p): return json.dumps([[p[n] for n in c.API], None if p["allowed"] is None else sorted(p["allowed"]), p["bad"], sorted(p["bias"].items()), p["min_tokens"], p["budget"]], default=str)


def laws(endpoint, sent, L, D, picks, known):
    """[(sent, law, sets of listed losses that give it)], what was asked first."""
    mine = [i for i, e in enumerate(L) if hits(e, endpoint, sent) and e["value"] != "seed"]; X = {}
    units = list(dict.fromkeys(unit(L, i) for i in mine))
    if len(units) > MOST: raise ValueError(f"more than {MOST} listed losses touch one request; give those with one cause the same report")
    for k in range(len(units) + 1):
        for u in combinations(units, k):
            some = [i for i in mine if unit(L, i) in u]
            s = sent
            for i in some: s = turned(L[i], s)
            p = c.holds(s, D, picks, known); X.setdefault(key(p), (s, p, []))[2].append(frozenset(some))
    return list(X.values())


def on(p, n): return p[OWN[n]] != c.NOTHING[OWN[n]] if n in OWN else p[n] != c.API[n]


def struck(L, endpoint, X):
    """The defects without a value that can hit a request with these laws."""
    return [i for i, e in enumerate(L) if "condition" in e and endpoint in e.get("endpoints", c.ENDPOINTS) and any(p["temperature"] and all(on(p, n) for n in e["condition"]) for _, p, _ in X)]


# ---------------------------------------------------------------- the rows

class Saved:
    """Stands for the server: gives the saved answers of the next round."""
    room = 10 ** 6; turn = 0; extra = ()

    def __init__(self, ask, answers): self.ask = ask; self.answers = answers; self.round = 1

    def names(self, ids): return self.ask.names(ids)

    def rounds(self, near, cells, beside):
        for g in cells:
            self.round += 1; x = self.answers.get(self.round)
            if x: g["answers"] = [dict(a, prompt=list(a["prompt"])) for a in x]
            else: g["refused"] = "no saved answers for this round"


def under(g, sent, A, size, beside, D, picks, known, ask, run, groups):
    """One group against one law, with the saved rounds, exactly as check.py does it: "right", "wrong", or "open" (suspicious, and not asked again then)."""
    p = c.holds(sent, D, picks, known); others = [f["p"] for f in beside]; x = {k: g[k] for k in ("endpoint", "who", "value", "near", "sent", "group")}; x.update(sent=sent, p=p, mode="sampled" if p["temperature"] else "greedy", length=0, n=len(A[1]), answers=[dict(a, prompt=list(a["prompt"])) for a in A[1]])
    c.judge(x, D, others, ask, size, run)
    if x["not"]: return dict(x, state="not tested", seen=x["not"], what="")
    x["state"], x["seen"], x["what"], x["example"] = c.verdict(x, groups); x["rounds"] = [(x["state"], x["seen"], x["what"])]
    rest = [dict(group="", state="", value="use_beam_search", rounds=[])] * (groups - 1); c.repeat(Saved(ask, A), [x, *rest], beside, D, picks, known, others, size, run)
    if x["state"] == "right" and any("no saved answers" in y[1] for y in x["rounds"]): x["state"] = "open"
    return x


def impossible(g, X, lists, A, size, D, picks, known, ask, run):
    """Tokens that cannot come under any of these laws, with any of these lists: [(answer, step, token)]."""
    left = None; why = {}
    if len(lists) > 1 and any(isinstance(y["steps"][0][0], str) for B in A.values() for y in B if y["steps"]): return []      # Responses names tokens by their text: whether one is in a list cannot be told
    for sent, _, _ in X:
        for allowed in lists:
            s = sent if allowed is None else {k: v for k, v in sent.items() if k != "allowed_token_ids"} | ({"allowed_token_ids": allowed} if allowed else {}); p = c.holds(s, D, picks, known); found = {}
            for turn, answers in A.items():
                x = dict(endpoint=g["endpoint"], who=g["who"], value=g["value"], sent=s, p=p, U=[], mode="sampled" if p["temperature"] else "greedy", answers=[dict(a, prompt=list(a["prompt"])) for a in answers]); c.judge(x, D, [], ask, size, run)
                if not x["not"]: found.update({(turn, b["id"], b["step"]): b for b in x["R"]["bad"]})
            left = set(found) if left is None else left & set(found); why = {**found, **why}      # in the words of the first law, what was asked
            if not left: return []
    return [why[k] for k in sorted(left)]


def rows(r, answers, L, ask, known, run):
    """Every group of the run: check.py's state, and what the list makes of it."""
    D = r["defaults"]; picks = r["picks"]; size = r["scale"]; info = {g["group"]: g for g in r["groups"]}; mixes = [i for i, e in enumerate(L) if "mix" in e]; out = []; N = len(r["groups"])
    beside = [dict(f, group=f"n{i}") for i, f in enumerate(c.neighbours(picks, D, known)) if any(g.startswith(f"n{i}-") for g in info)] if picks else []; lists = [None, (), picks["allowed_token_ids"], picks["allowed_token_ids"][::2], picks["allowed_token_ids"][::4]] if mixes else [None]
    for g in r["groups"]:
        o = dict(group=g["group"], endpoint=g["endpoint"], who=g["who"], value=g["value"], text=g["text"], was=g["state"], state=g["state"], seen=g["seen"], what=g["what"], laws=1, touched=[], excuse=[], fits=[], against=[], free=not any(n in g["sent"] for n in c.LISTS)); out.append(o)
        if g["state"] == "not tested": continue
        if g["value"] == "use_beam_search":
            o["touched"] = [i for i, e in enumerate(L) if hits(e, g["endpoint"], g["sent"]) and e["value"] == "allowed_token_ids"] + mixes * ("allowed_token_ids" in g["sent"])
            if o["touched"] and g["state"] == "wrong": o.update(state="left out", excuse=o["touched"])
            continue
        X = laws(g["endpoint"], g["sent"], L, D, picks, known); o["laws"] = len(X); o["excuse"] = struck(L, g["endpoint"], X) + (mixes if g["near"] != "alone" else []); o["touched"] = sorted({i for _, _, S in X[1:] for s in S for i in s if s not in X[0][2]} | set(o["excuse"]))
        if len(X) == 1 and not (o["excuse"] and g["state"] == "wrong"): o["excuse"] = []; continue      # only one law, and no defect to excuse: the verdict of check.py
        A = answers[g["group"]]; Y = [under(g, s, A, size, beside, D, picks, known, ask, run, N) for s, _, _ in X] if len(X) > 1 else [dict(state="wrong", seen=g["seen"], what=g["what"])]
        if Y[0]["state"] not in (g["state"], "open"): o["replay"] = f"{Y[0]['state']} from the saved answers, {g['state']} in the run"
        Y[0]["state"] = g["state"]; good = [j for j, y in enumerate(Y) if y["state"] != "wrong"]; sure = [j for j in good if Y[j]["state"] == "right"]; o["open"] = bool(good) and not sure
        for i in {i for _, _, S in X[1:] for s in S for i in s}:                # does this loss show? Compare the laws that need it with those that do without it
            need = [j for j, (_, _, S) in enumerate(X) if all(i in s for s in S)]; free = [j for j, (_, _, S) in enumerate(X) if not any(i in s for s in S)]
            if set(need) & set(sure) and not set(free) & set(good): o["fits"].append(i)
            if set(free) & set(sure) and need and not set(need) & set(good): o["against"].append(i)
        if good: o.update(state="right", excuse=[]); continue
        full = max(range(len(X)), key=lambda j: max(map(len, X[j][2]))); o.update(state="wrong", seen=Y[full]["seen"], what=Y[full]["what"])      # described against the law with all listed losses
        if o["excuse"]:
            whole = any("condition" in L[i] and "takes" not in L[i] for i in o["excuse"]); bad = [] if whole else impossible(g, X, lists if set(o["excuse"]) & set(mixes) else [None], A, size, D, picks, known, ask, run)
            if len({b["id"] for b in bad}) >= 2: name = c.named(bad); o.update(seen=f"{len(bad)} tokens in {len({b['id'] for b in bad})} answers cannot come under any law of the list; the first: {bad[0]['why']}", what=name or o["what"], excuse=[])
            else: o["state"] = "left out"
    return out


def draws(r, answers, G, ask, known, run):
    """The third reading without the groups that have more than one law or can be hit by a defect."""
    gone = {o["group"] for o in G if o["touched"]}; free = lambda g: g["mode"] == "sampled" and g["state"] != "not tested" and g["value"] != "use_beam_search" and g["group"] in answers and not any(n in g["sent"] for n in c.LISTS)
    if not any(free(g) for g in r["groups"] if g["group"] in gone) or not r["draws"]["tokens"]: return r["draws"]
    D = r["defaults"]; C = []
    for g in r["groups"]:
        if not free(g) or g["group"] in gone: continue
        x = dict(endpoint=g["endpoint"], who=g["who"], value=g["value"], sent=g["sent"], p=c.holds(g["sent"], D, r["picks"], known), U=[], mode="sampled", answers=[dict(a, prompt=list(a["prompt"])) for a in answers[g["group"]][1]])
        if any(x["p"][n] != c.API[n] for n in c.PENALTIES): continue
        c.judge(x, D, [], ask, r["scale"], run); C.append(x)
    return c.judge_draws(C)


# ---------------------------------------------------------------- the text

def arms(name, family, D):
    """What a comparison of pathself.py or pathself2.py compares: (requests [(endpoint, values)], groups of them that must have one law). A name that is not known gives None."""
    import pathself as S, pathself2 as P
    D = {**S.API, **D}; plan = {}
    if family == "version 1":
        for e, k, i, _, A in S.plan(D, list(S.PATHS), 80000)[0]:
            if i == 0: plan[e, k] = A
        seeded = lambda e, s: (e, s if s.get("temperature") == 0 else {**s, "seed": 1})
        m = re.fullmatch(r"(.+), (.+) left out", name)
        if m: X = [(seeded(e, A[0][1]), seeded(e, s)) for (e, _), A in plan.items() if m[1] in (e, "all endpoints") for arm, s in A if arm == m[2]]
        else:
            m = re.fullmatch(r"(\w+) against chat, (.+) written out", name)
            if not m: return None
            X = [(seeded("chat", A[0][1]), seeded(e, A[0][1])) for (e, k), A in plan.items() if e == m[1] and m[2] in (k, "all sets")]
        return ([y for x in X for y in x], X) if X else None
    low = dict(top_k=-1); fix = lambda v: {**{k: x for k, x in v.items()}, **(low if v.get("top_k") == 0 else {})}; board = dict(allowed_token_ids=[1], logit_bias={"1": 1.0}, seed=1); at = lambda v, **k: ("completions", {**fix(v), **board, **k}); tiny = {"a top_k that drops nothing": dict(top_k=P.MANY), "a top_p that drops nothing": dict(top_p=.99999), "a tiny min_p": dict(min_p=1e-9)}
    m = re.fullmatch(r"(.+) left out, board: (.+)", name)
    if m: X = []; ends = [e for e in ("completions", "chat", "batch") if m[2] in (e, "all endpoints")]; pen = "penalty" in m[1]; one = {**fix(S.API), "temperature": 0.0 if pen else S.HOT, **{k: D[k] for k in (S.PENALTIES if pen else [m[1]])}, **board}; X = [((e, one), (e, {k: v for k, v in one.items() if k != m[1]})) for e in ends]; return [y for x in X for y in x], X
    if name.startswith("logit_bias of 99"): return [at({**S.API, "temperature": 0.0})], []
    for form in (r"(?:chances|alone against beside others), board (.+?)(?:: (.+))?", r"(.+), board: (.+)"):
        m = re.fullmatch(form, name)
        if m:
            board_, arm = (m[1], m[2]) if form[0] == "(" and form[1] == "?" else (m[2], m[1]); some = P.BOARDS if board_ == "all together" else [board_]
            if not all(b in P.BOARDS for b in some): return None
            out = []
            for b in some:
                v = P.BOARDS[b][1]; T = v["temperature"]; out.append(at(v)); same = {"the same tokens kept by top_k": P.V(T, k=5), "the same tokens kept by top_p": P.V(T, p=.5), "the same tokens kept by min_p": P.V(T, m=.1)}
                if arm in same: out.append(at(same[arm]))
                elif arm in tiny: out.append(at({**v, **tiny[arm]}))
            return out, []
    m = re.fullmatch(r"(.+), ordinary text: (.+)", name)
    if m:
        some = P.WAYS if m[2] == "all together" else [m[2]]
        if not all(w in P.WAYS for w in some): return None
        out = [("completions", {**fix(v), "seed": 1, **extra}) for w in some for v, ways in [P.WAYS[w]] for what, more in ways.values() if what == m[1] for extra in ({}, {k: x for k, x in more.items() if k in (*c.API, *c.LISTS)})]; return (out, []) if out else None
    m = re.fullmatch(r"(?:chances of the second token|the second token repeats the first), (.+)", name)
    if m: return ([at(P.TWO[m[1]])], []) if m[1] in P.TWO else None
    return ([at(P.FLAT[1])], []) if family == "draws" else None


def breaks(L, D, z, known, picks):
    """Which listed losses break what this comparison compares? Each part of the list is tried. A comparison that is not known is broken by anything."""
    x = arms(z["test"], z["family"], D)
    if not x or not x[0]: return list(range(len(L)))
    A, same = x; bad = set(); boards_ = z["family"] != "version 1"; P = lambda e, v: laws(e, v, L, {**c.API, **D}, dict(picks, bad_words_tokens=picks.get("bad_words_tokens", ())), known)
    for i, e in enumerate(L):
        if "mix" in e and boards_: bad.add(i)                                   # requests with and without lists run side by side there
        if e.get("value") == "seed" and any(hits(e, p, v) and v.get("temperature") != 0 for p, v in A) and (boards_ or any(a[0] != b[0] for a, b in same)): bad.add(i)      # at one endpoint, without a seed the three are still equally often the odd one
    for p, v in A: bad |= set(struck(L, p, P(p, v)))
    for a, b in same:                                                           # both sides must keep one law, whichever part of the list is true
        x, y = ({q: key(p) for _, p, S in P(*side) for q in S} for side in (a, b)); ours = [{i for q in side for i in q} for side in (x, y)]; units = list(dict.fromkeys(unit(L, i) for i in sorted(ours[0] | ours[1]))); broken = []
        part = lambda u: [side[frozenset(i for i in mine if unit(L, i) in u)] for side, mine in zip((x, y), ours)]
        for k in range(1, len(units) + 1): broken += [u for u in combinations(units, k) if not any(set(t) <= set(u) for t in broken) and len(set(part(u))) > 1]
        bad |= {i for u in broken for i in ours[0] | ours[1] if unit(L, i) in u}
    if not same: bad |= {i for p, v in A for _, _, S in P(p, v)[1:] for q in S for i in q}
    return sorted(bad)


def text(T, L, D, picks, known):
    """The comparisons of the text: which stay, which accuse beyond the list, which the list touches."""
    if not T or "tests" not in T: return None
    red = []; out = []; wrong = {z["test"] for z in T["bad"]}; picks = dict(picks or {"allowed_token_ids": [], "bad_words_tokens": []})
    for z in T["tests"]:
        why = breaks(L, D or {}, z, known, picks)
        if why: out.append(dict(test=z["test"], why=why, wrong=z["test"] in wrong, note=z["note"]))
        elif z["test"] in wrong: red.append(dict(test=z["test"], note=z["note"], p=z["p"]))
    for e, w, n, k in T["lists"]:
        why = [i for i, x in enumerate(L) if hits(x, e, dict(allowed_token_ids=[1])) and x["value"] == "allowed_token_ids"]
        if why: out.append(dict(test=f"{e}, {w}, allowed_token_ids", why=why, wrong=bool(k), note=f"{k} of {n} tokens are not in allowed_token_ids"))
        elif k: red.append(dict(test=f"{e}, {w}, allowed_token_ids", note=f"{k} of {n} tokens are not in allowed_token_ids", p=0.0))
    return dict(tests=len(T["tests"]), red=red, out=out)


# ---------------------------------------------------------------- the verdict and the page

def naming(G, T, dr):
    """The values that the red results name: in the explanation of a group, else the value that it is about; for the text, the values in the name of the comparison."""
    n = Counter()
    for o in G:
        if o["state"] == "wrong": n.update(set(re.findall(rf"\b({'|'.join((*c.API, *c.LISTS))})\b", o["what"])) or set(o["value"].split(" and ")))
    for z in (T or {}).get("red", ()):
        about = [v for v in (*c.API, *c.LISTS) if re.search(rf"\b{v}\b", z["test"])]
        m = re.match(r"(\w+) against chat", z["test"])
        if m and not any(o["state"] == "wrong" and o["endpoint"] in (m[1], "chat") for o in G): n["seed"] += 1      # the values fit in the rows there, so what differs is what the rows cannot see
        else: n.update(about or ["the values together"])
    if dr["state"] == "wrong": n["the random draws"] += 1
    return n


def judge_again(r, answers, L, ask, known, run=map):
    """Everything of one run: dict(code, groups, text, draws, entries, names)."""
    G = rows(r, answers, L, ask, known, run) if r["groups"] and L else [dict(group=g["group"], endpoint=g["endpoint"], who=g["who"], value=g["value"], text=g["text"], was=g["state"], state=g["state"], seen=g["seen"], what=g["what"], laws=1, touched=[], excuse=[], fits=[], against=[]) for g in r["groups"]]
    T = text(r["text"], L, r["defaults"], r["picks"], known); dr = draws(r, answers, G, ask, known, run) if L and r["groups"] else r["draws"]; E = []
    for i, e in enumerate(L):
        mine = [o for o in G if i in o["touched"]]; fits, against = ([o["group"] for o in G if i in o[k]] for k in ("fits", "against")); out = [o["group"] for o in mine if o["state"] == "left out" and i in o["excuse"]]; tests = [z for z in (T or {}).get("out", ()) if i in z["why"]]; shown = [z["test"] for z in tests if z["wrong"] and z["why"] == [i]]
        if "value" in e: state = "seen" if fits and not against else "only partly seen" if fits else "no longer seen" if against and not shown else "seen" if shown else "not told by this run" if mine or tests else "not asked in this run"
        else: state = "seen" if out or shown else "not seen in this run"
        E.append(dict(name=e["name"], state=state, touched=len(mine), fits=fits, against=against, left_out=out, tests=len(tests), tests_wrong=shown))
    bad = [o for o in G if o["state"] == "wrong"]; red = bool(bad or (T or {}).get("red") or dr["state"] == "wrong"); judged = r["judged"] and (any(o["state"] == "right" for o in G) or T and len(T["out"]) < T["tests"] and r["text"]["state"] != "not judged"); old = [e["name"] for e in E if e["state"] == "no longer seen"]
    return dict(code=1 if red else 2 if not judged else 3 if old else 0, red=red, check=dict(wrong=r["wrong"], groups=sum(o["was"] == "wrong" for o in G), tests=len(r["text"].get("bad", [])) + sum(bool(k) for *_, k in r["text"].get("lists", [])) if r["text"] else 0), groups=G, text=T, draws=dr, entries=E, names=naming(G, T, dr), old=old)


def page(r, x, L, sha, note=""):
    G = x["groups"]; count = lambda s: [o for o in G if o["state"] == s]; bad = count("wrong"); out = count("left out"); tested = [o for o in G if o["state"] != "not tested"]; T = x["text"] or dict(tests=0, red=[], out=[]); more = [o for o in G if o["laws"] > 1]; can = [o for o in G if o["touched"] and o["laws"] == 1 and o["state"] != "not tested"]
    first = {0: "NOTHING BEYOND THE LIST", 1: "WRONG BEYOND THE LIST", 2: "NOT CHECKED", 3: "NOTHING BEYOND THE LIST, but THE LIST IS OUT OF DATE"}[x["code"]]; cut = lambda s: c.cut(s, 260)
    P = [f"{first}: {r['engine']} {r['version']}, model {r['model']}, seed {r['seed']}", ""]
    if x["old"]: P += [f"No longer seen: {', '.join(x['old'])}. Take {'it' if len(x['old']) == 1 else 'them'} off the list: until then the check does not notice if it comes back.", ""]
    P += [f"check.py alone: {'WRONG' if x['check']['wrong'] else 'nothing wrong'}, {x['check']['groups']} of {len(tested)} groups and {x['check']['tests']} comparisons of the text. With the list: {len(bad)} groups and {len(T['red'])} comparisons that it does not explain" + (", and the random draws" if x["draws"]["state"] == "wrong" else "") + "."]
    P += [f"- RED {o['text']}: {cut(o['what'] or 'not clear what was applied')} ({cut(o['seen'])})" for o in bad[:12]] + [f"- {len(bad) - 12} more in known.json"] * (len(bad) > 12) + [f"- RED text, {z['test']}: {z['note']}" for z in T["red"][:8]]
    if any(z["test"].split(" ")[1:3] == ["against", "chat,"] for z in T["red"]) and x["names"].get("seed"): P.append("  The rows of these endpoints fit, so what differs is what rows cannot see: the seed, or the words that reach the model.")
    if x["draws"]["state"] == "wrong": P.append(f"- RED draws: {x['draws']['what']} (10^{x['draws']['evidence']} to 1)")
    P += ["", *c.table(["listed loss", "in this run", "groups it touches", "groups that show it", "groups against it", "left out", "text left out"], [(e["name"], e["state"], e["touched"], len(e["fits"]), len(e["against"]), len(e["left_out"]), e["tests"]) for e in x["entries"]])] if L else ["", "The list is empty: this is the verdict of check.py."]
    P += ["", f"Judged: {len(tested) - len(out)} of {len(tested)} groups; {len(more)} of them also against the listed losses, {sum(bool(o.get('open')) for o in G)} of these stayed open. Left out: {len(out)} groups ({len(out) / max(len(tested), 1):.0%}), and {len(T['out'])} of {T['tests']} comparisons of the text. "
          f"A new loss can hide in {len(can)} groups that a listed defect can hit: there only tokens that cannot come accuse. Draws: {x['draws']['tokens']:,} of {r['draws']['tokens']:,} tokens."] * bool(L)
    P += [f"- left out: {o['text']} ({', '.join(L[i]['name'] for i in o['excuse'])}): {cut(o['seen'])}" for o in out[:4]] + [f"- {len(out) - 4} more left out, in known.json"] * (len(out) > 4) + [f"- the saved answers do not give the verdict of the run: {o['text']}: {o['replay']}. The verdict of the run was kept; is this the right tokenizer?" for o in G if o.get("replay")]
    return "\n".join(P + ["", f"List: {len(L)} losses, sha256 {sha[:16]}.{note} It must be written before the run: a loss that is added after a red page is an excuse, not a check."])


# ---------------------------------------------------------------- saved files

def load(folder, ask):
    """(check.json, {group: {round: answers}}), with the prompts built again from the numbers of the requests."""
    r = json.load(open(os.path.join(folder, "check.json"), encoding="utf-8")); f = os.path.join(folder, "answers.json.gz"); X = json.load(gzip.open(f, "rt")) if os.path.exists(f) else []; info = {g["group"]: g for g in r["groups"]}; few = {}; A = {}
    for x in X:
        for s in x["steps"]: few[x["group"]] = min(few.get(x["group"], 99), len(s[2]))
    for x in X:
        g = info[x["group"]]
        if g["value"] == "use_beam_search": continue
        n, _, j = x["id"][5:].partition(".")[0].partition("_"); A.setdefault(x["group"], {}).setdefault(x["round"], []).append(dict({"shown": few[x["group"]]} if 0 < few.get(x["group"], 99) < c.SHOWN else {}, id=x["id"], steps=x["steps"], finish=x["finish"], whole=True, cut=g["endpoint"] != "completions", prompt=(int(n) * 7 + int(j or 0), g["value"] == "min_tokens", g["value"] == "thinking_token_budget")))
    return r, A


def with_prompts(A, ask): return {g: {t: [dict(a, prompt=list(ask.prompt_ids(*a["prompt"]))) for a in Y] for t, Y in R.items()} for g, R in A.items()}


class Files:
    """/tokenize and /detokenize from the tokenizer folder, as check.py does it for a front end without them."""
    def __init__(self, folder, encoding, model): self.front = c.Front(folder, encoding); self.model = model

    def post(self, path, b): return self.front.local(path, b)


def marks(server, folder):
    """The end tokens, the vocabulary and the thinking marks, as prepare() of check.py finds them."""
    read = lambda n: json.load(open(os.path.join(folder, n))) if os.path.exists(os.path.join(folder, n)) else {}
    conf = read("config.json"); conf = {**conf, **(conf.get("text_config") or {}), **read("generation_config.json")}; ends = conf.get("eos_token_id"); known = dict(ends=() if ends is None else tuple(ends if isinstance(ends, list) else [ends]), all_ends=ends is not None, vocabulary=conf.get("vocab_size") or c.VOCABULARY)
    x = [server.post("/tokenize", dict(prompt=w, add_special_tokens=False))["tokens"] for w in ("<think>", "</think>")]
    if [len(y) for y in x] == [1, 1]: known["think"] = (x[0][0], x[1][0])
    return known


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("run"); a.add_argument("--list", required=True); a.add_argument("--tokenizer"); a.add_argument("--model", help="folder with config.json and generation_config.json; default: the tokenizer folder"); a.add_argument("--chat-encoding"); a.add_argument("--out"); a.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.txt")); a.add_argument("--processes", type=int, default=min(16, os.cpu_count() or 1)); a = a.parse_args()
    if hashlib.sha256(open(c.__file__, "rb").read()).hexdigest() != PROGRAM: raise RuntimeError("check.py is not version 1.3.2")
    raw = open(a.list, "rb").read(); L = read_list(json.loads(raw)); sha = hashlib.sha256(raw).hexdigest(); r, A = load(a.run, None); known = {}; ask = None; note = " The file of the list is newer than the run." if os.path.getmtime(a.list) > os.path.getmtime(os.path.join(a.run, "check.json")) else ""
    if L and r["groups"]:
        if not a.tokenizer: raise RuntimeError("give --tokenizer FOLDER, the tokenizer files of the model")
        prompts = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip()]; k = (r["seed"] - 1) * 37 % len(prompts); s = Files(a.tokenizer, a.chat_encoding, r["model"]); ask = c.Asker(s, prompts[k:] + prompts[:k]); known = marks(s, a.model or a.tokenizer); A = with_prompts(A, ask)
    with ProcessPoolExecutor(a.processes) as pool: x = judge_again(r, A, L, ask, known, pool.map)
    out = a.out or a.run; os.makedirs(out, exist_ok=True); P = page(r, x, L, sha, note); open(os.path.join(out, "known.md"), "w", encoding="utf-8").write(P + "\n"); json.dump(dict(x, list=L, list_sha256=sha, run=os.path.abspath(a.run)), open(os.path.join(out, "known.json"), "w"), default=list); print(P); return x["code"]


if __name__ == "__main__":
    try: sys.exit(main())
    except Exception as e: print("The list was not applied:", type(e).__name__, e, file=sys.stderr); sys.exit(2)
