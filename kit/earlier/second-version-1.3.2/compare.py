#!/usr/bin/env python3
"""Did the new version bring a problem? Compares two versions of a server from the check.json files that check.py wrote. One page and an exit code.

    python3 compare.py --old old1/check.json old2/check.json --new new1/check.json new2/check.json [--only rows] [--out page.md]

Run check.py at least twice on each side, each time with another --seed. Nothing is sent to any server here.
Exit code: 0 nothing new, 1 new problem, 2 cannot compare, 3 unclear: run check.py more often, or look at the lines under "Not called".

HOW THE RUNS OF ONE SIDE ARE READ TOGETHER. A right server is called wrong on one side at most about 2 times in 1,000, however many runs there are:
- rows (0.9 in 1,000): for each value the mean of the e-values of all its sampled groups in a run; over the runs half the product and half the mean (the mean alone if two runs share a seed, because then they ask the same). A right
  server pushes such a number above x with a chance of at most 1 / x. Wrong at 1,111 x the number of values. A token that cannot come, or an allowed one that never comes, counts as in check.py;
- text (1 in 1,000): the smallest corrected p of a comparison times the number of runs; this holds even if the runs are alike;
- draws (0.1 in 1,000): one e-value a run, combined like the rows, wrong at 10,000.
Which value is at fault is a reading: a value is named only by requests in which it alone cuts, or which are about it alone. Everything that compares the two sides is a hint too: that a problem was not seen on a side never proves that it
is not there. A value that is wrong on both sides, but on one side also at an endpoint where the other side judged it right, is called there ("min_p at chat"), if the other side's problem is tied to endpoints and is still where it was;
the evidence of that endpoint alone then has to reach 1,111 x the number of values and endpoints. Such a difference is called only if it is rare when both sides have the problem equally often: at most 10%, for the worst share of runs that show it (two of two runs against none of two: 6%). A run of the
other side that is only suspicious (evidence of 10 to 1) counts there as one that may have it.
TWO THINGS THAT ARE NOT CALLED NEW, BUT SHOWN UNDER "NOT CALLED" (exit code 3), since version 3:
- a value whose evidence needs requests that left another value to a default of the server, if that other value is wrong on the other side: it may be the known problem under another name. If the requests that leave no such default on
  suffice for the accusation, it is called as before;
- a known wrong value at one more endpoint, unless the other side's own runs show that its problem is tied to its endpoints: all requests that caught it fall there with a chance of at most 5% if it is the same everywhere. Counted are
  only the kinds of requests that caught it, and only runs that asked in the way that found the new one.
A known wrong value is called new if only the new side gives tokens that cannot come: that is another fault than tokens that come too seldom.
So beside a known problem a real new one can end as "unclear"; it is then named there. Version 3."""
import argparse, json, math, re, sys
from collections import defaultdict
from functools import lru_cache

FILTERS = ("top_k", "top_p", "min_p"); PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty"); VALUES = ("temperature", *FILTERS, *PENALTIES)
LISTS = ("allowed_token_ids", "bad_words", "logit_bias", "min_tokens"); ENDPOINTS = ("completions", "chat", "batch", "responses")
ROWS = 1000 / 0.9; TEXT = 0.001; DRAWS = 4.0; MISS = 0.1; TIED = 0.05      # the bars; MISS: how often such a difference may come if both sides have the problem equally often; TIED: how often a problem that is the same at every endpoint may look tied to some of them
OFF = dict(temperature=1, top_p=1, top_k=0, min_p=0, presence_penalty=0, frequency_penalty=0, repetition_penalty=1)
SURE = re.compile("cannot come with|contradict the declared|but never came")      # what check.py says of tokens that a right server never gives


def words(text): return {n for n in (*VALUES, *LISTS) if re.search(rf"\b{n}\b", text.replace("bad words", "bad_words"))}


def cuts(board):
    """The values that cut on a board or an ordinary text of the text part."""
    return set(FILTERS) if board in ("all three", "all together") else {"top_k"} if board == "one token left" else words(board)


def about(test, family):
    """(the values that are on in this comparison of the text, the one value it names or None)."""
    if family == "draws" or "second token" in test: return {"the random draws"}, "the random draws"
    m = re.match(r"chances, board (.+?): (.+)$", test)
    if m:
        kept = re.match("the same tokens kept by (.+)", m[2]); on = words(kept[1]) if kept else cuts(m[1]); more = set() if kept else words(m[2])
        return on | more, next(iter(on)) if len(on) == 1 else None
    m = re.match(r"(.+), (board|ordinary text): (.+)$", test)
    if m and "left out" not in m[1]:
        way, on = words(m[1]), cuts(m[3])
        if m[3] == "all together": return on | way, None
        if m[3] in ("no filter", "forms"): on, way = way or {"other ways of writing"}, set()
        elif m[1].startswith("the same tokens"): return on | way, next(iter(on)) if on == way else None
        return on | way, next(iter(on)) if len(on) == 1 else None
    on = words(m[1] if m else test) or (set(PENALTIES) if "penalties" in test else set(VALUES))
    return on, next(iter(on)) if len(on) == 1 else None


def place(test):
    """The endpoint that a comparison of the text speaks about, or None: boards and ordinary texts are asked at completions only, so they say nothing about a difference between endpoints."""
    if "all endpoints" in test: return None
    if "against chat" in test: return test.split(" ")[0]
    return next((e for e in ENDPOINTS if re.search(rf"(^{e},|board: {e}$)", test)), None)


def mean(logs): top = max(logs); return top + math.log10(sum(10 ** max(x - top, -300) for x in logs) / len(logs))


def e_value(c):
    """log10 of the evidence of a sampled group: the weighted mean of its three parts, as in check.py, without rounding; 0 if it was not judged."""
    p = c.get("parts"); return 0.0 if not p or c["state"] == "not tested" else mean([p[0], p[0], p[1], p[2]])


def left_on(c, D):
    """The values that a request left out and that the server's defaults switch on. A greedy request switches the filters off, as in check.py."""
    on = {n for n, v in (D or {}).items() if n in OFF and v is not None and n not in c["sent"] and n not in c["value"].split(" and ") and (max(v, 0) if n == "top_k" else v) != OFF[n]}
    heat = c["sent"].get("temperature", (D or {}).get("temperature", 1)); return frozenset(on - {"temperature", *FILTERS} if heat == 0 else on)


def load(path, only=None):
    """What one run says: {unit: dict(names, named, where, judged, shown, e or p, sure, line)}."""
    d = json.load(open(path, encoding="utf-8")); units = {}
    if "groups" not in d or "text" not in d: raise ValueError(f"{path} is not the check.json of a check with its own requests")
    if only != "text":
        cells = defaultdict(list); [cells[c["value"]].append(c) for c in d["groups"] if c["near"] != "-"]      # neighbours are judged by check.py, but they are not part of the plan
        for v, C in cells.items():
            bad = [c for c in C if c["state"] == "wrong"]; sure = [c for c in bad if c["mode"] == "greedy" or SURE.search(c["seen"])]; names = set(v.split(" and ")); G = [c for c in C if c["mode"] == "sampled"]; best = max(bad, key=lambda c: (c in sure, c.get("evidence") or 0), default=None)
            units["rows", v] = dict(names=names, named=v if len(names) == 1 else None, where={c["endpoint"] for c in bad}, judged={c["endpoint"] for c in C if c["state"] != "not tested"}, shown=bool(bad), sure=bool(sure), e=mean([e_value(c) for c in G]) if G else None, cells=at_places(C, len(names) == 1), asked=[(left_on(c, d["defaults"]), c["state"] == "wrong", c in sure, e_value(c) if c["mode"] == "sampled" else None) for c in C if c["state"] != "not tested"], line=best and f"{best['endpoint']}, {brief(best['sent'])}: {best['seen']}")
        for c in d["groups"]:
            if c["near"] == "-" and c["state"] == "wrong":
                sure = c["mode"] == "greedy" or bool(SURE.search(c["seen"])); units["rows", "neighbour " + c["value"]] = dict(names=set(c["value"].split(" and ")), named=None, where={c["endpoint"]}, judged={c["endpoint"]}, shown=True, sure=sure, e=None, line=f"{c['endpoint']}, a neighbour with {c['value']}: {c['seen']}")
        w = d["draws"]; units["draws", "the random draws"] = dict(names={"the random draws"}, named="the random draws", where=set(), judged=set(ENDPOINTS) if w["state"] != "not judged" else set(), shown=w["state"] == "wrong", sure=False, e=w["evidence"] - 0.05 if w["state"] != "not judged" else 0.0, line=w["what"])
    T = d["text"] or {}
    if only != "rows" and T.get("state") != "not judged":
        for z in T.get("tests", []):
            names, named = about(z["test"], z["family"]); e = place(z["test"]); units["text", z["test"]] = dict(names=names, named=named, where={e} - {None}, judged={e or "all"}, shown=z["p"] <= TEXT, sure=False, p=z["p"], line=f"{z['test']}: {z['note']}")
        for e, w, n, k in [x for x in T.get("lists", []) if x[3] is not None]: units["text", f"{e}, {w}, allowed_token_ids"] = dict(names={"allowed_token_ids"}, named="allowed_token_ids", where={e}, judged={e}, shown=k > 0, sure=k > 0, p=0.0 if k else 1.0, line=f"{e}, {w}: {k} of {n} tokens are not in allowed_token_ids")
    kinds = {"rows": any(u["judged"] for k, u in units.items() if k[0] == "rows"), "text": any(k[0] == "text" for k in units), "draws": any(u["judged"] for k, u in units.items() if k[0] == "draws")}
    return dict(path=path, seed=d.get("seed"), version=f"{d['engine']} {d['version']}", model=d["model"], defaults=d["defaults"], first=d["first"], units=units, kinds=kinds, lost=[re.sub(r"\s*\{.*", "", x) for x in d["not_judged"]])


def at_places(C, named):
    """{endpoint: dict(e, sure, right, line)}: a value at one endpoint in one run. right: it was tested there by itself, and nothing is wrong or left open."""
    out = {}
    for e in {c["endpoint"] for c in C}:
        G = [c for c in C if c["endpoint"] == e and c["state"] != "not tested"]; S = [c for c in C if c["endpoint"] == e and c["mode"] == "sampled"]; bad = [c for c in G if c["state"] == "wrong"]; best = max(bad, key=lambda c: c.get("evidence") or 0, default=None)
        told = [c for c in G if c["mode"] == "sampled" or c.get("tells")]; right = bool(named and told) and not bad and not any(c.get("untold") for c in told)
        out[e] = dict(e=mean([e_value(c) for c in S]) if S else None, sure=any(c["mode"] == "greedy" or SURE.search(c["seen"]) for c in bad), right=right, asked=[((c.get("who"), c["mode"]), c["state"] == "wrong", c["state"] == "wrong" and (c["mode"] == "greedy" or bool(SURE.search(c["seen"])))) for c in G if c in told or c in bad], line=best and f"{e}, {brief(best['sent'])}: {best['seen']}")
    return out


def brief(sent): return "sent " + (", ".join(f"{k} {v if not isinstance(v, (list, dict)) else f'({len(v)} entries)'}" for k, v in sent.items() if v not in (-1,) and (k, v) not in (("top_p", 1.0), ("min_p", 0.0), ("temperature", 1.0), ("repetition_penalty", 1.0), ("presence_penalty", 0.0), ("frequency_penalty", 0.0))) or "every value switched off")


def side(runs):
    """All runs of a side together: {unit: dict(names, named, runs that show it, runs that judged it, wrong, where, line)}."""
    out = {}; k = len(runs); apart = len({r["seed"] for r in runs}) == k; keys = dict.fromkeys(u for r in runs for u in r["units"]); values_ = sum(u[0] == "rows" and any(r["units"].get(u, {}).get("e") is not None for r in runs) for u in keys)
    spots = max(1, len({(u, e) for r in runs for u, x in r["units"].items() for e, c in x.get("cells", {}).items() if c["e"] is not None}))

    def together(logs): return (mean([sum(logs), mean(logs)]) if apart else mean(logs)) if logs else 0.0
    for key in keys:
        U = [(i, r["units"][key]) for i, r in enumerate(runs) if key in r["units"]]; first = U[0][1]; judged = {i for i, u in U if u["judged"]}; sure = any(u["sure"] for _, u in U); logs = [u["e"] for _, u in U if u.get("e") is not None]
        if key[0] == "text": p = min(u["p"] for _, u in U) * k; wrong = p <= TEXT; force = -math.log10(max(p, 1e-300))
        else: force = together(logs); wrong = force >= (DRAWS if key[0] == "draws" else math.log10(ROWS * values_))
        show = {i for i, u in U if u["shown"] or u.get("e") is not None and u["e"] >= 1 and wrong}; where = defaultdict(set); [where[e].add(i) for i, u in U if u["shown"] for e in u["where"]]; best = max(U, key=lambda x: (x[1]["shown"], x[1]["sure"], x[1].get("e") or 0, -x[1].get("p", 1)))[1]
        cells = {}
        for e in {e for _, u in U for e in u.get("cells", {})}:
            X = [(i, u["cells"][e]) for i, u in U if e in u["cells"]]; logs = [c["e"] for _, c in X if c["e"] is not None]; c = max((c for _, c in X if c["line"]), key=lambda c: (c["sure"], c["e"] or 0), default={"line": None})
            cells[e] = dict(asked=[(i, *g) for i, c in X for g in c["asked"]], wrong=any(c["sure"] for _, c in X) or together(logs) >= math.log10(ROWS * spots), right={i for i, c in X if c["right"]}, line=c["line"])
        lone = [mean(x) for _, u in U for x in [[e for on, _, _, e in u.get("asked", ()) if not on and e is not None]] if x]; mixed = [(on, bad or (e or 0) >= 1) for _, u in U for on, bad, _, e in u.get("asked", ()) if on]
        lone = any(s and not on for _, u in U for on, _, s, _ in u.get("asked", ())) or together(lone) >= math.log10(ROWS * max(values_, 1)); told = any(x for _, x in mixed) or any((bad or (e or 0) >= 1) for _, u in U for on, bad, _, e in u.get("asked", ()) if not on)
        beside = set() if lone else set().union(*(on for on, x in mixed if x or not told))               # the defaults that may stand behind the evidence; none if the requests that leave no default on suffice
        out[key] = dict(key=key, cells=cells, beside=beside, lone=bool(lone), maybe={i for i, u in U if u["shown"] or (u.get("e") or 0) >= 1}, names=first["names"], named=first["named"], shown=show, judged=judged, wrong=wrong or sure, sure=sure, force=force, where=where, line=best["line"], seen_at=set().union(*(u["judged"] for _, u in U)))
    return out


def problems(units):
    """The units that share a value, together: [dict(names, named, shown, units)]."""
    out = []
    for u in sorted(units, key=lambda u: len(u["names"])):
        near = [p for p in out if p["names"] & u["names"]]
        if near and len(u["names"]) > 3: near[0]["units"].append(u); continue                     # "all values left out" does not make one problem of many
        one = dict(names=set(u["names"]), units=[u])
        for p in near: one["names"] |= p["names"]; one["units"] = p["units"] + one["units"]; out.remove(p)
        out.append(one)
    for p in out: p["named"] = sorted({u["named"] for u in p["units"] if u["named"]}, key=lambda n: (-max(u["force"] + 1e6 * u["sure"] for u in p["units"] if u["named"] == n), n)); p["shown"] = set().union(*(u["shown"] for u in p["units"]))
    return out


@lru_cache(None)
def miss(shown, k, other, some=0):
    """If both sides show the problem in the same share of their runs: the chance that at least so many of k runs show it and at most `some` of the others, for the worst share (an exact test of two groups of runs)."""
    part = lambda s, n, I: sum(math.comb(n, i) * s ** i * (1 - s) ** (n - i) for i in I); return max(part(s, k, range(shown, k + 1)) * part(s, other, range(some + 1)) for s in (x / 400 for x in range(401)))


def only_here(p, k, there):
    """Is a problem of one side, which the other side does not show, a stable difference? ("", chance) or (why not, chance). there: the units of the other side."""
    T = [there[u["key"]] for u in p["units"] if u["key"] in there]; m = max((len(t["judged"]) for t in T), default=0); p["maybe"] = len(set().union(*(t["maybe"] for t in T), set())); x = miss(len(p["shown"]), k, m, min(p["maybe"], m))
    return ("the other side did not judge this", x) if not m else (f"seen in {len(p['shown'])} of {k} runs{f', and {p['maybe']} runs of the other side are suspicious' if p['maybe'] else ''}: too few to call it a difference (chance up to {x:.0%} if both sides have it)", x) if x > MISS else ("", x)


def tied(cells, places_, e):
    """Do the runs of one side show by themselves that a problem is tied to the endpoints places_, and is not at e? The chance that all requests that caught it fall at those endpoints, if it is the same everywhere. Counted are only the
    kinds of requests that caught it: the others say nothing about it."""
    at = lambda E: [(kind, bad) for x in E if x in cells for _, kind, bad, _ in cells[x]["asked"]]; kinds = {kind for kind, bad in at(places_) if bad}
    here = [bad for kind, bad in at(places_) if kind in kinds]; there = sum(kind in kinds for kind, _ in at([e])); a = sum(here); return math.comb(len(here), a) / math.comb(len(here) + there, a) if a else 1.0


def new_place(n, e, k, mine, S, theirs):
    """The value n is wrong on both sides. Is it a difference that this side shows it at endpoint e? None, or the problem at e. mine: {endpoint: runs} here; S, theirs: units and {endpoint: runs} of the other side."""
    u, v = mine["units"].get(("rows", n)), S.get(("rows", n)); shown = [x for x in S.values() if x["shown"] and n in x["names"]]; here = u and u["cells"].get(e); there = v and v["cells"].get(e)
    if not here or not there or not here["wrong"] or any(e in x["where"] or not x["where"] for x in shown) or not all(mine["where"].get(x) for x in theirs) or tied(v["cells"], theirs, e) > TIED: return None
    kinds = {kind for _, kind, bad, _ in here["asked"] if bad}; right = there["right"] & {i for i, kind, *_ in there["asked"] if kind in kinds}; asked = {i for i, kind, *_ in here["asked"] if kind in kinds}      # on both sides only the runs that asked in the way that found it: the others say nothing
    x = miss(len(mine["where"][e]), len(asked), len(right)); return dict(names={n}, named=[n], at=e, shown=mine["where"][e], k=k, miss=x, maybe=0, units=[dict(u, line=here["line"])], known=sorted(theirs)) if x <= MISS else None


def new_symptom(n, k, own, S):
    """The value n is wrong on both sides, but only here do tokens come that cannot come. None, or that problem. Counted are the endpoints and kinds of requests that gave such a token here, on both sides."""
    u, v = own.get(("rows", n)), S.get(("rows", n))
    if not u or not v or any(g[3] for c in v["cells"].values() for g in c["asked"]): return None
    spots = {(e, kind) for e, c in u["cells"].items() for _, kind, _, sure in c["asked"] if sure}; runs = lambda x, need: {i for e, c in x["cells"].items() for i, kind, _, sure in c["asked"] if (e, kind) in spots and (sure or not need)}
    if not spots or not runs(v, False): return None
    shown = runs(u, True); x = miss(len(shown), len(runs(u, False)), len(runs(v, False))); best = next(c["line"] for e, c in u["cells"].items() if any(g[3] for g in c["asked"]))
    return dict(names={n}, named=[n], symptom=sorted({e for e, _ in spots}), shown=shown, k=k, miss=x, maybe=0, units=[dict(u, line=best)]) if x <= MISS else None


def behind(u, S):
    """The values of problems of the other side that may be the cause of the unit u: a default of the server that was on in its requests is wrong there, or u's own value was such a default in requests that are wrong there. The second only if u needs requests with defaults on: the others were asked on the other side too, and were right."""
    X = [x for x in S.values() if x["shown"]]; return {n for x in X for n in x["names"] & u["beside"]} | {n for x in X if not u["lone"] and x["beside"] & u["names"] for n in x["names"]}


def label(p):
    """How a problem is written: the named values first, then what else was on in the same requests."""
    if "symptom" in p: return f"{p['named'][0]} at {', '.join(p['symptom'])}, in another way (it is wrong on both sides, but only here do tokens come that cannot come)"
    if "at" in p: return f"{p['named'][0]} at {p['at']} (it is wrong on both sides at {', '.join(p['known'])}; here the other side judged it right)"
    rest = sorted(p["names"] - set(p["named"])); on = sorted(set().union(*(u.get("beside", ()) for u in p["units"])) - p["names"]); on = f" (defaults of the server that were on too: {', '.join(on)})" if on else ""
    if p["named"]: return ", ".join(p["named"]) + (f" (also on in some of the wrong requests, not called: {', '.join(rest)})" if rest else "") + on
    return f"{', '.join(rest)}: on together in the wrong requests; no run names one of them"


def clearest(p): u = max(p["units"], key=lambda u: (u["named"] in p["named"], u["sure"], u["force"])); return f"[{u['key'][0]}] {u['line']}"


def places(units, name): out = defaultdict(set); [out[e].update(i) for u in units if u["named"] == name for e, i in u["where"].items()]; return out


def compare(old, new):
    """dict(new, known, gone, unclear, notes, exit). old, new: lists of what load() gives."""
    A, B = side(old), side(new); ka, kb = len(old), len(new); R = dict(new=[], known=[], gone=[], unclear=[], look=False); hints = lambda S: set().union(*(u["names"] for u in S.values() if u["shown"]), set())
    PA, PB = (problems([u for u in S.values() if u["wrong"]]) for S in (A, B)); ha, hb = hints(A), hints(B); wa, wb = (set().union(*(p["names"] for p in P), set()) for P in (PA, PB))

    def unclear(where, text): R["unclear"].append(f"{where} side: {text}"); R["look"] |= where == "new"

    def rest(p, S): return dict(names={n for u in S for n in u["names"]}, named=p, shown=set().union(*(u["shown"] for u in S)), units=S)
    for P, k, other, seen, wrong, S, own_, here, out in ((PB, kb, ka, ha, wa, A, B, "new", R["new"]), (PA, ka, kb, hb, wb, B, A, "old", R["gone"])):
        for p in P:
            own = [u for u in p["units"] if not u["names"] & seen]                                   # the part that shares nothing with what the other side shows
            veiled = {u["key"]: x for u in own for x in [behind(u, S)] if x}; whole = len(own) == len(p["units"])
            if veiled: unclear(here, f"{label(p)}: may be the known problem with {', '.join(sorted(set().union(*veiled.values())))}, because those requests left it to the server's default. To tell, ask with every value written out. {clearest(p)}"); own = [u for u in own if u["key"] not in veiled]
            if own and (whole or any(u["named"] for u in own)):
                for q in problems(own):
                    why, x = only_here(q, k, S); unclear(here, f"{label(q)}: {why}. {clearest(q)}") if why else out.append(dict(q, k=k, miss=x))
            if whole: continue
            if not p["names"] & wrong: unclear(here, f"{label(p)}: single runs of the other side show it too, but not enough for that side together. {clearest(p)}"); continue
            if here == "new": R["known"].append((p, [q for q in PA if q["names"] & p["names"]]))
            for n in p["named"]:                                                                    # known, but is it named, or at an endpoint, on this side only?
                if n not in seen: continue
                mine, theirs = places(p["units"], n), places([u for u in S.values() if u["shown"]], n); every = set().union(*mine.values(), set()); judged = {e for u in S.values() if u["named"] == n for e in u["seen_at"]}
                spots = [] if theirs else [("named by itself", every)]; spots += [(f"at {e}", i) for e, i in mine.items() if theirs and e not in theirs and e in judged]
                other_way = new_symptom(n, k, own_, S); out.extend([other_way] if other_way else [])
                called = [] if other_way else [q for e in mine if e not in theirs for q in [new_place(n, e, k, dict(units=own_, where=mine), S, theirs)] if q]; out.extend(called); spots = [x for x in spots if x[0] not in {f"at {q['at']}" for q in called} | {f"at {e}" for e in (other_way or {}).get("symptom", ())}]
                for what, i in spots:
                    if miss(len(i), k, other) <= MISS: unclear(here, f"{n}, {what}: {len(i)} of {k} runs here, no run of the other side, which has a problem with {n} elsewhere")
    for S, here, W in ((A, "old", wa), (B, "new", wb)):
        odd = [u for u in S.values() if u["shown"] and not u["wrong"] and not u["names"] & W]
        for p in problems(odd): unclear(here, f"{label(p)}: {len(p['shown'])} of {len(old if here == 'old' else new)} runs say WRONG, but the runs together do not reach the bar. {clearest(p)}")
    can = [{n for r in s for n, x in r["kinds"].items() if x} for s in (old, new)]
    for n in sorted(can[0] - can[1]): unclear("new", f"{n}: judged on the old side only")
    for n in sorted(can[1] - can[0]): unclear("old", f"{n}: not judged, so nothing can be said about a difference there")
    R["exit"] = 2 if not can[0] or not can[1] else 1 if R["new"] else 3 if R["look"] else 0; R["sides"] = A, B
    return R


def not_judged(old, new):
    """(on neither side, only on one side): what the runs could not judge."""
    A, B = (set.intersection(*(set(r["lost"]) for r in s)) for s in (old, new)); any_a, any_b = (set().union(*(r["lost"] for r in s)) for s in (old, new)); some = lambda s: {(v[1], e) for r in s for v, u in r["units"].items() if v[0] == "rows" and u["named"] for e in u["judged"]}; a, b = some(old), some(new); names = {n for n, _ in a | b}; ends = {e for _, e in a | b}; cell = defaultdict(list)
    for n in sorted(names):
        for e in sorted(ends):
            if (n, e) not in a | b: cell[e].append(n)
    return sorted(A & B) + [f"rows at {e}: {', '.join(n)}" for e, n in cell.items()], [f"old side only: {x}" for x in sorted(A - any_b)] + [f"new side only: {x}" for x in sorted(B - any_a)]


def cut(x, n=330): return x if len(x) <= n else x[:n - 3] + "..."


def other_runs(p, k, name): return f"0 of {k} {name} runs" + (f", {p['maybe']} suspicious" if p["maybe"] else "")


def page(old, new, R):
    kb, ka = len(new), len(old); L = []; add = lambda title, lines: L.extend([f"## {title}", *(f"- {cut(x)}" for x in lines), ""]) if lines else None
    head = {0: "NOTHING NEW", 1: "NEW PROBLEM", 2: "CANNOT COMPARE", 3: "UNCLEAR: run check.py more often on both sides, or look at the lines under \"Not called\""}[R["exit"]]; more = "; ".join([", ".join(p["named"]) + (f" at {p['at']}" if "at" in p else "") or "one of " + ", ".join(sorted(p["names"])) for p in R["new"]])
    L += [f"# {head}{': ' + more if more else ''}", "", f"old: {', '.join(dict.fromkeys(r['version'] for r in old))}, {ka} runs, seeds {', '.join(str(r['seed']) for r in old)}; {sum(r['first'].startswith('WRONG') for r in old)} say WRONG", f"new: {', '.join(dict.fromkeys(r['version'] for r in new))}, {kb} runs, seeds {', '.join(str(r['seed']) for r in new)}; {sum(r['first'].startswith('WRONG') for r in new)} say WRONG", ""]
    warn = [f"{what} differ between the runs: {'; '.join(X)}. Part of a difference may come from that." for what, X in (("the models", list(dict.fromkeys(r["model"] for r in old + new))), ("the server's defaults", list(dict.fromkeys(json.dumps(r["defaults"], sort_keys=True) for r in old + new)))) if len(X) > 1]
    warn += [f"{n} side: runs with the same seed ask the same requests; they count as less than separate runs" for n, s in (("old", old), ("new", new)) if len({r["seed"] for r in s}) < len(s)] + ["one run on a side is not enough to call a difference; two are"] * (min(ka, kb) < 2)
    add("Mind", warn)
    add("New problem (wrong on the new side: with the limit below; not on the old side: a hint)", [f"**{label(p)}**: {len(p['shown'])} of {kb} new runs, {other_runs(p, ka, 'old')} (chance of such a difference if both sides have the problem: at most {p['miss']:.0%}). {clearest(p)}" for p in R["new"]])
    add("Known, unchanged (wrong on both sides: with the limit; that it is the same fault: a hint)", [f"**{label(p)}**: {len(p['shown'])} of {kb} new runs, {len(set().union(*(q['shown'] for q in Q)))} of {ka} old runs. {clearest(p)}" for p, Q in R["known"]])
    add("No longer shown (wrong on the old side: with the limit; not on the new side: a hint, never a proof of a repair)", [f"**{label(p)}**: {len(p['shown'])} of {ka} old runs, {other_runs(p, kb, 'new')} (chance of such a difference if both sides have the problem: at most {p['miss']:.0%}). {clearest(p)}" for p in R["gone"]])
    add("Not called (hints)", R["unclear"]); both, one = not_judged(old, new)
    both, one = ([cut(x, 130) for x in y] for y in (both, one)); add("Neither side could judge", both[:8] + [f"{len(both) - 8} more, see the pages of the runs"] * (len(both) > 8)); add("Could not be judged on one side", one[:5] + [f"{len(one) - 5} more"] * (len(one) > 5))
    return "\n".join(L + ["Limit: a right server is called wrong on one side at most about 2 times in 1,000, however many runs that side has; a value that is right at one endpoint is called wrong there at most about once in 1,000. Which value is at fault, and every sentence that a side does not show something, is a hint without a limit."])


def main():
    a = argparse.ArgumentParser(description="Did the new version bring a problem? Reads the check.json files of two versions.", epilog="Exit code: 0 nothing new, 1 new problem, 2 cannot compare, 3 unclear.")
    a.add_argument("--old", nargs="+", required=True, metavar="check.json"); a.add_argument("--new", nargs="+", required=True, metavar="check.json"); a.add_argument("--only", choices=("rows", "text"), help="rows: leave the text out, for a model whose scores move under load; text: leave rows and draws out"); a.add_argument("--out", help="also write the page to this file"); a = a.parse_args()
    try:
        raw = [open(f, "rb").read() for f in a.old + a.new]
        if len(set(raw)) < len(raw): raise ValueError("the same file is given twice")
        old, new = ([load(f, a.only) for f in s] for s in (a.old, a.new)); R = compare(old, new); text = page(old, new, R); code = R["exit"]
    except Exception as x: text, code = f"# CANNOT COMPARE: {type(x).__name__}: {x}", 2
    print(text)
    if a.out: open(a.out, "w", encoding="utf-8").write(text + "\n")
    sys.exit(code)


if __name__ == "__main__": main()
