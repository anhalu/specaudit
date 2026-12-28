#!/usr/bin/env python3
"""The stronger reading of vLLM's log-probabilities AFTER the filters (--logprobs-mode processed_logprobs): do the returned tokens come as often as these chances say? Kept tokens with counts; the other reading of the same values, which tokens are kept, is in cert/pathmask.py and is not changed.

    python3 filtered.py count --url URL [--defaults d.json] --tokens 94000 [--at-once 8] --out folder          python3 filtered.py again <folder with count-answers.json.gz>...

THE RULE, fixed before any answer of a labelled server.
Requests: the plan of kit/pathcheck.py as cert/pathmask.py asks it (sampled only, neutral top_k sent as 1,000,000, min_p with top_p added), at the endpoints that apply the server's defaults, with the group size, the lengths, the waves and the neighbours of kit/pathcheck.py. The whole plan is asked again until the answers hold at
least --tokens tokens, which is what the path check gets for the same label. How often is decided by the number of tokens alone.
Chances: the row of a step IS the declared law, so no value, no size of the scores and no second request is needed. A token that shows -9999 is dropped; if one of the shown tokens is dropped, the row holds all kept tokens; if not, the rest is open. A row shows 20 tokens, as in the path check: more of them would give this reading more to see than the rows get.
The server runs with --logprobs-mode processed_logprobs alone, without the mask.
Test: places() of kit/pathcheck.py as it is, over all answers of a group and in one answer alone. The path check gives each of them a quarter of the weight and half to "other values explain the tokens better"; a row after the filters has no other values, so here each gets half. An allowed token that never comes counts as there.
Bar, repeats: those of the path check. 100,000 to 1 for a group (1,000 times the number of groups, if that is more); above 10 to 1 the group is asked again, at most three times in all, and the evidence is multiplied.
A token that came although its own row says it is dropped is NOT counted here: that is the other reading. It is printed as a note."""
import argparse, glob, gzip, json, math, os, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]; import pathmask as pm; pc = pm.pc
WEIGHTS = (0.5, 0.5); PASSES = 6


def law(step, cut, p):
    """The kept tokens of a row and their chances, in the form that places() reads. None if the row is not a set of chances."""
    S = pc.shown(step, cut); live = [(t, x) for t, x in S if x > pm.GONE]; whole = len(live) < len(S); total = sum(math.exp(x) for _, x in live)
    if not live or total > 1.002 or whole and total < 0.998: return None
    lp = [x for _, x in live]; n = len(lp); w = [math.exp(x - lp[0]) for x in lp]; upto = [0.0, *accumulate(w)]; out = 0.0 if whole else max(0.0, 1 - total) * math.exp(-lp[0])
    by = "top_k" if n == p["top_k"] else "top_p" if p["top_p"] < 1 else "min_p"       # which filter made the cut is not shown; it only chooses the name of the last place
    return dict(order=[t for t, _ in live], w=w, lp=lp, upto=upto, sure=n, maybe=n, open=not whole, before=n + (by == "top_p"), by_min_p=n if by == "min_p" else n + 1, high=upto[n] + out)


def examine(job):
    """One answer: the sums that add up over a group."""
    a, p = job; fit = [0.0] * pc.PLACES; R = dict(steps=len(a["steps"]), used=0, unread=0, outside=0, open=0, due=Counter(), came=Counter(), fit=fit); old = {}; was = None
    for step in a["steps"]:
        token = step[0]; v = law(step, a["cut"], p)
        if v is None: R["unread"] += 1
        else:
            R["used"] += 1; R["open"] += v["open"]; R["outside"] += step[1] <= pm.GONE or token not in v["order"] and not v["open"]
            if token in v["order"]: fit = list(map(pc.plus, fit, pc.places(token, [v], p, old, was)))
            for j, t in enumerate(v["order"]):
                q = -math.log(max(1 - v["w"][j] / v["high"], 1e-12))
                for key in [str(t)] + ["the least likely allowed token"] * (j == v["maybe"] - 1 and not v["open"] and j > 0) + ["any token already in the answer"] * (t in old): R["due"][key] += q; R["came"][key] += t == token
        old[token] = old.get(token, 0) + 1; was = token
    i = max(range(pc.PLACES), key=fit.__getitem__); R["fit"] = fit; R["each"] = [(pc.mean_e(fit), i, a["id"])]; return R


def judge(R, groups):
    """(log10 of the two evidences, the place that adds most, a token that never came or None)."""
    T = dict(due=Counter(), came=Counter(), fit=[0.0] * pc.PLACES, each=[])
    for r in R: T["fit"] = list(map(pc.plus, T["fit"], r["fit"])); T["each"] += r["each"]; T["due"].update(r["due"]); T["came"].update(r["came"])
    E = [pc.mean_e(x) / math.log(10) for x in (T["fit"], [e for e, _, _ in T["each"]])]; i = max(T["each"])[1] if E[1] > E[0] else max(range(pc.PLACES), key=T["fit"].__getitem__)
    never = [k for k, q in T["due"].items() if not T["came"][k] and q > pc.NEVER + math.log(groups)]; return E, i, max(never, key=T["due"].get) if never else None


def together(E): return pc.mean_e([x * math.log(10) for x in E], WEIGHTS) / math.log(10)


def text(c): return f"{c['endpoint']}, {c['value']}, {c['who']}, {c['near']}"


def verdicts(groups, more, run):
    """The state of every group. more(todo): fresh answers for the undecided groups; [] where the server gave none."""
    N = len(groups); bar = pc.bar(N); D = [[(a, c["p"]) for a in c["first"]] for c in groups]; it = iter(run(examine, [j for d in D for j in d])); T = Counter()

    def look(c, R):
        for k in ("steps", "used", "unread", "outside", "open"): T[k] += sum(r[k] for r in R)
        E, i, never = judge(R, N); c["E"] = [a + b for a, b in zip(c.get("E", [0.0, 0.0]), E)]; c["rounds"] = c.get("rounds", 0) + 1; e = together(E); both = together(c["E"]); c["high"] = max(c.get("high", -9), e, both)
        if never is not None: c["state"] = "wrong"; c["seen"] = f"{'token ' if never.isdigit() else ''}{never} is allowed, but never came"; return
        c["state"] = "wrong" if max(e, both) >= bar else "again" if both >= math.log10(pc.DOUBT) else "right"; c["seen"] = f"10^{max(e, both):.1f} to 1; most of all, {pc.in_words(i)}"
    for c, d in zip(groups, D): look(c, [next(it) for _ in d])
    for _ in range(2, pc.ROUNDS + 1):
        todo = [c for c in groups if c["state"] == "again"]
        if not todo: break
        for c, A in zip(todo, more(todo)):
            if not A: c["state"] = "right"; continue
            c.setdefault("later", []).append(A); look(c, list(run(examine, [(a, c["p"]) for a in A])))
    for c in groups: c["state"] = "right" if c["state"] == "again" else c["state"]      # suspicious to the end, but not above the bar
    return T, bar


def report(groups, T, bar, extra, out, say):
    bad = [c for c in groups if c["state"] == "wrong"]; r = dict(extra, accused=bool(bad), groups=len(groups), bar=bar, highest_right=max([c["high"] for c in groups if c["state"] != "wrong"], default=0), **T, wrong=[dict(group=text(c), seen=c["seen"], rounds=c["rounds"]) for c in bad])
    if out: json.dump(r, open(os.path.join(out, "count.json"), "w"), indent=1)
    say(f"{'WRONG in ' + str(len(bad)) + ' of' if bad else 'nothing wrong in'} {len(groups)} groups; {T['steps']:,} tokens, {T['used']:,} counted against their own chances after the filters, {T['unread']:,} rows that are no set of chances; bar 10^{bar:.1f}, highest group not accused 10^{r['highest_right']:.1f}")
    for c in bad[:6]: say(f"  {text(c)[:90]} | {c['seen']}")
    if T["outside"]: say(f"  note, not counted here: {T['outside']} tokens came that their own row calls dropped")
    return r


def count(server, prompts, D, conf, out, tokens, room=None, run=map, say=print):
    t0 = time.time(); ask = pm.Asker(server, prompts); ask.room = room or ask.room; D = None if D is None else {**pc.API, **D}; pc.ENDPOINTS.pop("generate", None)
    picks, known, _, good, lost, _, closed = pc.prepare(ask, D, conf); P, F, near, seeds = pm.cells(ask, D, picks, known, good, closed, False); few = ask.room < pc.ONCE; plan = P + F; asked = lambda: sum(len(a["steps"]) for c in plan + ask.extra for a in c.get("answers", []))
    for i, c in enumerate(plan): c.update(group=i, n=(pc.FEW if few else pc.N)["sampled"]); c.update({} if c["value"] == "min_tokens" else dict(length=pc.LENGTH["sampled"]))
    for i, c in enumerate(near + seeds): c.update(group=f"n{i}", n=5, length=70)
    passes = 0; say(f"prepared: {len(plan)} groups, {time.time() - t0:.0f} s", flush=True) if say is print else None
    while passes < PASSES and asked() < tokens:                                 # the neighbours of all passes are judged too, as in the path check
        before = asked(); passes += 1
        for kind, cells in pc.in_waves([c for c in plan if "refused" not in c]): ask.rounds(kind, cells, near + seeds)
        say(f"pass {passes}: {asked():,} tokens, {time.time() - t0:.0f} s", flush=True) if say is print else None
        if asked() == before: break
    groups = [c for c in plan + ask.extra if c.get("answers")]; first = asked(); seconds = time.time() - t0

    def more(todo):
        new = []
        for c in todo: near_ = c["near"] if c["near"] in pc.NEAR else "late"; new.append(dict({k: c[k] for k in ("endpoint", "who", "value", "mode", "sent", "length", "p")}, group=c["group"], near=near_, n=min(len(c["first"]), 24 * passes)))
        ask.extra = []
        for kind, cells in pc.in_waves(new): ask.rounds(kind, cells, near + seeds)
        return [c.get("answers", []) for c in new]
    for c in groups: c["first"] = c["answers"]; c["near"] = c["near"] if c["near"] in pc.NEAR else str(c["group"])
    T, bar = verdicts(groups, more, run); dead = [c for c in plan if c.get("refused")]
    r = report(groups, T, bar, dict(tokens=first, passes=passes, asked=seconds, seconds=time.time() - t0, not_tested=lost + [f"{text(c)}: {c['refused'][:160]}" for c in dead]), out, say)
    with gzip.open(os.path.join(out, "count-answers.json.gz"), "wt", compresslevel=1) as f: json.dump([dict({k: c[k] for k in ("endpoint", "who", "value", "near", "group")}, p={k: c["p"][k] for k in pc.API}, first=c["first"], later=c.get("later", [])) for c in groups], f, default=list)
    return r


def again(folder, run):
    G = json.load(gzip.open(os.path.join(folder, "count-answers.json.gz"), "rt")); old = json.load(open(os.path.join(folder, "count.json"))); later = {id(c): iter(c.pop("later")) for c in G}
    T, bar = verdicts(G, lambda todo: [next(later[id(c)], []) for c in todo], run); r = report(G, T, bar, {}, None, lambda *x: None); same = r["accused"] == old["accused"] and [x["group"] for x in r["wrong"]] == [x["group"] for x in old["wrong"]]
    print(f"{folder}: {'ACCUSED' if r['accused'] else 'not accused'}, {'as on the server' if same else 'NOT as on the server'}"); return not same


def main():
    a = argparse.ArgumentParser(); a.add_argument("step", choices=("count", "again")); a.add_argument("folders", nargs="*"); [a.add_argument("--" + x) for x in ("url", "defaults", "out")]; [a.add_argument("--" + x, type=int) for x in ("tokens", "at-once")]; a.add_argument("--processes", type=int, default=8); a = a.parse_args()
    with ProcessPoolExecutor(a.processes) as pool:
        run = lambda f, J: pool.map(f, J, chunksize=4)
        if a.step == "again": return int(any([again(f, run) for f in a.folders]))
        s = pc.Client(a.url); conf = s.model_files() or {}; D = json.load(open(a.defaults)) if a.defaults else conf; D = {k: v for k, v in D.items() if k in pc.API and v is not None}; os.makedirs(a.out, exist_ok=True)
        prompts = [l.strip() for l in open(os.path.join(H, "..", "kit", "prompts.txt"), encoding="utf-8") if l.strip()]; r = count(s, prompts, D, conf, a.out, a.tokens, a.at_once, run); print(f"{r['seconds']:.0f} s ({r['asked']:.0f} s to ask), {r['passes']} passes"); return int(r["accused"])


if __name__ == "__main__": sys.exit(main())
