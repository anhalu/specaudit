#!/usr/bin/env python3
"""Which value is behind the accusations of check.py? Reads its check.json, asks the same server again, and names causes.
    cause.py http://127.0.0.1:8000 --page check_out [--out cause_out] [--tokenizer FOLDER] [--at-once N] [--seed N]
check.py says for each group of requests whether the answers fit; one lost value makes many groups wrong, and the page can print another value than the lost one. Here each accused group is asked again with fresh requests, and then with
fewer values. Everything is judged by the rule of check.py for the rows (check.judge and check.verdict, unchanged; this file only decides what to ask).

THE RULE, for each accused group. "Alone" means without other requests; an undecided answer is asked again, up to three times in all.
 1 As sent, and if that is not wrong, a second time. Wrong neither time: RIGHT WHEN ASKED AGAIN, and nothing is concluded. It does not take the accusation back: a fault that comes only now and then looks like this, and so does a lost value that shows in few tokens.
 2 The defaults. A request that sets nothing (greedy: only temperature 0) is asked at the same endpoint. If it is wrong, a DEFAULT is behind it. Every set of defaults is
   taken as lost and compared with the same answers; a default is named if it is in every set that they leave open, and the request is right with one of these sets at neutral. If they rule out all sets: named if the request becomes right with exactly
   one default at neutral and stays wrong with each other one. All later requests set a named default to neutral.
 3 The values of the group. A value is NAMED when
     a) the request that sets nothing (or, if too few of its tokens can be judged, sets the defaults, or one of them, to neutral) is right, and is wrong as soon as this one value is sent, or
     b) the wrong answers fit if this value was lost (the default holds instead), are ruled out for each other value of the group and each default it leaves out taken as lost, and the group is right without it.
   In a) the page also says whether the answers fit a lost value ("looks lost"; a value that is only a little off can look the same) or not ("is applied wrongly"), and which defaults have to be on for it (without any one of them it is right). A named value is taken out and the rest is asked again, until it is right.
 4 Right alone, wrong beside other requests: then the request that sets nothing is asked beside them. If that is wrong too, a value of a NEIGHBOUR reaches it; it is asked beside one kind of neighbour at a time, and the value is named if exactly one kind does it. If none does it at
   this endpoint, the one kind that did it at another endpoint of this page is taken over, if there is exactly one; the page counts such groups apart from the explained ones.
   A value of the group itself is blamed for a fault that shows only beside other requests only if the request that sets nothing stays right beside them at every judged endpoint, greedy and sampled, with all three kinds of neighbours.
 5 A group that becomes right only without one single value counts as explained if that value was named at the same endpoint by 3 for another group. This names nothing new.
 "Right" counts only if at least 100 tokens could be judged (a fifth, if there are fewer than 500); otherwise it proves nothing.
 Everything else is NOT SETTLED, and the page says which removals make the group right. That alone is no proof: a value can make a defect visible without being its cause (top_p 1 shows that top_k -1 was lost).
 A value that means the same whether it is sent or left out is not tried: its loss would change nothing.

HOW SURE. A named value always rests on an accusation in fresh requests, which a right server gets with a chance of at most 1 in 1,000 for all requests of this page together (check.py's rule for rows, for at most %d kinds of requests). That bounds the
naming of a value on a server where nothing is wrong with it only if the request that sets nothing is truly right. It can look right and be wrong: a lost default that hardly shows. The guard: if the answers fit a lost default as well, nothing is named. This
second way has no computed bound.
NOT DONE: comparisons of the text (endpoints without rows), beam search, draws. They are counted on the page, not explained.
Exit code: 0 every accused group is explained or its value taken over from another endpoint, 1 something is left (not settled, right when asked again, not asked), 2 it did not run."""
import argparse, json, math, multiprocessing, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import check as K
MOST = 200; __doc__ = __doc__.replace("%d", str(MOST))      # kinds of requests on one page; the bar of check.verdict grows with it
API = K.API; neutral = lambda n: -1 if n == "top_k" else API[n]
show = lambda s: ", ".join(f"{k} {'[list]' if isinstance(v, (list, dict)) else v}" for k, v in s.items()) or "nothing set"


class Full(Exception): pass


class Bench:
    """Asks one kind of request and judges it; each kind once."""

    def __init__(self, ask, D, picks, known, beside, size, run, say): self.a = ask; self.D = D; self.picks = picks; self.known = known; self.beside = beside; self.size = size; self.run = run; self.say = say; self.done = {}; self.first = []; self.others = [f["p"] for f in beside]

    def case(self, e, near, mode, kind, sent, only=None):
        kind = "n" if "n" in sent else "thinking_token_budget" if "thinking_token_budget" in sent else kind if kind == "min_tokens" else "nothing"
        return dict(endpoint=e, who="request", value=kind, near=near, mode=mode, sent=sent, only=only, n=K.N[mode] if self.a.room >= K.ONCE else 2 * K.FEW[mode], length=K.BUDGET + K.SLACK + 12 if kind == "thinking_token_budget" else K.MIN + 20 if kind == "min_tokens" else K.LENGTH[mode])

    def key(self, c): return json.dumps([c[k] for k in ("endpoint", "near", "mode", "value", "only")] + [sorted(c["sent"].items(), key=lambda x: x[0])])

    def again(self, cases):
        """A second fresh try for cases that were not wrong; the later answer holds. Both tries count for MOST."""
        for k in dict.fromkeys(self.key(c) for c in cases):
            if self.done[k]["state"] in ("right", "thin"): self.first.append(self.done.pop(k))
        return self.ask(cases)

    def ask(self, cases):
        """The cases with their state. Those asked before are not asked again."""
        key = self.key; new = {}
        for c in cases:
            if key(c) not in self.done: new.setdefault(key(c), c)
        if len(self.done) + len(self.first) + len(new) > MOST: raise Full(f"more than {MOST} kinds of requests")
        for i, (k, c) in enumerate(new.items()): c.update(group=f"c{len(self.done) + len(self.first) + i}", raw=[], parts=[0.0] * 3, rounds=[], used=0, rows=0, state="again")
        for turn in range(K.ROUNDS):
            todo = [c for c in new.values() if c["state"] == "again"]; fresh = [{**{k: c[k] for k in ("endpoint", "who", "value", "near", "mode", "sent", "n", "length", "group")}, "p": K.holds(c["sent"], self.D, self.picks, self.known)} for c in todo]; self.a.extra = []
            for near, part in K.in_waves([x for c, x in zip(todo, fresh) if c["only"] is None]): self.a.rounds(near, part, self.beside)
            for c, x in zip(todo, fresh):
                if c["only"] is not None: self.a.rounds(c["near"], [x], [self.beside[c["only"]]])
            for c, x in zip(todo, fresh): self.settle(c, x, turn)
        self.done.update(new)
        for c in new.values(): self.say(f"{c['group']} {c['endpoint']}, {c['mode']}, {c['near']}{'' if c['only'] is None else ' ' + self.beside[c['only']]['value']}: {show(c['sent'])}: {c['state']}")
        return [self.done[key(c)] for c in cases]

    def one(self, *x, **y): return self.ask([self.case(*x, **y)])[0]

    def settle(self, c, x, turn):
        if "refused" in x: c.update(state="not tested", seen=x["refused"]); return
        raw = [dict(a) for a in x["answers"]]; K.judge(x, self.D, self.others, self.a, self.size, self.run)      # the judge turns token numbers into text at Responses, so a copy is kept
        if x["not"]: c.update(state="not tested", seen=x["not"]); return
        x["state"], x["seen"], x["what"], _ = K.verdict(x, MOST); c["raw"] += raw; c["parts"] = P = [a + b for a, b in zip(c["parts"], x.get("parts", [0.0] * 3))]; c["rounds"].append((x["state"], x["seen"], x["what"])); c.update(seen=x["seen"], what=x["what"]); both = K.together(P); c["used"] += x["R"]["used"]; c["rows"] += x["R"]["rows"]
        if x["state"] == "wrong" and turn == 0 and K.lonely(x, MOST): c["state"] = "again"; return                                         # all of it in one answer: it has to show again
        if x["state"] == "wrong" and (x["R"]["bad"] or K.enough(x["R"]) or turn == 0): c["state"] = "wrong"
        elif c["mode"] == "greedy": c["state"] = "right"
        else: c["state"] = "wrong" if both >= K.bar(MOST) else "again" if both >= math.log10(K.DOUBT) and turn < K.ROUNDS - 1 else "right"
        if c["state"] == "right" and not enough(c, c["used"], c["rows"]): c.update(state="thin", seen=f"only {c['used']} of {c['rows']} tokens could be judged")

    def fits(self, c, sent):
        """Do the answers of this case fit another request? "right": nothing speaks against it; "wrong": ruled out; "again": undecided; "thin": too few tokens can be judged."""
        x = {**{k: c[k] for k in ("endpoint", "who", "value", "near", "mode", "n", "length", "group")}, "sent": sent, "p": K.holds(sent, self.D, self.picks, self.known), "answers": [dict(a) for a in c["raw"]]}
        if x["p"]["temperature"] == 0 != K.holds(c["sent"], self.D, self.picks, self.known)["temperature"]: return "wrong"
        x["mode"] = "sampled" if x["p"]["temperature"] else "greedy"; K.judge(x, self.D, self.others, self.a, self.size, self.run)
        state = "thin" if x["not"] else K.verdict(x, MOST)[0]; return "thin" if state == "right" and not enough(x, x["R"]["used"], x["R"]["rows"]) else state


class Search:
    def __init__(self, B, closed, ends): self.B = B; self.ends = ends; self.D = B.D; self.closed = closed; self.causes = {}; self.R = {}; self.bases = {}; self.near_ = {}; self.broken = set(); self.guilty = set(); self.taken = set()

    def name(self, value, how, e, group, proof, needs=""):
        if value in K.LISTS and not how.startswith("reaches"): how = how.replace("looks lost, or is applied wrongly", "looks lost").replace("is applied wrongly", "looks lost").replace("looks lost", "looks lost, at least in part")      # answers that keep a list or a length in part fit its loss as well
        c = self.causes.setdefault((value, how), dict(value=value, how=how, endpoints=[], groups=[], proof=[], needs=[]))
        for k, v in (("endpoints", e), ("groups", group), ("proof", proof), ("needs", needs)):
            if v and v not in c[k]: c[k].append(v)
        return value, how

    def p(self, sent): return K.holds(sent, self.D, self.B.picks, self.B.known)

    def without(self, sent, v): return {k: x for k, x in sent.items() if k != v}

    def base(self, e, mode, kind="nothing"):
        """The request that sets nothing but the neutral values of defaults found lost, alone: its case, or None if it stays wrong for a reason that was not found."""
        key = e, mode, kind
        if key in self.bases: return self.bases[key]
        R = self.R.setdefault(e, {}); start = {"temperature": 0} if mode == "greedy" else {}; B = self.B; c = B.one(e, "alone", mode, kind, {**start, **R})
        if c["state"] == "wrong":
            left = [n for n in API if self.D[n] != API[n] and n not in c["sent"] and self.p({**c["sent"], n: neutral(n)}) != self.p(c["sent"])]; off = lambda U: {**c["sent"], **{n: neutral(n) for n in U}}; sure = (); how = "the default looks lost"; gone = ()
            X = {U: B.fits(c, off(U)) for k in range(1, len(left) + 1) for U in combinations(left, k)}; alive = [U for U in X if X[U] != "wrong"]      # every set of defaults that may be lost; what is in all sets that the answers leave open is lost
            both = set.intersection(*map(set, alive)) if alive else set()
            for U in sorted(alive, key=lambda U: (X[U] != "right", len(U))) if both else []:
                if B.one(e, "alone", mode, kind, off(U))["state"] == "right": sure = sorted(both); gone = U; break
            if not alive and left:
                Y = B.ask([B.case(e, "alone", mode, kind, off([n])) for n in left]); ok = [n for n, x in zip(left, Y) if x["state"] == "right"]
                if len(ok) == 1 and all(x["state"] == "wrong" for n, x in zip(left, Y) if n != ok[0]): sure = gone = (ok[0],); how = "the default is applied wrongly"
            if sure:
                perhaps = [n for n in gone if n not in sure]; [self.name(n, how, e, "", f"{e}: a request that leaves it out is wrong, and right with {show({n: neutral(n) for n in gone})}" + f"; {', '.join(perhaps)} may be lost too" * bool(perhaps)) for n in sure]
                R.update({n: neutral(n) for n in gone}); self.bases = {k: v for k, v in self.bases.items() if k[0] != e}; return self.base(e, mode, kind)
            if mode == "greedy" and not left and (s := self.base(e, "sampled")) and B.fits(c, self.without(c["sent"], "temperature")) == "right": self.name("temperature", "looks lost", e, "", f"{e}: a request with temperature 0 is wrong, and its answers fit the temperature of the server")
            self.broken.add((e, mode))
        self.bases[key] = c if c["state"] == "right" else None; return self.bases[key]

    def written(self, e, mode):
        """Is a request right that writes out all defaults? If not, sending anything at all may be the fault, and rule a) names nothing."""
        s = {n: v if n != "top_k" or v else -1 for n, v in self.D.items() if (e, n) not in self.closed}; s.update(self.R.get(e, {})); s.update({"temperature": 0} if mode == "greedy" else {}); return self.B.one(e, "alone", mode, "nothing", s)["state"] != "wrong"

    def sent_alone(self, e, near, mode, kind, sent, v):
        """Rule a): (how, proof, needs) if this value alone makes the request that sets nothing wrong."""
        B = self.B; k = kind if v == "min_tokens" else "nothing"; b = self.base(e, mode, k); more = {"n": sent["n"]} if "n" in sent and v != "n" else {}
        if (e, mode) in self.broken or not self.written(e, mode): return None
        if b is None:                                                           # nothing set, but too few tokens can be judged: with all defaults at neutral every token can
            N = [n for n in API if self.D[n] != API[n] and not (n == "temperature" and mode == "greedy")]; b = None
            for U in [N] + [[n] for n in N] * (len(N) > 1):                      # one default at a time as well: a server that drops "off" for one of them is wrong with all
                x = B.one(e, "alone", mode, k, {**({"temperature": 0} if mode == "greedy" else {}), **self.R.get(e, {}), **{n: neutral(n) for n in U}})
                if x["state"] == "right": b = x; break
            if b is None: return None
        if near != "alone" and B.one(e, near, mode, "nothing", b["sent"])["state"] != "right": return None
        for extra in [{}] + [more] * bool(more):
            if extra and B.one(e, near, mode, "nothing", {**b["sent"], **extra})["state"] != "right": return None
            s = {**b["sent"], **extra, v: sent[v]}; c = B.one(e, near, mode, kind if v == "min_tokens" else "nothing", s)
            if c["state"] != "wrong": continue
            lost = B.fits(c, self.without(s, v)) if v != "n" else "wrong"; left = [n for n in API if self.D[n] != API[n] and n not in s and self.p({**s, n: neutral(n)}) != self.p(s)]
            if any((x := B.fits(c, {**s, n: neutral(n)})) in ("right", "thin") or x == "again" and lost != "right" for n in left): return None      # a lost default would explain it as well
            needs = [n for n in left if B.one(e, near, mode, c["value"], {**s, n: neutral(n)})["state"] == "right"] if lost == "wrong" else []
            where = " in the later answers of a request with n above 1" * bool(extra) + " beside other requests" * (near != "alone")
            return {"right": "looks lost", "wrong": "is applied wrongly"}.get(lost, "looks lost, or is applied wrongly") + where, f"{e}: a request with {show(b['sent'])} is right; with {v} added{where} it is wrong ({c['seen']})", " and ".join(needs) + (" are on" if len(needs) > 1 else " is on") if needs else ""
        return None

    def own(self, e, near, mode, kind, sent, group):
        """The causes among the values of a group that is wrong; ("explained", causes) or ("not settled", why)."""
        B = self.B; named = []; cur = dict(sent)
        for _ in range(6):
            c = B.one(e, near, mode, kind, cur)
            if c["state"] != "wrong": return ("explained", named) if named else ("not settled", "it is right with the lost defaults set to neutral, but no default was named")
            V = [v for v in cur if not (v == "temperature" and mode == "greedy") and (v == "n" or v not in self.R.get(e, {}) and self.p(self.without(cur, v)) != self.p(cur))]; hits = []
            for v in V:
                x = self.sent_alone(e, near, mode, kind, cur, v)
                if x: hits.append(v); named.append(self.name(v, x[0], e, group, x[1], x[2]))
            if not hits and (e, mode) not in self.broken:                       # rule b): the losses of the group's values and of the defaults it leaves out, against each other
                H = {v: self.without(cur, v) for v in V if v != "n"}; left = [n for n in API if self.D[n] != API[n] and n not in cur and self.p({**cur, n: neutral(n)}) != self.p(cur)]; H.update({n: {**cur, n: neutral(n)} for n in left})
                X = {v: B.fits(c, s) for v, s in H.items()}; ok = [v for v, x in X.items() if x == "right"]
                if len(ok) == 1 and all(x == "wrong" for v, x in X.items() if v != ok[0]) and B.one(e, near, mode, kind, H[ok[0]])["state"] == "right":
                    v = ok[0]
                    if v in left: named.append(self.name(v, "the default looks lost", e, group, f"{e}: the answers of a group that leaves it out fit a lost default and no other lost value; with {v} {neutral(v)} the group is right")); self.R[e][v] = neutral(v); self.bases = {k: x for k, x in self.bases.items() if k[0] != e}; cur[v] = neutral(v); continue
                    hits = [v]; named.append(self.name(v, "looks lost", e, group, f"{e}: with {show({v: cur[v]})} the answers fit a lost {v} and no other lost value; without it the group is right"))
            if not hits:
                cure = [v for v, x in zip(V, B.ask([B.case(e, near, mode, kind, self.without(cur, v)) for v in V])) if x["state"] == "right"]
                known = [k for k, c in self.causes.items() if [k[0]] == cure and e in c["endpoints"] and not k[1].startswith(("the default", "reaches"))]
                if known: named.append(known[0]); return "explained", named      # rule 5: names nothing new
                return "not settled", (f"besides {some(named)}: " if named else "") + (f"right without {' or without '.join(cure)}, which alone is no proof" if cure else "no single value makes it right when it is left out") + f" ({c['seen']})"
            for v in hits: cur = self.without(cur, v); cur.update({v: self.R[e][v]} if v in self.R.get(e, {}) else {})
        return "not settled", "still wrong after six rounds"

    def neighbour(self, e, mode, near):
        """The value of another request that reaches one that sets nothing; None if none is named; "" if that request is right beside the others."""
        B = self.B; key = e
        if self.near_.get(key): return self.near_[key]
        hit = None
        for m in dict.fromkeys((mode, "greedy", "sampled")):
            b = self.base(e, m)
            if b and B.one(e, near, m, "nothing", b["sent"])["state"] == "wrong": hit = b; break
        if not hit: return ""
        for m in dict.fromkeys((hit["mode"], "greedy", "sampled")):
            b = self.base(e, m)
            if not b: continue
            C = [(i, x) for i in range(len(B.beside)) for x in dict.fromkeys((near, "early"))]; X = B.ask([B.case(e, x, m, "nothing", b["sent"], i) for i, x in C]); bad = {i for (i, _), x in zip(C, X) if x["state"] == "wrong"}
            self.guilty |= {B.beside[i]["value"] for i in bad}
            if len(bad) == 1: v = B.beside[bad.pop()]["value"]; self.near_[key] = v; self.taken.discard(e); return v
            if bad: return None
        if len(self.guilty) == 1: self.taken.add(e); return next(iter(self.guilty))      # the screen was silent here: the one kind that did it at another endpoint
        return None

    def leak(self):
        """Is a request that sets nothing wrong beside others, at any judged endpoint, in either mode, with any kind of neighbours? Where, or ""."""
        C = [(e, m, b, near) for e in self.ends for m in ("sampled", "greedy") for b in [self.base(e, m)] if b for near in ("early", "end", "late")]; X = self.B.ask([self.B.case(e, near, m, "nothing", b["sent"]) for e, m, b, near in C])
        return next((f"{e}, {m}" for (e, m, _, _), x in zip(C, X) if x["state"] == "wrong"), "")

    def group(self, g):
        """One accused group: (state, causes or words)."""
        B = self.B; e, mode = g["endpoint"], g["mode"]; near = g["near"] if g["near"] != "-" else g["group"].split("-")[1]; kind = g["value"]; c = B.one(e, near, mode, kind, g["sent"])
        if c["state"] == "not tested": return "not asked", c["seen"]
        if c["state"] != "wrong": return "not repeated", "beside other requests" if near != "alone" else "alone"
        self.base(e, "sampled"); self.base(e, "greedy"); R = self.R[e]; full = {**{n: v for n, v in R.items() if n not in g["sent"]}, **g["sent"]}; added = [n for n in full if n not in g["sent"]]; defaults = [k for k in self.causes if k[0] in added and k[1].startswith("the default")]
        alone = near == "alone" or B.one(e, "alone", mode, kind, g["sent"])["state"] == "wrong"
        if alone:
            if ("temperature", "looks lost") in self.causes and mode == "greedy" and self.base(e, "greedy") is None and B.fits(c, self.without(g["sent"], "temperature")) == "right": return "explained", [("temperature", "looks lost")]
            if defaults and B.one(e, "alone", mode, kind, full)["state"] != "wrong": [self.causes[k]["groups"].append(g["group"]) for k in defaults]; return "explained", defaults
            return self.own(e, "alone", mode, kind, full, g["group"])
        v = self.neighbour(e, mode, near)
        if v: return "explained", [self.name(v, "reaches other requests", e, g["group"], f"{e}: a request that sets nothing is right alone, and wrong beside " + (f"all kinds of neighbours together, but beside none alone; {v} is taken over from another endpoint, not shown here" if e in self.taken else f"requests with {v}"))]
        if v is None: return "not settled", "a request that sets nothing is wrong beside other requests too, but beside none of the kinds of neighbours alone, or beside several"
        where = self.leak()
        if where: return "not settled", f"right alone, wrong beside other requests; a value of another request reaches some requests of this server ({where}), so no value of this group is blamed"
        return self.own(e, near, mode, kind, full, g["group"])


def enough(c, used, rows): return used >= (100 if rows >= 500 else rows / 5)      # "right" from fewer judged tokens than this proves nothing


some = lambda named: ", ".join(dict.fromkeys(v for v, _ in named))


def taken(C, g):
    """Is this explained group only taken over: every cause a neighbour's value that was not shown at the group's own endpoint?"""
    def one(k): P = [p for c in C if [c["value"], c["how"]] == list(k) for p in c["proof"] if p.startswith(g["endpoint"] + ":")]; return any("taken over" in p for p in P) and not any("wrong beside requests with" in p for p in P)
    return g["state"] == "explained" and bool(g["causes"]) and all(one(k) for k in g["causes"])


def page(C, result, texts, beam, seconds):
    """The lines of cause.txt. Printing only: nothing here changes a cause or the state of a group."""
    by = {}; [by.setdefault("taken over" if taken(C, r) else r["state"], []).append(r) for r in result]; over = {r["group"] for r in by.get("taken over", [])}; n = lambda s: len(by.get(s, []))
    L = [f"CAUSES: {len({c['value'] for c in C})} named. Of {len(result)} accused groups: explained {n('explained')}, taken over from another endpoint {n('taken over')}, not settled {n('not settled')}, right when asked again {n('not repeated')}, not asked {n('not asked')}; {seconds:.0f} s", ""]
    for c in sorted(C, key=lambda c: -len(c["groups"])):
        own, far = [g for g in c["groups"] if g not in over], [g for g in c["groups"] if g in over]
        L += [f"- {c['value']} {c['how']}{', only while ' + ' or '.join(c['needs']) if c['needs'] else ''}, at {', '.join(c['endpoints'])}. Explains {K.count(len(own), 'group')}: {', '.join(own) or '-'}" + (f". Taken over from another endpoint for {K.count(len(far), 'group')}: {', '.join(far)}" if far else ""), *(f"    {x}" for i, x in enumerate(c["proof"]) if not i or "taken over" in x)]
    if "not settled" in by: L.append(f"- NOT SETTLED ({len(by['not settled'])}): wrong again here, but no value is proven to be the cause:")
    for r in by.get("not settled", []) + by.get("not asked", []): L.append(f"  {r['state'].upper()}: {r['group']}, {r['text']}: {r['why']}")
    if "not repeated" in by: N = by["not repeated"]; L.append(f"- RIGHT WHEN ASKED AGAIN: {', '.join(r['group'] for r in N)}. Wrong on the page of check.py, not wrong in two fresh tries here; {sum(r['why'] != 'alone' for r in N)} of {len(N)} were asked beside other requests. No cause is claimed and the accusation stands: the fault may come only now and then, or show in few tokens.")
    if texts: L.append(f"- Not looked at here: {K.count(len(texts), 'comparison')} of the text ({'; '.join(texts[:3])}{'...' if len(texts) > 3 else ''})")
    if beam: L.append(f"- Not looked at here: beam search ({', '.join(g['group'] for g in beam)})")
    L += ["", f"A value is named when it alone turns a right request into a wrong one, or when the wrong answers fit its loss and no other. Chance that a page accuses a value through luck alone: at most 1 in 1,000. Not covered by that number: a lost default that hardly shows, so that the request without the value looked right. A value that would mean the same if it were lost was not tried, and nothing is known about endpoints without log-probabilities."]
    return L


def causes(server, prompts, J, out, run=map, say=print, room=None, seed=1):
    """J: check.json. Returns what cause.json holds."""
    t0 = time.time(); D = {**API, **J["defaults"]}; ask = K.Asker(server, prompts); ask.seed = seed; ask.room = room or ask.room; bad = [g for g in J["groups"] if g["state"] == "wrong"]; beam = [g for g in bad if g["value"] == "use_beam_search"]; bad = [g for g in bad if g not in beam]; T = J.get("text") or {}
    texts = [x["test"] for x in T.get("bad", [])] + [f"{e}, {m}: tokens outside allowed_token_ids" for e, m, n, k in T.get("lists", []) if k]; result = []; S = None; full = ""
    if bad:
        picks, known, budget, good, lost, ref, closed = K.prepare(ask, D, server.model_files(), J["picks"]); size = K.scale(ask, ref, "completions" in good); beside = [dict(f, group=f"n{i}") for i, f in enumerate(K.neighbours(picks, D, known))]
        beside = [f for f in beside if f["endpoint"] in good and not any((f["endpoint"], v) in closed for v in f["value"].split(" and "))]; B = Bench(ask, D, picks, known, beside, size, run, say); S = Search(B, closed, good); say(f"plain answers: {time.time() - t0:.0f} s")
        near = lambda g: g["near"] if g["near"] != "-" else g["group"].split("-")[1]
        sent = lambda: [B.case(g["endpoint"], near(g), g["mode"], g["value"], g["sent"]) for g in bad]      # as sent, those with neighbours together
        try: B.ask(sent()); B.again(sent())
        except Full as x: full = str(x)
        later = []; todo = [(0, g) for g in sorted(bad, key=lambda g: (len(g["sent"]), g["near"] != "alone"))]
        for turn, g in chain(todo, ((1, g) for g in later)):                    # those not settled are looked at a second time with what the others showed; the answers are kept, so hardly anything is asked again
            try: state, x = ("not asked", full) if full else S.group(g)
            except Full as y: full = str(y); state, x = "not settled", full
            if state == "not settled" and turn == 0 and not full: later.append(g); continue
            result.append(dict(group=g["group"], endpoint=g["endpoint"], text=g["text"], state=state, causes=[list(k) for k in dict.fromkeys(x)] if state == "explained" else [], why="" if state == "explained" else x)); say(f"{time.time() - t0:.0f} s, {g['group']} {g['text'][:90]}: {state} {x}")
    C = []
    for k, c in (S.causes if S else {}).items(): c["groups"] = [r["group"] for r in result if list(k) in r["causes"]]; C.append(c)
    L = page(C, result, texts, beam, time.time() - t0)
    asked = [{k: c[k] for k in ("group", "endpoint", "near", "mode", "sent", "only", "state", "rounds")} for c in (S.B.first + list(S.B.done.values()) if S else [])]; r = dict(program="cause.py 1.0", seconds=round(time.time() - t0, 1), seed=seed, causes=C, groups=result, asked=asked, requests=len(ask.log), tokens=sum(len(a["steps"]) for c in (S.B.first + list(S.B.done.values()) if S else []) for a in c["raw"]), text="\n".join(L))
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "cause.txt"), "w", encoding="utf-8").write(r["text"] + "\n"); json.dump(r, open(os.path.join(out, "cause.json"), "w", encoding="utf-8"), indent=1); return r


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("url"); a.add_argument("--page", required=True, help="check.json of check.py, or its folder"); a.add_argument("--out", default="cause_out"); a.add_argument("--tokenizer"); a.add_argument("--chat-encoding"); a.add_argument("--at-once", type=int)
    a.add_argument("--seed", type=int, help="other prompts; default: the seed of the page + 500"); a.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.txt")); a.add_argument("--processes", type=int, default=min(16, os.cpu_count() or 1)); a = a.parse_args()
    f = os.path.join(a.page, "check.json") if os.path.isdir(a.page) else a.page; J = json.load(open(f, encoding="utf-8")); seed = a.seed or (J.get("seed") or 1) + 500
    if J.get("defaults") is None: raise RuntimeError("the page was made without the server's defaults; run check.py with --defaults first")
    try: s = K.Client(a.url, tokenizer=a.tokenizer, encoding=a.chat_encoding)
    except RuntimeError: s = K.Client(a.url, engine="vllm", tokenizer=a.tokenizer, encoding=a.chat_encoding)
    P = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip()]; k = (seed - 1) * 37 % len(P)
    with ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("spawn")) as pool: r = causes(s, P[k:] + P[:k], J, a.out, pool.map, lambda x: print(x, file=sys.stderr, flush=True), a.at_once, seed)
    print(r["text"]); return int(any(g["state"] != "explained" for g in r["groups"]))


if __name__ == "__main__":
    try: sys.exit(main())
    except Exception as e: import traceback; traceback.print_exc(); print("No causes were looked for:", type(e).__name__, e, file=sys.stderr); sys.exit(2)
