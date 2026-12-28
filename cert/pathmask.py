#!/usr/bin/env python3
"""The engine's own sampling mask as a test: does the set of tokens that vLLM says it kept equal the set that the declared values keep? Token by token, no statistics. A rival of kit/pathcheck.py; it uses the request plan of that program.

    python3 pathmask.py check --url URL [--defaults d.json] --out folder [--few]        python3 pathmask.py speed --off URL --on URL --out folder

THE RULE, fixed before any labelled answer existed.
The server runs with --return-sampling-mask --logprobs-mode processed_logprobs --enable-scale-out (vLLM refuses the first without the second). So the rows of an answer are values AFTER penalties, temperature and filters, and the row BEFORE them is
asked again: the prompt with the answer behind it goes back with prompt_logprobs=20, which vLLM never filters. Three readings, each with its own verdict:
  mask    only /inference/v1/generate returns it: the whole set of kept tokens of each step;
  rows    all endpoints with token ids: the kept tokens among the 20 best processed values (a dropped token has -9999). The whole set if at least one of the 20 was dropped;
  values  the same rows: temperature times the distance between two kept tokens must be their distance after bias and penalties.
Rounding: the row asked again is not computed in the same batch. drift = half of the largest spread, within one row, of the differences between a processed row of a neutral request (temperature 1, no filter, no penalty; so nothing is changed) and the same row asked again, over all plain
answers (a shift of the whole row changes nothing that is judged); every score is then uncertain by margin = 1.5 x drift, at least 0.02. A token is judged only if it stays, or falls, for ALL scores within the margin; the others are beside a cut and are left out. For `values` a distance may be off by two margins.
A repetition penalty needs the size of the scores before normalization; it is measured with neutral requests that change only this penalty, and widened by a factor of 1.5 on both sides; a token is judged only if all sizes agree.
Verdict: ONE judged token on the wrong side, or one distance beyond two margins, accuses the group (endpoint, who sets the value, value, neighbours). A margin above 1 means: not judged at all, exit code 2.
Not asked, because this server refuses it: greedy requests, requests without top_k (a neutral top_k is sent as 1,000,000), beam search. Not asked, because it returns no token ids: Responses. thinking_token_budget is left out."""
import argparse, gzip, json, math, os, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "kit")); import pathcheck as pc
ALL = 1_000_000; GONE = -9000; NEUTRAL = {**pc.API, "top_k": ALL}; FLOOR = 0.02; SAFETY = 1.5; WIDEN = 1.5; MOST = 1.0
pc.ENDPOINTS.pop("responses", None); pc.ENDPOINTS["generate"] = "/inference/v1/generate"; LEGAL = pc.legal
FILTERS = [dict(top_p=0.9, min_p=0.05), dict(temperature=0.7, top_p=0.95, min_p=0.1), dict(temperature=1.2, top_p=0.8, min_p=0.03, top_k=40), dict(top_p=0.6, min_p=0.15, top_k=12)]


def legal(c, D, budget, closed=()):
    """What this server can be asked: no greedy request, and defaults only where the endpoint has any (generate takes SamplingParams as they are)."""
    e, who, value, near, mode = c
    return mode == "sampled" and value != "thinking_token_budget" and (value, who) != ("temperature", "off") and (e != "generate" or who == "request") and LEGAL(c, D, budget, closed)


pc.legal = legal


class Asker(pc.Asker):
    def build(self, c, start, stagger):
        g = c["endpoint"] == "generate"; out = []
        for (at, path, b), metas in super().build(dict(c, endpoint="completions") if g else c, start, stagger):
            if b.get("temperature") == 0: b["temperature"] = 1.0                # only the plain answers of prepare() ask for this
            if "top_k" in b and b["top_k"] <= 0: b["top_k"] = ALL
            if g:
                ids = b.pop("prompt"); n = b.pop("max_tokens"); [b.pop(k) for k in ("return_tokens_as_token_ids", "logprobs")]; top = {k: b.pop(k) for k in ("model", "request_id")}
                b = dict(top, token_ids=ids, sampling_params=dict(b, max_tokens=n, logprobs=pc.SHOWN)); path = pc.ENDPOINTS["generate"]
            out.append(((at, path, b), [dict(m, cut=False if g else m["cut"]) for m in metas]))
        return out

    def read(self, e, r, metas):
        if e != "generate" or isinstance(r, Exception): return super().read(e, r, metas)
        out = []
        for c, m in zip(r["choices"], metas):
            steps = [[x["token_id"], x["logprob"], [[t["token_id"], t["logprob"]] for t in x["top_logprobs"]]] for x in c["logprobs"]["content"]]; out.append(dict(m, steps=steps, finish=c["finish_reason"], whole=len(steps) == len(c["token_ids"]), mask=c.get("sampling_mask")))
        return out

    def again(self, A):
        """The rows before any processing, for every step of the answers."""
        jobs = [(0, pc.ENDPOINTS["completions"], dict(model=self.s.model, prompt=a["prompt"] + [s[0] for s in a["steps"]], max_tokens=1, prompt_logprobs=pc.SHOWN, ignore_eos=True, **NEUTRAL)) for a in A]
        for a, r in zip(A, [x for i in range(0, len(jobs), pc.ONCE) for x in self.s.play(jobs[i:i + pc.ONCE])]):
            if isinstance(r, Exception): a["raw"] = None; a["why"] = str(r)[:200]; continue
            rows = r["choices"][0]["prompt_logprobs"][len(a["prompt"]):]; a["raw"] = [[s[0], x[str(s[0])]["logprob"], [[int(t), v["logprob"]] for t, v in x.items()]] for s, x in zip(a["steps"], rows)]


# ---------------------------------------------------------------- the rule for one step

def limits(S, p, seen, prompt, barred, c, d):
    """(tokens that stay, tokens that fall, True if every token outside the row falls) for all scores within d of the row S; None if the row cannot tell."""
    names = {t for t, _ in S}; T = p["temperature"]; L = S[-1][1]
    if any(b > 0 and t not in names for t, b in p["bias"].items()): return None
    A = [(pc.after(t, x, p, seen, prompt, c), t) for t, x in S if not barred(t)]; gone = {t for t in names if barred(t)}
    if not A: return None
    best = max(a for a, _ in A); k = p["top_k"] or ALL; q = math.log(p["min_p"]) if p["min_p"] else -math.inf; hidden = max(0.0, 1 - sum(math.exp(x) for _, x in S)) + 2e-6
    if best <= L + 2 * d: return None                                           # a token we do not see may be the best one
    unseen = hidden * math.exp(L * (1 / T - 1) - best / T) if T <= 1 else pc.VOCABULARY ** (1 - 1 / T) * hidden ** (1 / T) * math.exp(-best / T)
    f = math.exp(d / T); w = {t: math.exp((a - best) / T) for a, t in A}; near = lambda a, b: a + d >= b - d; above = lambda a, b: a - d > b + d
    stay = lambda a, t: (a - best - 2 * d) / T >= q + 1e-4 and not (k < ALL and near(L, a)) and sum(near(b, a) for b, u in A if u != t) < k
    fall = lambda a: (a - best + 2 * d) / T < q - 1e-4 or sum(above(b, a) for b, _ in A) >= k
    sure = {t for a, t in A if stay(a, t)}; maybe = {t for a, t in A if not fall(a)}; more = not fall(L)      # after min_p and top_k
    if p["top_p"] == 1: return sure, gone | {t for _, t in A if t not in maybe}, not more

    def before(a, t):
        """(most, least) share of the kept weight that comes before a token with score a."""
        M = {u for b, u in A if u != t and u in maybe and near(b, a)}; high = sum(w[u] for u in M) * f + (unseen * f if more and near(L, a) else 0); rest = sum(w[u] for u in sure if u not in M) / f
        N = {u for b, u in A if u in sure and above(b, a)}; low = sum(w[u] for u in N) / f; other = sum(w[u] for u in maybe if u not in N) * f + unseen * f * more
        return high / (high + rest) if high + rest else 1.0, low / (low + other) if low + other else 0.0
    stay2 = {t for a, t in A if t in sure and before(a, t)[0] < p["top_p"] * (1 - 1e-4)}; fall2 = {t for a, t in A if t not in maybe or before(a, t)[1] > p["top_p"] * (1 + 1e-4)}
    return stay2, gone | fall2, not more or before(L, None)[1] > p["top_p"] * (1 + 1e-4)


def examine(job):
    """One answer: counts and contradictions of the three readings."""
    a, p, size, d = job; R = {k: dict(rows=0, tokens=0, full=0, bad=[]) for k in ("mask", "rows", "values")}
    if not a.get("raw"): return R
    prompt = frozenset(a["prompt"]); seen = Counter(); out = []; T = p["temperature"]; C = (0.0,) if p["repetition_penalty"] == 1 else size
    for i, (step, raw) in enumerate(zip(a["steps"], a["raw"])):
        token, own, top = step; S = pc.shown(raw, False); barred, skip = pc.bans(p, out, prompt); row = dict(map(tuple, top)); row[token] = own; names = [t for t, _ in S]
        X = None if skip else [limits(S, p, seen, prompt, barred, c, d) for c in C]
        if X and None not in X:
            stay = frozenset.intersection(*(frozenset(x[0]) for x in X)); fall = frozenset.intersection(*(frozenset(x[1]) for x in X)); closed = all(x[2] for x in X); live = {t for t, x in row.items() if x > GONE}

            def compare(name, K, whole):
                r = R[name]; r["rows"] += 1; r["tokens"] += len(stay) * whole + len(fall); r["full"] += len(stay) + len(fall) == len(S) and closed
                lost = sorted(stay - K) if whole else []; extra = sorted(t for t in K if t in fall or closed and t not in names)
                if lost or extra or token not in K: r["bad"].append(dict(id=a["id"], step=i, token=token, lost=lost, extra=extra[:20], drawn_outside=token not in K, row=S, kept=sorted(K)[:60]))
            if a.get("mask"): compare("mask", frozenset(a["mask"][i]), True)
            compare("rows", frozenset(live), any(x <= GONE for _, x in top))
        if not skip:
            known = dict(S); both = [t for t, x in row.items() if x > GONE and t in known and not barred(t)]
            if len(both) > 1:
                b = max(both, key=row.get); R["values"]["rows"] += 1; wrong = []
                for t in both:
                    if t == b: continue
                    Y = [pc.after(t, known[t], p, seen, prompt, c) - pc.after(b, known[b], p, seen, prompt, c) for c in C]; y = T * (row[t] - row[b]); R["values"]["tokens"] += 1
                    if y < min(Y) - 2 * d - 1e-3 or y > max(Y) + 2 * d + 1e-3: wrong.append([t, round(y, 3), round(min(Y), 3), round(max(Y), 3)])
                if wrong: R["values"]["bad"].append(dict(id=a["id"], step=i, token=token, best=b, wrong=wrong[:6]))
        out.append(token); seen[token] += 1
    return R


# ---------------------------------------------------------------- the run

def size_of_scores(ask, ref, d):
    """Score minus log-probability: from requests that change only the repetition penalty. (d - d') q / (q - 1) is the score of a token that the context holds, d and d' its distance to a new token without and with the penalty."""
    q = 1.5; at = []
    for a in ref:
        for i in range(5, len(a["steps"]), 9):
            ids = a["prompt"] + [s[0] for s in a["steps"][:i]]; S = pc.shown(a["raw"][i], False); u = next(((t, x) for t, x in S if t not in ids), None); s = next(((t, x) for t, x in S if t in ids), None)
            if u and s and len(at) < 40: at.append((ids, s, u))
    jobs = [(0, pc.ENDPOINTS["completions"], dict(model=ask.s.model, prompt=x[0], max_tokens=1, logprobs=pc.SHOWN, return_tokens_as_token_ids=True, ignore_eos=True, **{**NEUTRAL, "repetition_penalty": q})) for x in at]; Z = []
    for (_, s, u), r in zip(at, ask.s.play(jobs)):
        if isinstance(r, Exception): continue
        row = {int(k[9:]): v for k, v in r["choices"][0]["logprobs"]["top_logprobs"][0].items()}
        if s[0] in row and u[0] in row:
            z = (s[1] - u[1] - row[s[0]] + row[u[0]]) * q / (q - 1)
            if z > 6 * d: Z.append(z - s[1])
    if len(Z) < 3: return (2.0, 20.0, 150.0), len(Z)
    Z.sort(); return (Z[0] / WIDEN, Z[len(Z) // 2], Z[-1] * WIDEN), len(Z)


def cells(ask, D, picks, known, good, closed, few):
    """(groups by kind of neighbours). The plan of pathcheck.py, plus min_p together with top_p, alone and beside seeded requests."""
    fix = lambda c: dict(c, n=4 if few else 8, length=min(c["length"], 32 if few else 48) if c["value"] != "min_tokens" else c["length"]); P = [fix(pc.fill(c, D, picks, known)) for c in pc.pairwise(D, False, endpoints=tuple(good), closed=closed)]; neutral = {**pc.API, "top_k": -1}
    if few: P = P[::5]
    F = [fix(dict(endpoint=e, who="request", value=" and ".join(f"{k} {v}" for k, v in x.items()), near=near, mode="sampled", sent={**neutral, **x}, p=pc.holds({**neutral, **x}, D, picks, known), n=8, length=48, seeded=near != "alone")) for e in ("completions", "generate") if e in good for x in FILTERS for near in ("alone", "early")]
    near = []
    for c in pc.neighbours(picks, D, known):
        s = {**c["sent"], **({"temperature": 0.3} if c["sent"]["temperature"] == 0 else {})}; near.append(dict(c, mode="sampled", sent=s, p=pc.holds(s, D, picks, known), n=3, group="n%d" % len(near)))
    seeds = [dict(near[0], value="seed", sent={**neutral, "seed": 7}, p=pc.holds(neutral, D, picks, known), n=4, group="seeds")]
    return P, F, near, seeds


def probes(ask):
    """What this server refuses, in its own words."""
    ids = ask.prompt_ids(0); base = dict(model=ask.s.model, prompt=ids, max_tokens=4, **NEUTRAL); out = {}
    for name, x in dict(greedy=dict(temperature=0), no_top_k=dict(top_k=-1), beam_search=dict(use_beam_search=True, n=2), plain={}).items():
        r = ask.s.play([(0, pc.ENDPOINTS["completions"], {**base, **x})])[0]; out[name] = f"{type(r).__name__}: {str(r)[:160]}" if isinstance(r, Exception) else "answered"
    return out


def check(server, prompts, D, conf, out, few=False, run=map, say=print):
    t0 = time.time(); ask = Asker(server, prompts); D = None if D is None else {**pc.API, **D}; refused = probes(ask)
    picks, known, _, good, lost, ref, closed = pc.prepare(ask, D, conf); ask.again(ref); drift = 0.0; n = 0
    for a in ref:
        for s, r in zip(a["steps"], a["raw"] or []):
            x = dict(map(tuple, s[2])); y = dict(map(tuple, r[2])); both = [t for t in x if t in y and x[t] > GONE]
            z = [x[t] - y[t] for t in both]; n += len(z); drift = max(drift, (max(z) - min(z)) / 2 if z else 0)
    margin = max(FLOOR, SAFETY * drift); size, points = size_of_scores(ask, ref, margin)
    say(f"drift {drift:.3f} over {n:,} values, margin {margin:.3f}; size of scores {size[0]:.0f} to {size[2]:.0f} ({points} points); endpoints {', '.join(good)}")
    P, F, near, seeds = cells(ask, D, picks, known, good, closed, few)
    for i, c in enumerate(P + F): c["group"] = i
    for kind in pc.NEAR:
        for group, beside in ((P, near), (F, seeds)):
            W = [c for c in group if c["near"] == kind]
            for i in range(0, len(W), 12): ask.wave(kind, W[i:i + 12], beside)
    G = P + F + [c for c in ask.extra]; A = [a for c in G for a in c.get("answers", [])]; ask.again(A); asked = time.time() - t0
    jobs = [(a, c["p"], size, margin) for c in G for a in c.get("answers", [])]; it = iter(run(examine, jobs)); found = {k: dict(rows=0, tokens=0, full=0, groups=0, wrong=[]) for k in ("mask", "rows", "values")}
    for c in G:
        R = [next(it) for _ in c.get("answers", [])]; c["R"] = {}
        for k in found:
            r = {x: sum(y[k][x] for y in R) for x in ("rows", "tokens", "full")}; r["bad"] = [b for y in R for b in y[k]["bad"]]; c["R"][k] = r; f = found[k]
            for x in ("rows", "tokens", "full"): f[x] += r[x]
            f["groups"] += r["rows"] > 0
            if r["bad"]: f["wrong"].append(c)
    text = lambda c: f"{c['endpoint']}, {c['value']}, {c['who']}, {c['near']}" + (" (seeded)" if c.get("seeded") else ""); L = []
    for k, f in found.items(): L.append(f"{k}: " + ("not returned" if not f["rows"] else f"{'WRONG in ' + str(len(f['wrong'])) if f['wrong'] else 'nothing wrong in'}{' of' if f['wrong'] else ''} {f['groups']} groups; {f['rows']:,} steps, {f['tokens']:,} tokens judged, {f['full']:,} steps in full"))
    dead = [c for c in G if c.get("refused")]; whole = not dead or any(f["wrong"] for f in found.values())
    result = dict(first="; ".join(L), margin=margin, drift=drift, size=size, asked=asked, seconds=time.time() - t0, refused=refused, not_tested=lost, readings={k: dict({x: f[x] for x in ("rows", "tokens", "full", "groups")}, wrong=[dict(group=text(c), steps=len(c["R"][k]["bad"]), of=c["R"][k]["rows"], lost=sum(bool(b.get("lost")) for b in c["R"][k]["bad"]), extra=sum(bool(b.get("extra")) for b in c["R"][k]["bad"]), example=c["R"][k]["bad"][0]) for c in f["wrong"]]) for k, f in found.items()},
        groups=[dict(group=text(c), refused=c.get("refused"), sent=c["sent"], **{k: [c["R"][k]["rows"], len(c["R"][k]["bad"])] for k in found}) for c in G])
    os.makedirs(out, exist_ok=True); json.dump(result, open(os.path.join(out, "mask.json"), "w"), default=list)
    bad = {id(c) for f in found.values() for c in f["wrong"]}      # all answers are 650 MB and took longer to pack than to ask: keep those of the groups that are wrong
    with gzip.open(os.path.join(out, "mask-answers.json.gz"), "wt", compresslevel=1) as f: json.dump(dict(margin=margin, size=size, defaults=D, groups=[{k: v for k, v in c.items() if k != "R"} for c in G if id(c) in bad]), f, default=list)
    [say(x) for x in L]
    for k, f in found.items():
        for c in f["wrong"][:4]: say(f"  {k} | {text(c)[:80]} | {len(c['R'][k]['bad'])} of {c['R'][k]['rows']} steps, {sum(bool(b.get('lost')) for b in c['R'][k]['bad'])} lost, {sum(bool(b.get('extra')) for b in c['R'][k]['bad'])} extra")
    for c in dead[:4]: say(f"  refused | {text(c)[:80]} | {c['refused'][:140]}")
    say(f"{result['seconds']:.0f} s ({asked:.0f} s to ask), {len(G)} groups, {len(A)} answers; refused: " + "; ".join(f"{k}: {v[:90]}" for k, v in refused.items() if v != "answered")); result["whole"] = whole; return result


# ---------------------------------------------------------------- speed

def speed(off, on, prompts, out, n=200, length=256, rounds=3, say=print):
    """Tokens per second of the same n requests, all sent at once. The two servers share the GPU and are never asked at the same time. unused: the answer has no mask, but the server computes it."""
    S = dict(off=off, on=on); values = dict(temperature=0.9, top_p=0.85, top_k=40, ignore_eos=True, max_tokens=length); ask = pc.Asker(off, prompts); P = [ask.prompt_ids(i) + ask.prompt_ids(i + 1)[:i % 7 + 1] for i in range(n)]
    completions = lambda s, i, x: (pc.ENDPOINTS["completions"], dict(model=s.model, prompt=P[i], **values, **x)); generate = lambda s, i, x: (pc.ENDPOINTS["generate"], dict(model=s.model, token_ids=P[i], sampling_params=dict(values, **x)))
    modes = {"off": ("off", completions, {}), "on, unused": ("on", completions, {}), "off, generate": ("off", generate, {}), "on, used": ("on", generate, {}), "off, 20 log-probabilities": ("off", completions, dict(logprobs=20)), "on, used, 20 log-probabilities": ("on", generate, dict(logprobs=20))}; T = {m: [] for m in modes}; size = {}

    def once(m):
        s, make, x = modes[m]; s = S[s]; J = [make(s, i, x) for i in range(n)]

        def one(j):
            import urllib.request
            return len(urllib.request.urlopen(urllib.request.Request(s.url + j[0], json.dumps(j[1]).encode(), s.headers()), timeout=600).read())
        with ThreadPoolExecutor(n) as pool: t = time.time(); B = list(pool.map(one, J)); return time.time() - t, sum(B)
    for m in modes: once(m)                                                     # not counted: first use of kernels and graphs
    names = list(modes)
    for r in range(rounds):
        for m in names[r:] + names[:r]: t, b = once(m); T[m].append(round(n * length / t)); size[m] = b
    base = sorted(T["off"])[rounds // 2]; json.dump(dict(tokens_per_second=T, bytes=size, requests=n, length=length, values=values), open(os.path.join(out, "speed.json"), "w"))
    for m in names: x = sorted(T[m])[rounds // 2]; say(f"speed | {m} | {x:,} tokens/s ({', '.join(f'{v:,}' for v in T[m])}) | {x / base:.2f} of off | {size[m] / n / length:.0f} bytes a token")


def main():
    a = argparse.ArgumentParser(); a.add_argument("step", choices=("check", "speed")); [a.add_argument("--" + x) for x in ("url", "off", "on", "defaults", "out")]; a.add_argument("--few", action="store_true"); a = a.parse_args()
    prompts = [l.strip() for l in open(os.path.join(H, "..", "kit", "prompts.txt"), encoding="utf-8") if l.strip()]; os.makedirs(a.out, exist_ok=True)
    if a.step == "speed": speed(pc.Client(a.off), pc.Client(a.on), prompts, a.out); return 0
    s = pc.Client(a.url); conf = s.model_files() or {}; D = json.load(open(a.defaults)) if a.defaults else conf; D = {k: v for k, v in D.items() if k in pc.API and v is not None}
    with ProcessPoolExecutor(8) as pool: r = check(s, prompts, D, conf, a.out, a.few, run=lambda f, J: pool.map(f, J, chunksize=8))
    if r["margin"] > MOST: print("the rows asked again differ too much: nothing is judged"); return 2
    return 1 if any(x["wrong"] for x in r["readings"].values()) else 0 if r["whole"] else 2


if __name__ == "__main__": sys.exit(main())
