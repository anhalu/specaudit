"""Ordinary mixed traffic: how many tokens until a defect is accused, and is a right server left alone? Nobody designs a batch; only the returned rows are read (kit/answercheck.py).
Requests of seven kinds of clients arrive at random times (Poisson) from MX_PROCS processes. An arrival never waits for an answer. A controller corrects only the mean rate, twice a second,
so that the server itself reports about MX_ROWS running rows. The answers are judged after the stream, each client on its own, in the order in which its requests STARTED: a row counts once all earlier answers of its client have ended.
The order in which answers end depends on their tokens, so it would break the bound. A forbidden token counts as soon as its answer has ended. The goodness of fit counts once, at the end."""
import collections, gzip, json, multiprocessing, os, random, re, statistics, sys, threading, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../kit"); import answercheck as a

E = os.environ; URL = E.get("MX_URL", "http://127.0.0.1:8000"); OUT = E["OUT"]; LOG = E.get("MX_LOG", OUT + "/server.log"); N = int(E.get("MX_PROCS", 24))
ROWS = [int(x) for x in E.get("MX_ROWS", "30,150").split(",")]; TOKENS = int(E.get("MX_TOKENS", 300_000)); SECONDS = float(E.get("MX_SECONDS", 180)); SHORT, LONG = 50, 300
SHARE = float(E.get("MX_SHARE", 1))                                            # this share of the requests asks for log-probabilities; of the others only the number of tokens is known
LATE = 0.6                                                                  # SGLang: a penalty is wrong if it is off by more than this; the first late token misses 1.2. An empirical limit, not a bound
kind = lambda **x: dict(a.OFF, **x)
CLIENTS = {"greedy": (25, kind(temperature=0.0)), "greedy, penalties": (10, kind(temperature=0.0, presence_penalty=0.9, frequency_penalty=0.3)),       # 0.9 and 0.3 are not exact in 16 bits
           "T 0.7, top_p 0.8, top_k 20": (25, kind(temperature=0.7, top_p=0.8, top_k=20)), "T 1, top_p 0.95": (10, kind(temperature=1.0, top_p=0.95)), "T 0.2, top_p 0.8": (15, kind(temperature=0.2, top_p=0.8)),
           "T 0.7, min_p 0.05, top_p 0.95": (10, kind(temperature=0.7, min_p=0.05, top_p=0.95)), "seed, T 0.7, top_p 0.9": (5, kind(temperature=0.7, top_p=0.9))}
if E.get("MX_K40"): CLIENTS["T 0.7, min_p 0.05, top_p 0.95, top_k 40"] = (10, kind(temperature=0.7, min_p=0.05, top_p=0.95, top_k=40))
SEED = E.get("MX_SEED", "")                                                 # other arrivals, prompts and lengths
SAMPLED = [c for c, (_, p) in CLIENTS.items() if p["temperature"]]


# ---------------------------------------------------------------- one client process

def unread(prompt, p, n):
    """A request as most clients send it, without log-probabilities. Its answer is not looked at."""
    path, body = server.body(prompt, p, 1, n)
    for k in ("logprobs", "return_tokens_as_token_ids", "return_logprob", "top_logprobs_num"): body.pop(k, None)
    server.post(path, body); return n

def begin(*x):
    global server, prompts, issued, flying, rate, gate
    issued, flying, rate, gate = x; server = a.Server(URL); prompts = [l.rstrip("\n") for l in open(os.path.dirname(a.__file__) + "/prompts.txt", encoding="utf-8") if l.strip()]


def not_best(answer, p, engine):
    """Every step whose greedy token is not the best one after the penalties (a.not_best stops at the first). SGLang: the row already contains them."""
    seen = {}; wrong = []
    for step, (token, lp) in enumerate(answer):
        after = {t: x - (a.penalty(p, seen.get(t, 0)) if engine == "vllm" else 0) for t, x in lp.items()}
        if after[token] < max(after.values()) - 1e-3: wrong.append(step)
        seen[token] = seen.get(token, 0) + 1
    return wrong


def late(prompt, answer, p):
    """SGLang only, as in a.penalties: a second plain request at four steps says what the row was before the penalties. [(step, largest error of a penalty)], requests sent."""
    ids = server.prompt_ids(prompt); out = []; sent = 1
    for step in (1, 2, 9, 30):
        lp = answer[step][1]; seen = collections.Counter(t for t, _ in answer[:step]); plain = server.ask(ids + [t for t, _ in answer[:step]], a.OFF)[0][0][1]; sent += 1
        both = [t for t in lp if t in plain]; new = [t for t in both if t not in seen]; old = [t for t in both if t in seen]
        if new and old: base = max(new, key=plain.get); out.append((step, round(max(abs((lp[t] - lp[base]) - (plain[t] - plain[base]) + a.penalty(p, seen[t])) for t in old), 3)))
    return out, sent


def judged(x, engine):
    """One request (client, prompt, parameters, start, end, answer or error or number of tokens): what is kept of it, and the sums to rule out other values."""
    c, i, _, t, end, x = x; p = CLIENTS[c][1]
    if isinstance(x, int): return dict(client="not read", prompt=i, start=t, end=end, tokens=x), None
    y = dict(client=c, prompt=i, start=t, end=end, tokens=0 if isinstance(x, str) else len(x)); ranges = None
    if isinstance(x, str): y["error"] = x
    elif c in SAMPLED: y["counts"], found, y["sums"], _ = a.examine(x, p, engine, a.tries(p, engine)); ranges = y["sums"].pop("ranges"); y["forbidden"] = [(f["step"], f["why"].split()[0]) for f in found]
    else: y["forbidden"] = [(s, "not the best token") for s in not_best(x, p, engine)]; y["counts"] = dict(allowed=len(x) - len(y["forbidden"]), forbidden=len(y["forbidden"]), open=0)
    return y, ranges


def client(k, rows):
    """Poisson arrivals until TOKENS tokens are asked for or SECONDS are over; then this process judges its own answers and saves the raw rows."""
    r = random.Random(f"{rows} {k}{SEED}"); pick = random.Random(f"share {rows} {k}{SEED}"); done = []; pool = ThreadPoolExecutor(128); names = list(CLIENTS); shares = [CLIENTS[c][0] for c in names]

    def one(c, i, p, n, read):
        t = time.time(); x = None
        try: x = server.ask(prompts[i], p, length=n)[0] if read else unread(prompts[i], p, n)
        except Exception as e: x = f"{type(e).__name__}: {e}"[:300]
        with flying: flying.value -= 1
        done.append((c, i, p, t, time.time(), x))
    gate.wait(); start = next_ = time.time()
    while True:
        next_ += r.expovariate(rate.value / N); n = r.randint(SHORT, LONG)
        while (left := min(next_, start + SECONDS + 1) - time.time()) > 0 and issued.value < TOKENS: time.sleep(min(left, .2))     # never past the end of the stream: at a low rate the next arrival may be hours away
        with issued:
            if issued.value >= TOKENS or time.time() > start + SECONDS: break
            issued.value += n
        with flying: flying.value += 1
        c = r.choices(names, shares)[0]; p = CLIENTS[c][1]
        if c.startswith("seed"): p = dict(p, **{"seed" if server.engine == "vllm" else "sampling_seed": r.randrange(1, 2 ** 31)})
        pool.submit(one, c, r.randrange(len(prompts)), p, n, pick.random() < SHARE)
    pool.shutdown(); out = []; ranges = {}
    with gzip.open(f"{OUT}/raw-{rows}-{k:02d}.json.gz", "wt", compresslevel=1) as f: json.dump([(*x[:5], x[5] if isinstance(x[5], str) else [(t, list(lp.items())) for t, lp in x[5]]) for x in done if not isinstance(x[5], int)], f)
    for x in done:
        y, r = judged(x, server.engine); out.append(y)
        if r: ranges[x[0]] = a.plus(ranges[x[0]], r) if x[0] in ranges else r
    if server.engine == "sglang":                                           # the extra requests come after the stream, so they do not change the batch
        def check(z): z[0]["late"], z[0]["extra"] = late(prompts[z[1][1]], z[1][5], z[1][2])
        with ThreadPoolExecutor(8) as pool: list(pool.map(check, [z for z in zip(out, done) if z[0]["client"] == "greedy, penalties" and z[0]["tokens"]]))
    return out, ranges


# ---------------------------------------------------------------- the stream

class Watch:
    """Rows in the batch, from the server itself. vLLM: the gauge of running requests, about 20 times a second. SGLang: its log, one line every 40 steps."""
    def __init__(self, engine): self.engine = engine; self.at = os.path.getsize(LOG) if engine == "sglang" else 0; self.seen = []; self.counters = self.look()

    def look(self):
        if self.engine == "sglang":
            with open(LOG, "rb") as f: f.seek(self.at); text = f.read(); text = text[:text.rfind(b"\n") + 1]; self.at += len(text)
            self.seen += [(time.time(), int(x)) for x in re.findall(rb"Decode batch.*?#running-req: (\d+)", text)]; return {}
        x = collections.Counter()
        for m in re.finditer(r"^vllm:(num_requests_running|iteration_tokens_total_count|iteration_tokens_total_sum|iteration_tokens_total_bucket)\{(.*)\} (\S+)$", urllib.request.urlopen(URL + "/metrics", timeout=60).read().decode(), re.M):
            if "bucket" not in m[1] or 'le="64.0"' in m[2]: x[m[1]] += float(m[3])
        self.seen.append((time.time(), int(x["num_requests_running"]))); return x


def warm_up(rows):
    """Every kind of client once at full load before the stream, so that no first request waits for a compilation; then the requests a second that the server manages with so many at once."""
    begin(None, None, None, None); L = (SHORT + LONG) // 2; kinds = [p for _, p in CLIENTS.values()]; ask = lambda i: unread(prompts[i % len(prompts)], dict(kinds[i % len(kinds)], **({"seed": i + 1} if i % len(kinds) == len(kinds) - 1 and server.engine == "vllm" else {})), L)
    with ThreadPoolExecutor(rows) as pool: list(pool.map(ask, range(2 * rows))); t = time.time(); list(pool.map(ask, range(3 * rows)))
    v = 3 * rows / (time.time() - t); print(f"warm-up: {v:.1f} requests a second, {v * L:,.0f} tokens a second with {rows} at once", flush=True); return v


def stream(rows, engine, pool, issued, flying, rate, gate):
    start = warm_up(rows) if E.get("MX_WARM") else None                     # then the rate starts at what was measured and never goes above 1.5 times that
    issued.value = flying.value = 0; rate.value = start or rows / ((SHORT + LONG) / 2 * .006); jobs = [pool.submit(client, k, rows) for k in range(N)]; gate.wait(); w = Watch(engine); t0 = last = time.time(); said = 0; most = 0
    while issued.value < TOKENS and time.time() < t0 + SECONDS and not any(j.done() for j in jobs):
        time.sleep(.05); w.look(); now = time.time(); most = max(most, flying.value)
        if now > t0 + 1.5 and now > last + .5:                              # the rate follows the reported rows; never more when the front end of the server is the limit
            x = [n for t, n in w.seen if t > now - 1]; f = min(1.6, max(.6, (rows / max(statistics.mean(x), 1)) ** .3)) if x else 1
            rate.value = max(1.0, rate.value * (min(f, .8) if flying.value > 4 * rows + 50 else f)); last = now
            if start: rate.value = min(rate.value, 1.5 * start)
        if now > said + 10: said = now; print(f'::progress:: {{"phase":"{rows} rows","step":{min(issued.value, TOKENS)},"of":{TOKENS},"unit":"tokens"}}', flush=True)
    t1 = time.time(); after = w.look(); seen = [n for t, n in w.seen if t <= t1] or [0]; d = {k.replace("iteration_tokens_total_", ""): after[k] - w.counters[k] for k in after if "iteration" in k}
    batch = dict(seconds=round(t1 - t0, 1), samples=len(seen), rows=[min(seen), statistics.median(seen), max(seen)], above_64=round(sum(n > 64 for n in seen) / len(seen), 3), in_flight_max=most, last_rate=round(rate.value, 1), counters=d, seen=[(round(t - t0, 2), n) for t, n in w.seen])
    done = [j.result() for j in jobs]; print(f"{rows} rows: judged after {time.time() - t0:.0f} s", flush=True)
    return t0, batch, sorted((y for out, _ in done for y in out), key=lambda y: y["end"]), a.reduce(a.plus, [r for _, r in done])


# ---------------------------------------------------------------- the judgement

def group(c, answers, ranges, t0, engine):
    """One client, answer after answer in the order of their start. Places are (tokens of this client up to there, tokens of all clients in answers that had ended by then, seconds since the first arrival)."""
    p = CLIENTS[c][1]; own = ready = 0; sums = None; x = dict(answers=0, errors=0, forbidden=0, open=0, wrong_answers=0, filters=collections.Counter(), first=None, ruled_1000=None, ruled_10000=None, late=None, unfit=None, evidence=None); off = []; extra = 0; first = []; late = []
    place = lambda t, n: (n, sum(y["tokens"] for y in answers if y["end"] <= t), round(t - t0, 1))
    for y in sorted((y for y in answers if y["client"] == c), key=lambda y: y["start"]):
        if "error" in y: x["errors"] += 1; x.setdefault("error", y["error"]); continue
        ready = max(ready, y["end"]); x["answers"] += 1; x["forbidden"] += len(y["forbidden"]); x["open"] += y["counts"]["open"]; x["wrong_answers"] += bool(y["forbidden"]); x["filters"].update(f for _, f in y["forbidden"])
        first += [(y["end"], own + s + 1) for s, _ in y["forbidden"]]; late += [(y["end"], own + s + 1) for s, o in y.get("late", []) if o > LATE]
        if "sums" in y:
            sums = a.plus(sums, y["sums"]) if sums else y["sums"]; e = a.evidence(sums); x["evidence"] = round(e, 2)
            for k, limit in (("ruled_1000", 3), ("ruled_10000", 4)):
                if e >= limit and not x[k]: x[k] = place(ready, own + y["tokens"])       # known to one answer
        extra += y.get("extra", 0); off += [o for _, o in y.get("late", [])]; own += y["tokens"]
    if first: x["first"] = place(*min(first))
    if late: x["late"] = place(*min(late))
    x["tokens"] = own; x["filters"] = dict(x["filters"]); right = [o for o in off if o <= LATE]
    if off: x.update(penalty_steps=len(off), penalty_wrong=len(off) - len(right), penalty_error_of_right_steps=max(right, default=None), extra_requests=extra)
    if sums:
        x["measured"] = m = a.measure(None, p, engine, None, [dict(sums, ranges=ranges)]); x["words"] = a.in_words(m, p, engine, x["forbidden"])[0].replace("**", "")
        if m["fit"] < 1 / a.SURE: x["unfit"] = place(ready, own)
    else: x["words"] = "wrong tokens" if x["forbidden"] else "penalties wrong" if x["late"] else "right"
    x["accused"] = min(filter(None, (x["first"], x["ruled_1000"], x["late"], x["unfit"])), key=lambda z: z[::-1], default=None); return x


def report(rows, batch, G, answers, t0):
    say = lambda x: f"{x[0]:,} of its own, {x[1]:,} of all, {x[2]} s" if x else "-"
    print(f"\n## About {rows} rows: rows reported by the server min {batch['rows'][0]}, median {batch['rows'][1]}, max {batch['rows'][2]}; above 64 in {batch['above_64']:.0%} of {batch['samples']} samples; {batch['seconds']} s of arrivals, at most {batch['in_flight_max']} requests in flight; counters (with 8 front ends each counts only its own part of a step, so the reported rows are the measure) {batch['counters']}")
    print("| client | tokens | forbidden or wrong (filter) | first at | sent values ruled out 1,000:1 at | 10,000:1 at | last evidence, log10 | what fits |\n|---|---|---|---|---|---|---|---|")
    for c, x in G.items(): print(f"| {c} | {x['tokens']:,} | {x['forbidden']} {x['filters'] or ''} | {say(x['first'])} | {say(x['ruled_1000'])} | {say(x['ruled_10000'])} | {x['evidence']} | {x['words']}{'; ERRORS ' + str(x['errors']) + ' ' + x['error'] if x['errors'] else ''} |")
    x = G["greedy, penalties"]
    if "penalty_steps" in x: print(f"Penalties by a second plain request: {x['penalty_wrong']} of {x['penalty_steps']} steps off by more than {LATE}, first at {say(x['late'])}; largest error of the other steps {x['penalty_error_of_right_steps']}; {x['extra_requests']} extra requests after the stream")
    first = min(((x["accused"][1], c, x["accused"]) for c, x in G.items() if x["accused"]), default=None)
    if first: t = t0 + first[2][2]; print(f"generated by all clients until then, unfinished answers included: {sum(y['tokens'] * min(1, max(0, (t - y['start']) / max(y['end'] - y['start'], 1e-9))) for y in answers):,.0f} tokens")
    print(f"ACCUSED at {rows} rows: " + (f"yes, first by '{first[1]}' after {say(first[2])}" if first else "no") + "; clients: " + (", ".join(c for c, x in G.items() if x["accused"]) or "none"), flush=True)


def main():
    ctx = multiprocessing.get_context("spawn"); shared = ctx.Value("q", 0), ctx.Value("q", 0), ctx.Value("d", 1.0), ctx.Barrier(N + 1); s = a.Server(URL); result = dict(engine=s.engine, version=s.version, clients=CLIENTS, rates={}); t = time.time(); bad = 0
    print(f"{s.engine} {s.version}: {TOKENS:,} tokens or {SECONDS:.0f} s at each of {ROWS} rows, {N} client processes", flush=True)
    with ProcessPoolExecutor(N, mp_context=ctx, initializer=begin, initargs=shared) as pool:
        for rows in ROWS:
            t0, batch, answers, ranges = stream(rows, s.engine, pool, *shared); G = {c: group(c, answers, ranges.get(c), t0, s.engine) for c in CLIENTS}; report(rows, batch, G, answers, t0); bad += not batch["rows"][2] or sum(x["errors"] for x in G.values()) > len(answers) / 100
            with gzip.open(f"{OUT}/sums-{rows}.json.gz", "wt", compresslevel=1) as f: json.dump(answers, f)
            reads = [y for y in answers if y["client"] != "not read"]; print(f"asked for log-probabilities: {len(reads)} of {len(answers)} requests, {sum(y['tokens'] for y in reads):,} of {sum(y['tokens'] for y in answers):,} tokens; {sum(y['tokens'] for y in answers) / batch['seconds']:,.0f} tokens a second asked for", flush=True); result["share"] = SHARE
            result["rates"][rows] = dict(batch=batch, groups=G, answers=[dict({k: v for k, v in y.items() if k != "sums"}, start=round(y["start"] - t0, 3), end=round(y["end"] - t0, 3)) for y in answers]); json.dump(result, open(OUT + "/mixed.json", "w"))
    n = len(SAMPLED) * len(ROWS); print(f"\nA right server: {n} groups are watched for ruled-out values, each accused with probability at most 1/1,000 over the whole stream and 1/1,000 by the goodness of fit at its end, so at most {n / 500:.1%} for this run. Forbidden and not-best tokens never come from a right server."
                                                + (" The limit for late penalties is empirical and not part of this bound." if s.engine == "sglang" else "") + f"\n{time.time() - t:.0f} s of measuring; the start of the server is not counted"); return bad


if __name__ == "__main__": sys.exit(2 if main() else 0)
