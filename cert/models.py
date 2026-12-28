#!/usr/bin/env python3
"""Ordinary questions to larger models: do saved answers accuse a right release, and is the lost token of 0.35.0 seen whatever is asked?  Reading is done by kit/check.py --log, as its own command line runs it.

    models.py ask <url> <folder>       three streams, one for each kind of prompt: chat questions, code (HumanEval), free writing. Saves <folder>/<kind of prompt>.jsonl.gz, one line for each request, as check.py --log reads them
    models.py judge <folder>...        runs the program CHECK (default kit/check.py) on every saved file and prints one line for each cell; needs no server, so a later version of the program can read the same answers again
    models.py sum <folder>             the table of all servers, and the two bars

A cell: one kind of prompt and one kind of client on one server. Every request that is judged asks for 20 log-probabilities at /v1/completions, with the chat template of the model around the question (no thinking), and ends where the model ends it, at most after LENGTH tokens.
In the same batch run neighbours that ask for none: a fifth of the requests, half of them greedy, half with a seed. ROWS requests are open at any time. The order is fixed before the stream. A cell that holds fewer than TOKENS tokens at the end gets another pass; only the number of tokens decides that.
The client `card` sends no values: the server must apply those of the model's generation_config.json. All others send every value."""
import gzip, json, math, os, random, statistics, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); E = os.environ; ROWS = int(E.get("MODELS_ROWS", 100)); TOKENS = int(E.get("MODELS_TOKENS", 10000)); LENGTH = 300; FIRST = 44; PASSES = 5
NAMES = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"); PLAIN = dict(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
CLIENTS = dict(card={}, top_p=dict(PLAIN, top_p=0.95), cool=dict(PLAIN, temperature=0.2, top_p=0.8), min_p=dict(PLAIN, temperature=0.7, min_p=0.05, top_p=0.95), penalties=dict(PLAIN, temperature=0.0, presence_penalty=0.9, frequency_penalty=0.3))
TEXT = dict(card="model card", top_p="T 1, top_p 0.95", cool="T 0.2, top_p 0.8", min_p="T 0.7, min_p 0.05, top_p 0.95", penalties="greedy, penalties"); KINDS = ("chat", "code", "writing")
CODE = E.get("MODELS_CODE", "MODELS/datasets_cache/openai_humaneval/openai_humaneval/0.0.0/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/openai_humaneval-test.arrow")

CHAT = """How do I get red wine out of a wool carpet?
What is the difference between a virus and a bacterium?
Can you explain how a mortgage works to someone who has never had a loan?
My sourdough never rises properly. What could be wrong?
Which countries should I visit on a three-week train trip through Europe?
Why is the sky dark at night if there are so many stars?
How can I ask my boss for a raise without sounding greedy?
What should I pack for a week of hiking in the rain?
Is it better to lease or to buy a car?
How does noise cancelling work in headphones?
What are good questions to ask at the end of a job interview?
My neighbour plays loud music every night. What can I do?
How do vaccines train the immune system?
Can you suggest five vegetarian dinners that take under half an hour?
What happened during the fall of the Berlin Wall?
How do I teach a puppy not to bite?
What is inflation, and why do central banks raise interest rates?
How do I choose the right running shoes?
Why do some people sneeze when they look at the sun?
What is the best way to learn a new language as an adult?
How do I repair a dripping tap?
Should I store tomatoes in the fridge?
What are the main ideas of Stoic philosophy?
How do I set up a simple home budget?
Why do leaves change colour in autumn?
What is the difference between weather and climate?
How can I sleep better when I work night shifts?
Could you compare electric and gas stoves for a small flat?
How do airplanes stay in the air?
What do I need to know before I adopt an old cat?
How is chocolate made from cocoa beans?
What are the signs that a bicycle chain needs to be replaced?
How should I prepare for my first marathon?
Why does bread go stale, and can I bring it back?
What is a good way to apologise to a friend after a long silence?
How does a refrigerator keep food cold?
What are common mistakes when people invest for the first time?
Can plants really clean the air in a room?
How do I write a short speech for my sister's wedding?
What was daily life like in ancient Rome?
How do tides work, and why are there two a day?
What is the healthiest way to cook vegetables?
How do I deal with stage fright before a presentation?
Which tools does a beginner need for woodworking?
Why do cats purr?
How do I politely decline an invitation?
What is the difference between a crocodile and an alligator?
How can a small shop compete with large online stores?
What does a typical day of an air traffic controller look like?
How do I keep my houseplants alive while I am on holiday?
Why is the Mona Lisa so famous?
What should I look at when I view a flat for the first time?
How do earthquakes start, and can they be predicted?
How do I explain death to a five-year-old child?
What are the pros and cons of working from home?
How do I make a strong cup of coffee without a machine?
What is the story behind the Olympic marathon distance?
How do I clean a cast-iron pan?
Why does music give some people goosebumps?
What can I do in the first week at a new school to make friends?"""

WRITING = """Write a short story about a lighthouse keeper who receives a letter addressed to the sea.
Write a poem about the last tram of the night.
Write a scene in which two rival bakers are stuck in the same lift.
Describe a market on a planet where it never stops raining.
Write the diary of a clock that is tired of being right.
Write a fairy tale in which the dragon is a librarian.
Write a letter from a retired astronaut to the moon.
Tell a ghost story that takes place in a swimming pool.
Write a monologue of an actor who has forgotten the play but not the audience.
Write a short story that begins with a missing piano.
Describe the smell of an old train station to someone who cannot smell.
Write a fable about a fox who becomes a tax adviser.
Write a dialogue between a river and the bridge above it.
Write the opening page of a crime novel set in a beekeepers' village.
Write a poem in which every stanza ends with an open window.
Tell the story of a map that shows only places where somebody cried.
Write a funny speech for the opening of a museum of lost umbrellas.
Write about a city in which people pay with memories.
Write a short story about a violin maker who loses her hearing.
Describe a chess game between two old friends who no longer speak.
Write a legend that explains why the desert sings at night.
Write a scene at a border post where nobody has crossed for ten years.
Write a story told by the youngest of seven ravens.
Write a love letter from one mountain to another.
Tell what happens in a hotel after the last guest has left.
Write a story about a girl who collects the shadows of birds.
Write a sea shanty about a crew that is afraid of water.
Describe a winter morning in a village that has run out of colours.
Write a short story in which a translator meets a word that wants to stay unknown.
Write a scene in a repair shop for broken promises.
Write a story about the man who paints the numbers on the houses.
Write a poem about bread, hunger and patience.
Tell the story of a street musician and a deaf dog.
Write the last radio broadcast from an island that is sinking slowly.
Write a story in which it is always the same Tuesday, but only for the postman.
Describe a garden that grows only at midnight.
Write a comic scene about a knight who is allergic to horses.
Write a story about a family that inherits a theatre with one seat.
Write a poem from the point of view of a snowflake over a volcano.
Tell the story of the woman who winds up the stars.
Write a short story about two strangers who share an umbrella and a secret.
Describe a school for thunderstorms.
Write a scene in which a detective interrogates a mirror.
Write a story about a tailor who sews pockets for sorrows.
Write a travel report from the inside of a snow globe.
Write a ballad about a smuggler of oranges.
Tell the story of an elevator operator in a building without floors.
Write a story that ends with the sentence: Nobody closed the door.
Write a scene between a queen and the gardener who knows her real name.
Describe the first day of spring after a hundred years of winter.
Write a story about a photographer whose pictures show tomorrow.
Write a poem about a harbour in fog.
Tell a story about three brothers and a borrowed boat.
Write a short story about a village that votes on the weather.
Write the inner thoughts of a statue during a parade.
Write a story about a cook who can taste lies.
Describe a night train on which every passenger has the same name.
Write a scene in which a robot plants its first tree.
Write a story about the quietest shop in the noisiest street.
Write a farewell from a circus to its favourite town."""


def code():
    """The 164 prompts of HumanEval, from the Arrow file itself: the image has no reader for it. A column of texts is a list of 165 offsets, then the texts."""
    b = open(CODE, "rb").read(); at = b.index(b"from typing import List\n\n\ndef has_close_elements"); start = b.rindex(b"\0\0\0\0", 0, at - 165 * 4 + 4); O = [int.from_bytes(b[start + 4 * i:start + 4 * i + 4], "little") for i in range(165)]; X = [b[at + x:at + y].decode() for x, y in zip(O, O[1:])]
    if O[0] or O != sorted(O) or len(X) != 164 or not all("def " in x and ('"""' in x or "'''" in x) for x in X): raise RuntimeError("the file of HumanEval is not laid out as expected")
    return ["Complete this Python function. Give the whole function and a short explanation.\n\n```python\n" + x.strip() + "\n```" for x in X]


def http(url, path, body=None):
    r = urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=600).read())


class Gauge(threading.Thread):
    """How many requests run at once, from the server itself."""
    def __init__(self, url): super().__init__(daemon=True); self.url = url; self.seen = []; self.on = True

    def run(self):
        while self.on:
            try: self.seen.append(sum(float(l.split()[-1]) for l in urllib.request.urlopen(self.url + "/metrics", timeout=20).read().decode().splitlines() if l.startswith("vllm:num_requests_running")))
            except OSError: pass
            time.sleep(0.5)


def ask(url, out):
    os.makedirs(out, exist_ok=True); model = http(url, "/v1/models")["data"][0]["id"]; want = E.get("MODELS_CLIENTS", "").split() or list(CLIENTS); bad = 0
    for kind in E.get("MODELS_PROMPTS", "").split() or KINDS:
        prompts = dict(chat=lambda: CHAT.split("\n"), writing=lambda: WRITING.split("\n"), code=code)[kind](); r = random.Random(f"models {kind}"); r.shuffle(prompts); done = []; have = {c: [0, 0] for c in want}; t0 = time.time(); gauge = Gauge(url); gauge.start(); lock = threading.Lock()
        with ThreadPoolExecutor(16) as pool: ids = list(pool.map(lambda q: http(url, "/tokenize", dict(model=model, messages=[dict(role="user", content=q)], chat_template_kwargs=dict(enable_thinking=False)))["tokens"], prompts))

        def one(job):
            c, i, n = job; b = dict(model=model, prompt=ids[i % len(ids)], max_tokens=LENGTH)
            if c == "greedy": b.update(PLAIN, temperature=0.0)
            elif c == "seed": b.update(PLAIN, temperature=0.7, top_p=0.9, seed=n + 1)
            else: b.update(CLIENTS[c], logprobs=20, return_tokens_as_token_ids=True)
            t = time.time()
            try: x = http(url, "/v1/completions", b)
            except Exception as e: x = dict(error=f"{type(e).__name__}: {e} {e.read().decode(errors='replace') if hasattr(e, 'read') else ''}"[:400])
            with lock:
                if c in have: done.append(dict(request=b, response=x, start=t, end=time.time(), client=c, prompt=kind)); have[c][0] += 1; have[c][1] += (x.get("usage") or {}).get("completion_tokens", 0)
                elif "error" in x: done.append(dict(neighbour=c, response=x))
        for turn in range(PASSES):
            jobs = []
            for c in want:
                n, got = have[c]; more = FIRST if not turn else 0 if got >= TOKENS or not got else math.ceil((TOKENS - got) / (got / n)) + 1; jobs += [(c, n + k, 0) for k in range(more)]      # each prompt at most once in the first pass: equal greedy answers would say nothing new
            if not jobs: break
            jobs += [(c, r.randrange(len(ids)), 1000 * turn + k) for k in range(max(len(jobs) // 8, 24)) for c in ("greedy", "seed")]; r.shuffle(jobs)
            with ThreadPoolExecutor(ROWS) as pool: list(pool.map(one, jobs))
        gauge.on = False; lost = [x for x in done if "error" in x["response"]]; bad += len(lost); done = [x for x in done if "request" in x]; done.sort(key=lambda x: x["start"])
        with gzip.open(f"{out}/{kind}.jsonl.gz", "wt", compresslevel=1) as f: [f.write(json.dumps(x) + "\n") for x in done]
        print(f"{kind}: {len(done)} answers, {sum(t for _, t in have.values()):,} tokens in {time.time() - t0:.0f} s, {turn + (turn == PASSES - 1 and bool(jobs))} passes, {statistics.median(gauge.seen or [0]):.0f} requests in the batch (median), {len(lost)} failed" + (f": {lost[0]['response']['error'][:200]}" if lost else ""), flush=True)
    return 2 if bad else 0


def judge(folders):
    """One line for each cell, from check.json of the program."""
    program = os.path.abspath(E.get("CHECK") or os.path.join(H, "..", "kit", "check.py")); name = E.get("MODELS_AS", "check"); worst = 0
    for d in folders:
        D = json.load(open(d + "/defaults.json")); cells = []
        for kind in [k for k in KINDS if os.path.exists(f"{d}/{k}.jsonl.gz")]:
            t = time.time(); o = f"{d}/{name}-{kind}"; p = subprocess.run([sys.executable, program, "--log", f"{d}/{kind}.jsonl.gz", "--defaults", json.dumps(D), "--out", o], capture_output=True, text=True); seconds = time.time() - t
            if not os.path.exists(o + "/check.json") or p.returncode not in (0, 1, 2): print(f"{d.split('/')[-1]} | {kind} | the program did not run: {p.stderr[-300:]}"); worst = 2; continue
            K = json.load(open(o + "/check.json"))["kinds"]; print(f"  {os.path.basename(d)}, {kind}: exit code {p.returncode}, {seconds:.0f} s to read", flush=True)
            with gzip.open(f"{d}/{kind}.jsonl.gz", "rt") as f: asked = list(dict.fromkeys(json.loads(l)["client"] for l in f))
            for c in sorted(asked, key=list(CLIENTS).index):
                v = {**PLAIN, **D, **CLIENTS[c]}; v["top_k"] = max(v["top_k"], 0); v.pop("repetition_penalty")
                if not v["temperature"]: v.update(top_p=1.0, top_k=0, min_p=0.0)
                k = next((k for k in K if all(abs(k["values"][n] - x) < 1e-9 for n, x in v.items())), None); m = (k or {}).get("measured") or {}
                cells.append(dict(prompt=kind, client=c, state=k["state"] if k else "not judged", tokens=k["tokens"] if k else 0, answers=k["answers"] if k else 0, forbidden=k["forbidden"] if k else 0, evidence=k["evidence"] if k else None, fit=m.get("fit"), left_out=m["skipped"] / m["tokens"] if m.get("tokens") else None, open=m["open"] / m["tokens"] if m.get("tokens") else None, accused=k["accused"] if k else None, words=k["words"] if k else "", short=k["short"] if k else ""))
        json.dump(dict(program=program, cells=cells), open(f"{d}/{name}-cells.json", "w"), indent=1); show(d, cells)
    return worst


def show(d, cells):
    for x in cells:
        part = "" if x["left_out"] is None else f"; {x['left_out']:.0%} of the rows left out, {x['open']:.0%} open"; print(f"CELL {os.path.basename(d)} | {x['prompt']} | {TEXT[x['client']]} | {x['state'].upper() if x['state'] == 'wrong' else x['state']} | {x['answers']} answers, {x['tokens']:,} tokens; {x['forbidden']} forbidden" + (f"; evidence 10^{x['evidence']:.1f}, fit {x['fit']:.2g}" if x["evidence"] is not None and x["fit"] is not None else "") + part + (f"; seen after {x['accused']:,} tokens: {x['words'][:140]}" if x["state"] == "wrong" else ""), flush=True)


def total(folder):
    import glob
    name = E.get("MODELS_AS", "check"); F = {os.path.basename(os.path.dirname(f)): json.load(open(f))["cells"] for f in sorted(glob.glob(f"{folder}/*/{name}-cells.json"))}
    for d, cells in F.items():
        wrong = [f"{x['prompt']}/{x['client']}" for x in cells if x["state"] == "wrong"]; blind = [f"{x['prompt']}/{x['client']}" for x in cells if x["state"] not in ("wrong", "right")]; L = [x["left_out"] for x in cells if x["left_out"] is not None]
        print(f"TOTAL {d}: {len(wrong)} of {len(cells)} cells accused ({' '.join(wrong) or 'none'}); not measured: {' '.join(blind) or 'none'}; {sum(x['tokens'] for x in cells):,} tokens; rows left out {min(L):.0%} to {max(L):.0%}" if L else f"TOTAL {d}: {len(wrong)} of {len(cells)} cells accused")
        if d == "newest": print(f"BAR, newest build, no cell accused: {'met' if not wrong else 'MISSED'}")
        if d == "0.35.0": m = {x["prompt"]: x["state"] == "wrong" for x in cells if x["client"] == "min_p"}; print(f"BAR, 0.35.0, the lost token seen with min_p and top_p for each kind of prompt: {'met' if len(m) == 3 and all(m.values()) else 'MISSED'} ({', '.join(f'{k} {v}' for k, v in m.items())}); other cells accused: {' '.join(w for w in wrong if not w.endswith('/min_p')) or 'none'}")


if __name__ == "__main__":
    a = sys.argv[1:]; sys.exit(ask(*a[1:]) if a[0] == "ask" else judge(a[1:]) if a[0] == "judge" else total(a[1]))
