"""Own test battery of the set maker: bat.py <url> <plain|drafter> <out.json.gz> [seed offset] [only,kinds] [factor]. Sends every kind of request mixed into shared batches; keeps the answers and the broken rules."""
import asyncio, gzip, json, os, random, re, sys, time
import aiohttp
from transformers import AutoTokenizer
U, G, OUT = sys.argv[1:4]; S0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0; ONLY = set(sys.argv[5].split(",")) if len(sys.argv) > 5 and sys.argv[5] not in ("", "-") else None; FX = float(sys.argv[6]) if len(sys.argv) > 6 else 1
R0 = "MODELS/"; M = R0 + ("Qwen3-1.7B" if G == "drafter" else "Qwen3-0.6B"); TK = AutoTokenizer.from_pretrained(M); CON = 32 if G == "drafter" else 64
EOS = {TK.eos_token_id, TK.convert_tokens_to_ids("<|endoftext|>")}; sid = lambda s: TK.encode(s, add_special_tokens=False)
P = ["Once upon a time", "The city of", "In the year 1984,", "My favourite food is", "The best way to learn", "Yesterday I saw a", "The president said that", "def add(a, b):\n", "Water boils at", "She opened the door and", "A list of colours: red, blue,", "The train to London leaves",
     "Dear Sir or Madam,", "The most important thing in life", "During the winter we", "Scientists have found", "1, 2, 3, 4,", "The cat and the dog", "To make bread you need", "He never thought that", "On the first day of school", "The price of oil", "If I were you", "Music is"]
Q = ["Name three animals.", "What is 2+2?", "Say hello.", "Tell me a short joke.", "What is the capital of France?", "Write one sentence about rain.", "Give me a word that rhymes with cat.", "Who are you?"]
Z = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0); SV = dict(temperature=.9, top_p=.85, top_k=40, min_p=.04, presence_penalty=.6, frequency_penalty=.4, repetition_penalty=1.15)
C, H, B = "/v1/completions", "/v1/chat/completions", "/v1/chat/completions/batch"; LONG = " ".join(f"Item {i}: the number {i * 7 % 101} is written here." for i in range(170)); NT = dict(chat_template_kwargs=dict(enable_thinking=False))
SCH = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12}, "age": {"type": "integer", "minimum": 0, "maximum": 99}}, "required": ["name", "age"], "additionalProperties": False}
AL = sorted({x for w in " red blue green the a and is of city".split() for x in sid(" " + w)[:1]}); BIAS = sid(" the")[0]
co = lambda **k: lambda i: (C, dict(dict(prompt=P[i % 24], max_tokens=32), **k)); ch = lambda **k: lambda i: (H, dict(dict(messages=[dict(role="user", content=Q[i % 8])], max_tokens=32, **NT), **k))
K = {   # kind: (number, request, documented rule tested beside the general ones)
 "served": (128, co()), "t1": (128, co(**Z)), "t07": (128, co(**dict(Z, temperature=.7))), "t15": (48, co(**dict(Z, temperature=1.5))), "topk5": (128, co(**dict(Z, top_k=5))), "topp8": (128, co(**dict(Z, top_p=.8))), "minp1": (128, co(**dict(Z, min_p=.1))), "minptopp": (96, co(**dict(Z, min_p=.1, top_p=.9))), "all3": (96, co(**dict(Z, temperature=.8, top_k=20, top_p=.9, min_p=.05))),
 "topkbig": (48, co(**dict(Z, top_k=2000))), "topk1": (48, co(**dict(Z, top_k=1))), "pres": (128, co(**dict(Z, presence_penalty=1.0))), "freq": (128, co(**dict(Z, frequency_penalty=.8))), "rep": (128, co(**dict(Z, repetition_penalty=1.3))), "pen3": (96, co(**dict(Z, presence_penalty=.5, frequency_penalty=.5, repetition_penalty=1.2))), "greedy": (64, co(**dict(Z, temperature=0))), "greedypen": (48, co(temperature=0)),
 "biasup": (48, co(**dict(Z, logit_bias={str(BIAS): 3}))), "biasban": (48, co(**dict(Z, logit_bias={str(BIAS): -100}))), "biasforce": (24, co(**dict(Z, logit_bias={str(BIAS): 100}, max_tokens=8))), "allowed": (48, co(**dict(Z, allowed_token_ids=AL, max_tokens=12))), "bad1": (48, co(**dict(Z, bad_words=["the", "city"]))), "bad2": (48, co(**dict(Z, bad_words=["of the", "in the"]))),
 "minstop": (64, co(**dict(Z, min_tokens=8, stop_token_ids=sid(".")[:1] + sid(",")[:1]))), "mineos": (64, ch(**dict(Z, min_tokens=12, max_tokens=24))), "ignore": (32, ch(**dict(Z, ignore_eos=True, max_tokens=40))), "stopstr": (48, co(**dict(Z, stop=[" the", "."]))), "stopinc": (48, co(**dict(Z, stop=[" the", "."], include_stop_str_in_output=True))), "stopid": (48, co(**dict(Z, stop_token_ids=sid(" the") + sid(",")))), "minstopstr": (32, co(**dict(Z, stop=[" the"], min_tokens=10))),
 "max1": (32, co(max_tokens=1)), "n3": (32, co(n=3, max_tokens=16)), "badngreedy": (4, co(n=2, temperature=0, max_tokens=8)), "echo": (24, co(echo=True, return_token_ids=False, max_tokens=8)), "lp5": (48, co(**dict(Z, logprobs=5))), "lpserved": (48, co(logprobs=20)), "lpids": (24, co(**dict(Z, logprobs=1, logprob_token_ids=AL[:4]))), "plp": (16, co(prompt_logprobs=3, max_tokens=4)), "echolp": (12, co(echo=True, return_token_ids=False, logprobs=2, max_tokens=4)), "tokid": (12, co(logprobs=2, return_tokens_as_token_ids=True, max_tokens=8)),
 "ids": (24, lambda i: (C, dict(prompt=sid(P[i % 24]), max_tokens=16))), "many": (16, lambda i: (C, dict(prompt=[P[i % 24], P[(i + 5) % 24]], max_tokens=16))), "trunc": (16, lambda i: (C, dict(prompt=LONG, truncate_prompt_tokens=9 + i, max_tokens=12))), "truncr": (16, lambda i: (C, dict(prompt=LONG, truncate_prompt_tokens=9 + i, truncation_side="right", max_tokens=12))), "special": (24, ch(skip_special_tokens=False, max_tokens=60)),
 "regex": (24, co(**dict(Z, structured_outputs=dict(regex="[a-c]{3}-[0-9]{2}")))), "choice": (24, co(**dict(Z, structured_outputs=dict(choice=["yes", "no", "maybe later"])))), "json": (24, ch(**dict(Z, structured_outputs=dict(json=SCH), max_tokens=60))), "grammar": (16, co(**dict(Z, structured_outputs=dict(grammar='root ::= "x" ("+" "x")* "=" "y"')))), "rfjson": (16, ch(response_format=dict(type="json_schema", json_schema=dict(name="p", schema=SCH)), max_tokens=60)), "jsonstop": (16, ch(**dict(Z, structured_outputs=dict(json=SCH), stop_token_ids=sid(","), max_tokens=60))),
 "beam": (12, co(use_beam_search=True, n=3, temperature=0, max_tokens=8)), "beamlen": (12, ch(use_beam_search=True, n=3, temperature=0, max_tokens=12, length_penalty=2.0)), "beamallow": (8, co(use_beam_search=True, n=3, temperature=0, max_tokens=6, allowed_token_ids=AL)),
 "stream": (32, co(stream=True, stream_options=dict(include_usage=True))), "streamstop": (24, co(**dict(Z, stream=True, stop=[" the", "."]))), "streamn": (12, co(stream=True, n=2, max_tokens=12)), "streamint": (12, co(stream=True, stream_interval=4, stream_options=dict(include_usage=True, continuous_usage_stats=True))), "streamlp": (16, co(stream=True, logprobs=3)), "chstream": (24, ch(stream=True, stream_options=dict(include_usage=True))), "chstreamlp": (12, ch(stream=True, logprobs=True, top_logprobs=2, max_tokens=12)),
 "chat": (64, ch()), "chatz": (64, ch(**Z)), "chatmct": (24, lambda i: (H, dict(messages=[dict(role="user", content=Q[i % 8])], max_completion_tokens=9 + i % 9, **NT))), "chatn": (16, ch(n=2, logprobs=True, top_logprobs=4, max_tokens=16)), "chatcont": (16, lambda i: (H, dict(messages=[dict(role="user", content=Q[i % 8]), dict(role="assistant", content="Well, the")], add_generation_prompt=False, continue_final_message=True, max_tokens=16))), "chatecho": (8, lambda i: (H, dict(messages=[dict(role="user", content=Q[i % 8]), dict(role="assistant", content="Well, the")], add_generation_prompt=False, continue_final_message=True, echo=True, max_tokens=16))), "chatdef": (24, lambda i: (H, dict(messages=[dict(role="user", content=Q[i % 8])], max_tokens=48))), "chatsys": (16, lambda i: (H, dict(messages=[dict(role="system", content="Answer in French."), dict(role="user", content=Q[i % 8])], max_tokens=24, **NT))), "chatpen": (32, ch(**dict(Z, repetition_penalty=1.3, frequency_penalty=.6))), "chatstop": (24, ch(**dict(Z, stop=["a", "!"]))),
 "batch": (16, lambda i: (B, dict(messages=[[dict(role="user", content=Q[(i + j) % 8])] for j in range(3)], max_tokens=24, **NT))), "batchz": (16, lambda i: (B, dict(messages=[[dict(role="user", content=Q[(i + j) % 8])] for j in range(3)], max_tokens=24, **NT, **Z))),
 "repdet": (24, co(**dict(Z, temperature=.3, repetition_detection=dict(max_pattern_size=3, min_pattern_size=1, min_count=3), logit_bias={str(BIAS): 7}, max_tokens=60))), "long": (12, lambda i: (C, dict(prompt=LONG + " " + P[i % 24], max_tokens=16))), "salt": (8, lambda i: (C, dict(prompt=LONG, cache_salt="s" * (9 + i), max_tokens=8))), "far": (8, co(**dict(Z, max_tokens=400, ignore_eos=True))), "again": (24, co()), "againz": (24, co(**Z)), "negseed": (12, co(seed=-5)), "prio": (4, co(priority=0, max_tokens=8)),
 "w_t1": (128, co(**dict(Z, seed=None, logprobs=20, return_tokens_as_token_ids=True))), "w_topk5": (128, co(**dict(Z, top_k=5, seed=None, logprobs=20, return_tokens_as_token_ids=True))), "w_topp8": (128, co(**dict(Z, top_p=.8, seed=None, logprobs=20, return_tokens_as_token_ids=True))), "w_t07": (96, co(**dict(Z, temperature=.7, min_p=.05, seed=None, logprobs=20, return_tokens_as_token_ids=True))),
 "maxnone": (6, lambda i: (H, dict(messages=[dict(role="user", content="Say hello.")], **NT))), "suffixbad": (2, co(suffix="x")), "badn": (2, co(n=0)), "badtopp": (3, co(top_p=1.5)), "badtopp0": (3, co(top_p=0.0)), "badtemp": (3, co(temperature=-1.0)), "badminp": (3, co(min_p=1.5)), "badrep": (3, co(repetition_penalty=0.0)), "badpres": (3, co(presence_penalty=3.0)), "badfreq": (3, co(frequency_penalty=-2.5)), "badmin": (3, co(min_tokens=40, max_tokens=5)), "badbias": (3, co(logit_bias={"99999999": 1})), "badallow": (3, co(allowed_token_ids=[99999999])), "badlen": (2, lambda i: (C, dict(prompt=LONG * 24, max_tokens=5))), "badlp": (2, co(logprobs=-1)), "badtopk": (2, co(top_k=-5)),
}
REF4 = {k for k in K if k.startswith("bad") and k not in ("bad1", "bad2")} | {"suffixbad"}
CELL = {"d_t1": Z, "d_served": {}, "d_topk5": dict(Z, top_k=5), "d_topp8": dict(Z, top_p=.8), "d_rep": dict(Z, repetition_penalty=1.3)}   # draws without a seed
def law(row, q, seen=()):   # the documented set of tokens that may come, from the raw log-probabilities of the server; only without penalties
    t = q["temperature"]; L = sorted(((v / t, k) for k, v in row.items()), reverse=True); return L
def rules(kind, path, q, r):
    e = []; full = {**SV, **{k: v for k, v in q.items() if k in SV}}; cs = r["choices"]; bz = path == B; mt = q.get("max_completion_tokens") or q.get("max_tokens"); np = len(q["prompt"]) if path == C and isinstance(q["prompt"], list) and isinstance(q["prompt"][0], str) else len(q["messages"]) if bz else 1; n = q.get("n", 1) * np
    if len(cs) != n or sorted(c["i"] for c in cs) != list(range(n)): e.append("number of choices")
    u = r["usage"]; tot = sum(len(c["ids"]) for c in cs)
    if u and not q.get("use_beam_search") and q.get("return_token_ids", True) and u.get("completion_tokens") != tot: e.append("usage")
    if u and r["pids"] and np == 1 and u.get("prompt_tokens") != len(r["pids"]): e.append("prompt usage")
    if u and u.get("total_tokens") != u.get("prompt_tokens", 0) + u.get("completion_tokens", 0): e.append("total usage")
    if q.get("return_token_ids") is False:
        return sorted(set((["no echo"] if any(not (c["t"] or "").startswith(q["prompt"]) or c["t"] == q["prompt"] for c in cs) else []) + (["usage"] if u and u.get("completion_tokens") != q["max_tokens"] and all(c["f"] == "length" for c in cs) else [])))
    st = [q["stop"]] if isinstance(q.get("stop"), str) else q.get("stop") or []; si = set(q.get("stop_token_ids") or []); mn = q.get("min_tokens", 0); ends = si | (EOS if not q.get("ignore_eos") else set())
    for c in cs:
        d = c["ids"]; f = c["f"]; t = c["t"] or ""
        if mt and len(d) > mt: e.append("max_tokens passed")
        if f == "length" and mt and len(d) != mt: e.append("length before max_tokens")
        if f not in ("length", "stop", "repetition", "repetition_detected"): e.append(f"finish reason")
        if mt and len(d) < mt and f == "length": e.append("too short")
        if any(x in ends for x in d[:-1][max(0, mn - 1):]): e.append("went on after an end token")
        if mn and any(x in ends for x in d[:mn - (0 if f != "stop" else 0)][:mn - 1 if len(d) >= mn else None]): e.append("end token before min_tokens")
        if mn and len(d) < mn: e.append("shorter than min_tokens")
        if f == "stop" and d and not st and d[-1] not in ends and "structured_outputs" not in q and "response_format" not in q and not q.get("use_beam_search"): e.append("stop without a reason")
        for s in st:
            if s in (t if not q.get("include_stop_str_in_output") else t[:-len(s)] if t.endswith(s) else t) and not mn: e.append("stop string in the text")
        if st and f == "stop" and c["sr"] is None and d and d[-1] not in ends: e.append("no stop reason")
        if "allowed_token_ids" in q and not set(d) <= set(q["allowed_token_ids"]) | (EOS if q.get("use_beam_search") else set()): e.append("token not allowed")
        for w in q.get("bad_words", []):
            if any(d[k:k + len(x)] == x for x in (sid(w), sid(" " + w)) for k in range(len(d))): e.append("bad word")
        for a, v in (q.get("logit_bias") or {}).items():
            if v == -100 and int(a) in d: e.append("banned token")
            if v == 100 and any(x != int(a) for x in d): e.append("token not forced")
        so = q.get("structured_outputs") or {}
        if f == "stop" or so.get("choice") or so.get("regex"):
            if so.get("regex") and not re.fullmatch(so["regex"], t): e.append("regex")
            if so.get("choice") and t not in so["choice"]: e.append("choice")
            if so.get("grammar") and not re.fullmatch(r"x(\+x)*=y", t): e.append("grammar")
            if (so.get("json") or "response_format" in q) and not (si and d and d[-1] in si):
                try: j = json.loads(t); ok = set(j) == {"name", "age"} and isinstance(j["age"], int) and 0 <= j["age"] <= 99 and isinstance(j["name"], str) and len(j["name"]) <= 12
                except Exception: ok = False
                if not ok: e.append("json")
        if d and not st and not q.get("echo") and not q.get("use_beam_search"):
            w = TK.decode(d, skip_special_tokens=q.get("skip_special_tokens", True) is not False)
            if w != t and not (d[-1] in si | EOS and w.startswith(t)) and "\ufffd" not in w + t: e.append("text is not that of the tokens")
        if q.get("echo") and path == C and not (t or "").startswith(q["prompt"]): e.append("no echo")
        if c["lp"] is not None and d and not q.get("echo"):
            if len(c["lp"]) != len(d): e.append("number of log-probabilities")
            k = q.get("top_logprobs") if path == H else q["logprobs"]
            for x, row in zip(c["lp"], c["top"] or []):
                if row is None: continue
                if x > 1e-3 or sum(2.718281828 ** v for v in row.values()) > 1.02: e.append("log-probability above 1"); break
                if "logprob_token_ids" not in q and k and not k <= len(row) <= k + 1 and not any("\ufffd" in z for z in row) and len(row) < k - 2: e.append("number of top log-probabilities"); break
            if kind == "lpserved": pass
    return sorted(set(e))
def norm(path, q, r):
    out = []
    for c in r["choices"]:
        l = c.get("logprobs"); lp = top = None
        if l and path == C: lp = l["token_logprobs"]; top = l.get("top_logprobs")
        elif l and l.get("content") is not None: lp = [x["logprob"] for x in l["content"]]; top = [{y["token"]: y["logprob"] for y in x["top_logprobs"]} for x in l["content"]]
        out.append(dict(i=c["index"], ids=c.get("token_ids") or ([] if q.get("return_token_ids", True) else sid(c["text"] if path == C else c["message"].get("content") or "")), t=c["text"] if path == C else c["message"].get("content") or "", f=c["finish_reason"], sr=c.get("stop_reason"), lp=lp, top=top, toks=(l or {}).get("tokens") if path == C else None, pl=c.get("prompt_logprobs")))
    p = r["choices"][0].get("prompt_token_ids") if path == C else r.get("prompt_token_ids"); return dict(choices=out, usage=r.get("usage"), pids=p, pl=r.get("prompt_logprobs"))
async def one(s, path, q):
    q = dict(dict(return_token_ids=True), **q, model=M)
    for attempt in (0, 1):
        try:
            async with s.post(U + path, json=q) as h:
                if h.status != 200: return dict(code=h.status, err=(await h.text())[:300])
                if not q.get("stream"): return norm(path, q, await h.json())
                A = {}; us = None; pid = None
                async for ln in h.content:
                    ln = ln.decode().strip()
                    if not ln.startswith("data: ") or ln == "data: [DONE]": continue
                    x = json.loads(ln[6:]); us = x.get("usage") or us
                    if "error" in x: return dict(code=500, err=str(x)[:300])
                    pid = pid or x.get("prompt_token_ids")
                    for c in x["choices"]:
                        a = A.setdefault(c["index"], dict(index=c["index"], text="", token_ids=[], finish_reason=None, stop_reason=None, parts=0)); a["text"] += c["text"] if path == C else c["delta"].get("content") or ""; a["token_ids"] += c.get("token_ids") or []; a["parts"] += 1; pid = pid or c.get("prompt_token_ids")
                        a["finish_reason"] = c.get("finish_reason") or a["finish_reason"]; a["stop_reason"] = c.get("stop_reason") or a["stop_reason"]; l = c.get("logprobs")
                        if l and path == C: b = a.setdefault("logprobs", dict(token_logprobs=[], top_logprobs=[], tokens=[])); [b[k].extend(l.get(k) or []) for k in b]
                        elif l and l.get("content"): a.setdefault("logprobs", dict(content=[]))["content"] += l["content"]
                for a in A.values(): a["message"] = dict(content=a["text"]); a["prompt_token_ids"] = pid
                return norm(path, q, dict(choices=[A[k] for k in sorted(A)], usage=us, prompt_token_ids=pid))
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as x:
            if attempt or isinstance(x, asyncio.TimeoutError): return dict(code=0, err=repr(x)[:200])
            await asyncio.sleep(1)
async def main():
    t0 = time.time(); J = []; res = {}
    for k, v in K.items():
        if ONLY and k not in ONLY: continue
        for i in range(max(1, round(v[0] * FX))):
            path, q = v[1](i); q = dict({"seed": 1000 * S0 + i * 13 + 7}, **q)
            for rpt in range(2 if k in ("again", "againz") else 1): J.append((k, i, path, q, rpt))
    if not ONLY or ONLY & set(CELL):
        for k, q in CELL.items():
            if not ONLY or k in ONLY: J += [(k, i, C, dict(q, prompt=P[i % 3], max_tokens=1, n=50, ignore_eos=True), 0) for i in range(max(3, round(60 * FX)))]
    random.Random(5).shuffle(J); sem = asyncio.Semaphore(CON); dead = [0]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90), connector=aiohttp.TCPConnector(limit=CON)) as s:
        async def go(j):
            k, i, path, q, rpt = j
            async with sem:
                if dead[0] > 20: r = dict(code=0, err="server gone")
                else: r = await one(s, path, q)
            if r.get("code") == 0: dead[0] += 1
            if k in CELL:
                r = dict(r, bad=[], draws=[c["ids"][:1] for c in r["choices"]]) if "choices" in r else r; r.pop("choices", None); r.pop("pl", None)
            elif "code" not in r:
                try: r["bad"] = rules(k, path, q, r)
                except Exception as x: r["bad"] = ["not readable: " + repr(x)[:80]]
                if k in REF4: r["bad"].append("accepted a value out of range")
            elif 400 <= r["code"] < 500 and k not in REF4: r["bad"] = ["refused a valid value"]
            res.setdefault(k, {})[f"{i}.{rpt}"] = r
        await asyncio.gather(*map(go, J))
    json.dump(dict(group=G, seed=S0, seconds=round(time.time() - t0, 1), res=res), gzip.open(OUT, "wt")); n5 = sum(r.get("code", 200) >= 500 or r.get("code") == 0 for v in res.values() for r in v.values())
    print("requests", len(J), "seconds", round(time.time() - t0, 1), "server errors", n5, "broken rules", {k: sum(bool(r.get("bad")) for r in v.values()) for k, v in res.items() if any(r.get("bad") for r in v.values())})
asyncio.run(main())
