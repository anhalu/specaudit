#!/usr/bin/env python3
"""A rival of kit/pathcheck.py that reads no rows: the sampling values in the server's own log (--enable-log-requests) against what each request of the plan sent, or left to the default.
It sees what the front end decided, for each request. It cannot see what the engine did with it, and the log line of vLLM shows neither logit_bias nor allowed_token_ids.
usage: pathlog.py server.log plan.json [out.json]      exit code: 0 all agree, 1 some disagree, 2 nothing could be compared"""
import ast, json, re, sys
from collections import Counter
VALUES = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"); LISTS = dict(min_tokens=0, thinking_token_budget=None, bad_words=[]); HIDDEN = ("logit_bias", "allowed_token_ids")
LINE = re.compile(r"Received request (\S*?path-(\d+)\S*): params: SamplingParams\((.*)\), lora_request")
API = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)


def field(text, name):
    """One value of the logged line; None if the line does not show it."""
    m = re.search(rf"(?:^|, ){name}=(\[.*?\](?=, \w+=)|[^,]+)", text)
    try: return ("shown", ast.literal_eval(m.group(1))) if m else None
    except (ValueError, SyntaxError): return None


def expected(r, defaults):
    """What must be logged: the value sent, else the server's default, else the engine's own. A greedy request loses its filters."""
    p = {n: r["sent"].get(n, (defaults or {}).get(n, API[n])) for n in VALUES}; p["top_k"] = max(p["top_k"], 0)
    if p["temperature"] == 0: p.update(top_p=1.0, top_k=0, min_p=0.0)
    return {**p, **{n: r["sent"].get(n, v) for n, v in LISTS.items()}}


def main(log, plan, out=None):
    plan = json.load(open(plan)); wanted = {r["id"]: r for r in plan["requests"]}; lines = {}; last = {}
    for l in open(log, encoding="utf-8", errors="replace"):
        m = LINE.search(l)
        if m: lines.setdefault("path-" + m.group(2), []).append(m.group(3))
    found = []; unseen = Counter(); compared = 0
    for i, r in wanted.items():
        for text in lines.get(i, []):                                           # batch chat logs one line for each conversation
            compared += 1
            for n, want in expected(r, plan["defaults"]).items():
                if plan["defaults"] is None and n in VALUES and n not in r["sent"]: continue
                got = field(text, n)
                if got is None: unseen[n] += 1; continue
                got = max(got[1], 0) if n == "top_k" else got[1]
                if got != want and not (isinstance(got, float) and want is not None and abs(got - want) < 1e-9): found.append(dict(id=i, endpoint=r["endpoint"], who=r["who"], value=r["value"], near=r["near"], field=n, sent=r["sent"].get(n, "left out"), expected=want, logged=got))
    hidden = Counter(n for r in wanted.values() for n in HIDDEN if n in r["sent"]); missing = [i for i in wanted if i not in lines]; groups = Counter((x["endpoint"], x["field"], str(x["sent"]), x["expected"] if not isinstance(x["expected"], list) else "list", str(x["logged"])) for x in found)
    print(f"{'NOT COMPARED' if not compared else 'DISAGREE' if found else 'AGREE'}: {compared} logged requests compared, {len({x['id'] for x in found})} disagree; {len(missing)} of {len(wanted)} requests of the plan have no such line (beam search logs another one)")
    for (e, n, sent, want, got), k in groups.most_common(): print(f"- {e}: {n} was {'left out' if sent == 'left out' else 'sent as ' + sent[:60]}, so it must be {want}; the log says {got[:60]} ({k} lines)")
    for n, k in {**hidden, **unseen}.items(): print(f"- not compared: {n}, the log does not show it ({k} requests)")
    if out: json.dump(dict(compared=compared, disagree=found, missing=missing, not_shown={**hidden, **unseen}), open(out, "w"))
    return 2 if not compared else int(bool(found))


if __name__ == "__main__": sys.exit(main(*sys.argv[1:]))
