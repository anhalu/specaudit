#!/usr/bin/env python3
"""Is an answer whose tokens are named by their text judged like the same answer with token ids?   as_text.py KIT TOKENIZER PROCESSES FOLDER...
Takes the saved answers of chat, batch chat and completions, which carry ids, names their tokens as the Responses endpoint of vLLM does (engine/logprobs.py), and judges both. A token that cannot come by its text, but can by its id, is a
mistake of the reading. "before": the same with the rule of the first candidate, which did not look for pieces of characters."""
import os, re, sys
from collections import Counter
KIT, TOK, N, *D = sys.argv[1:]; sys.argv = ["path_again.py", "--kit", KIT, "--tokenizer", TOK, "--out", "/dev/null", "--processes", N, *D]
import path_again as pa
pc = pa.pc; judge = pc.judge; unclear = pc.unclear; total = Counter()


def renamed(steps, tok, memo):
    """The steps with the names of the Responses endpoint."""
    def one(t):
        if t not in memo: memo[t] = tok.decode([t])
        return memo[t]

    def name(t, before):
        if not one(t).endswith("\ufffd"): return one(t)
        for n in range(1, len(before) + 1):
            c = before[-n:]; full = tok.decode(c + [t])
            if full.endswith("\ufffd"): continue
            k = len(c)
            while k and one(c[k - 1]).endswith("\ufffd"): k -= 1
            head = tok.decode(c[:k]) if k else ""; return full[len(head):] if full.startswith(head) else full
        return ""
    out = []; ids = [s[0] for s in steps]
    for i, (t, x, top) in enumerate(steps): b = ids[max(i - 4, 0):i]; out.append([name(t, b), x, [[name(u, b), y] for u, y in top]])
    return out


def both(c, D, others, ask, size, run):
    c["not"] = "only compared here"; c["U"] = []
    if not c["answers"] or not isinstance(c["answers"][0]["steps"][0][0], int) or c["p"]["allowed"] is not None or c["p"]["bad"] or c["p"]["min_tokens"] or c["p"]["budget"] is not None: return
    judge(c, D, others, ask, size, map); c["not"] = "only compared here"
    a = {k: v for k, v in c.items() if k not in ("R", "U", "not")}; a["answers"] = [dict(x, steps=renamed(x["steps"], ask.tok, MEMO), prompt=list(x["prompt"])) for x in c["answers"]]; follows = any(c["p"][n] != pc.API[n] for n in pc.PENALTIES)
    for word, rule in (("now", unclear), ("before", lambda *x: False)):
        pc.unclear = rule; b = dict(a, U=[], answers=[dict(x) for x in a["answers"]]); judge(b, D, others, ask, size, map); R = b["R"]; own = {(x["id"], x["step"]) for k in ("bad", "weak") for x in c["R"][k]}; new = [x for k in ("bad", "weak") for x in R[k] if (x["id"], x["step"]) not in own]
        total[word, "used"] += R["used"]; total[word, "wrong only by text"] += len(new); total[word, "groups"] += bool([x for x in R["bad"] if (x["id"], x["step"]) not in own])
        for x in new[:2]: print(f"  {word}: {c['group']} {c['endpoint']} {c['mode']} {x['id']} step {x['step']} token {ascii(x['token'])} {x['why'][:150]}")
    pc.unclear = unclear; total["ids", "used"] += c["R"]["used"]; total["ids", "groups with penalties"] += follows; total["ids", "groups"] += 1


MEMO = {}; pc.judge = both; pc.repeat = lambda *x: None
if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK); prompts = [l.strip() for l in open(os.path.join(KIT, "prompts.txt"), encoding="utf-8") if l.strip()]
    for d in D: m = re.search(r"/seed-(\d+)$", d); k = (int(m[1]) - 1) * 37 % len(prompts) if m else 0; total.clear(); pa.again(d, tok, prompts[k:] + prompts[:k], map); print("/".join(d.split("-sa-")[-1:]), {" ".join(k): v for k, v in sorted(total.items())}, flush=True)
