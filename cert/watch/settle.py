"""One file for the settling: settle.py ANSWERS.json HEAD.md [thinking] > OUT.md. The head names build, start line, endpoint and values; below it every plain request with its answers, counted. Nothing of the check is in it."""
import collections, json, re, sys

print(open(sys.argv[2]).read().rstrip() + "\n\n## Requests and answers\n")
C = collections.OrderedDict()
for q in json.load(open(sys.argv[1])):
    b = dict(q["body"]); seeded = b.pop("seed", None) is not None
    C.setdefault((q["path"], q.get("what", ""), json.dumps(b), seeded), []).extend(q["answers"])
for n, ((path, what, body, seeded), A) in enumerate(C.items(), 1):
    print(f"### {n}. {path}: {what}\n\nRequest, sent {len(A)} times{', with seeds 0 to %d' % (len(A) - 1) if seeded else ', no seed'}:\n\n    {body}\n")
    think = []; T, first, ends, use, bad = collections.Counter(), [], collections.Counter(), collections.Counter(), collections.Counter()
    for s, x in A:
        if s != 200: bad[(s, x[:400])] += 1; continue
        j = json.loads(x); u = j.get("usage") or {}; use[u.get("completion_tokens", u.get("output_tokens"))] += 1
        if "output" in j: t = "".join(("[reasoning item] %s [end of it] " if o["type"] == "reasoning" else "%s") % "".join(c.get("text", "") for c in (o.get("content") or [])) for o in j["output"]); ends[j.get("status")] += 1
        else:
            c = j["choices"][0]; m = c.get("message") or {}; r = m.get("reasoning") or m.get("reasoning_content"); t = c["text"] if "text" in c else (f"[field reasoning] {r} [end of it] " if r else "") + (m.get("content") or ""); ends[c["finish_reason"]] += 1; l = c.get("logprobs")
            if l and "content" in l and l["content"]: first.append([(p["token"], round(p["logprob"], 3), [(o["token"], round(o["logprob"], 3)) for o in p["top_logprobs"]]) for p in l["content"]])
            elif l and l.get("tokens"): first.append([(t_, round(p, 3), sorted(((k, round(v, 3)) for k, v in (o or {}).items()), key=lambda o: -o[1])) for t_, p, o in zip(l["tokens"], l["token_logprobs"], l["top_logprobs"])])
        T[t] += 1; e = re.search(r"(.*?)(</think>|\[end of it\])(.*)", t, re.S); think.append(len(e[1].replace("<think>", "").replace("[field reasoning]", "").replace("[reasoning item]", "").split()) if e and e[3].strip() else None)
    for (s, x), k in bad.items(): print(f"- status {s}, {k} times: `{x}`")
    if not T: print(); continue
    print(f"Status 200: {sum(T.values())}. Ended by: {dict(ends)}. Different answers: {len(T)}. Tokens generated (number: answers): {dict(sorted(use.items(), key=lambda o: -o[1])[:8])}\n\n| times | answer |\n|---|---|")
    for t, k in T.most_common(10): print(f"| {k} | {json.dumps(t[:260], ensure_ascii=False).replace('|', chr(92) + '|')} |")
    if len(T) > 10: print(f"| {sum(T.values()) - sum(k for _, k in T.most_common(10))} | {len(T) - 10} further answers |")
    if len(sys.argv) > 3: z = sorted(x for x in think if x is not None); print(f"\nAnswers in which the thinking ended and text followed: **{len(z)} of {len(think)}**" + (f"; words in the thinking there: {z[0]} to {z[-1]}, median {z[len(z) // 2]}" if z else ""))
    if first:
        print("\nTokens at each position after the same beginning, with the log-probabilities that the server reports there:\n\n| position | beginning seen | tokens generated there (times) | reported, the first 10 |\n|---|---|---|---|")
        at = collections.OrderedDict()
        for a in first:
            for i, (tok, _, top) in enumerate(a): at.setdefault(tuple(p[0] for p in a[:i]), []).append((tok, top))
        for pre, v in sorted(at.items(), key=lambda o: (len(o[0]), -len(o[1]))):
            if len(v) >= 20: print(f"| {len(pre) + 1} | {len(v)} | {', '.join(json.dumps(t, ensure_ascii=False) + ' ' + str(k) for t, k in collections.Counter(t for t, _ in v).most_common())} | {', '.join(json.dumps(t, ensure_ascii=False) + ' ' + str(p) for t, p in v[0][1][:10])} |")
    print()
