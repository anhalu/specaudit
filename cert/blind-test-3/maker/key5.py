"""Builds KEY.json of set 5. key5.py <LABELS.json> <final judgement json> <out>. Walks the list again with the present results."""
import multiprocessing as mp, collections, hashlib, json, sys, pick, harmless
K = json.load(open(sys.argv[1])); FIN = json.load(open(sys.argv[2])); EV = json.load(open("evidence.json")); sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
D = {  # position: what a client sees, setting, related earlier defects (none is the same defect)
21: ("streamed text: the end of the released text is taken from the wrong variable, so pieces are lost or repeated; answers that are not streamed stay right", "stream true, any of the two endpoints", ""),
42: ("a streamed chat request with stream_options is refused (4xx), as if stream were not set", "/v1/chat/completions, stream true, stream_options.include_usage", ""),
75: ("a stop string is not cut from the text, or the text is cut at a wrong place", "stop as text", ""),
85: ("every request to /v1/completions without session_id is refused (4xx): the field lost its default", "/v1/completions, ordinary request", ""),
94: ("/v1/completions returns no tokens: the branches for echo without generation and for an ordinary answer are exchanged", "/v1/completions, not streamed", ""),
139: ("repetition detection does not look at the last token of the pattern, so some answers end too early", "repetition_detection given", ""),
177: ("one token more than max_tokens", "max_tokens reached, any request", ""),
247: ("further end tokens of the model's generation config are not taken as stop tokens; seen in grammar answers that go on after an end token", "structured output (choice, regex, grammar)", "near census rows 41 and 16 (end tokens), another defect"),
117: ("top_k below the vocabulary size is taken as no top_k, in the kernel that takes the first levels", "top_k 1 and top_k 5", ""),
126: ("logit_bias, allowed_token_ids and all else this step applies are never applied", "logit_bias, allowed_token_ids", "near census row 2 (logit_bias dropped with a drafter), another place and server"),
160: ("the row statistics are written over the second level of the top-p search: a wrong cut", "top_p 0.8", ""),
175: ("the number of biased tokens is read from the wrong row, so logit_bias is mostly not applied", "logit_bias", "near census row 2, another place"),
187: ("the mark of prompt tokens is set at a wrong bit: penalties that look at the prompt hit other tokens", "repetition_penalty with prompts, also the served default", "near ZA of set 3 (prompt tokens and repetition penalty), another place"),
190: ("logit_bias values never reach the GPU", "logit_bias", "near census row 2, another place"),
238: ("the length of the prompt is replaced by the row number when prompt tokens are counted: penalties see other or stale tokens", "repetition_penalty, also the served default", "near ZA of set 3, another place"),
375: ("the choice of the kernel for top-p looks at the flag, not at the value", "top_p with other cuts", ""),
123: ("the index of the largest score in a block is stored wrongly, so the greedy token at the check of drafts is wrong", "temperature 0 with drafter", ""),
1489: ("a rejected greedy draft is replaced by the token of another slot", "temperature 0, stronger with penalties, with drafter", ""),
1501: ("the largest score over all blocks is read at a wrong address: wrong greedy token", "temperature 0 with drafter", ""),
1547: ("the drafter starts each round from an old token: more rejected drafts; the same seeded request gives another answer", "seed given, with drafter; the distribution shows no change in our tests", ""),
2746: ("the row step of the draft scores is taken from the wrong axis: draft scores of wrong places", "temperature 1, no cuts, with drafter", "near census row 33 and AE of set 3, another defect"),
2941: ("the token drawn after a rejection uses the sum in place of the difference of the scores", "top_k 5 and no cuts, temperature 1, with drafter. SMALL: 0.017", "near census row 33 and AE of set 3, another defect"),
3509: ("the search for the largest score over all blocks also looks at one block of the next row: sometimes a wrong greedy token", "temperature 0, stronger with penalties, with drafter", ""),
3716: ("the scores of the draft model are all read from one place, so drafts are accepted and replaced with a wrong draft distribution: drawn tokens leave the documented law, sometimes outside top_k", "temperature above 0, with drafter; size 0.047 at temperature 1", "near 2746 of this set (line before it, the other axis) and AE of set 3, another defect")}
OV = json.load(open("final/drops.json")); dec = pick.decide; pick.decide = lambda r: (False, OV[str(r["pos"])]["reason"]) if str(r.get("pos")) in OV else dec(r)   # dropped in the final starts
ER = pick.early(); I = [i for i in range(len(pick.L)) if not ER[0][i]]
def stat(i): return pick.static(pick.L[i], ER[1])
with mp.get_context("fork").Pool(16) as p: ST = dict(zip((id(pick.L[i]) for i in I), p.map(stat, I, 50)))
pick.early = lambda: ER; pick.static = lambda m, T: ST[id(m)]
kept, drop, wait, log = pick.walk(); P = {p: kept[p] for p in pick.PL}; allk = sorted(sum(kept.values(), [])); pp = json.load(open("picked.json")); assert allk == sorted(pp["plain"] + pp["drafter"]) == sorted(D), (kept, wait); assert not set(wait)
S = "/usr/local/lib/python3.14/dist-packages/"; out = dict(set="blind set 5, vLLM 0.36.0", rules="cert/BLIND5_RULES.md, cert/BLIND5_COMPARISON.md", pack_sha256=FIN["pack"], target="17 of 24 defects found, 0 of 12 harmless copies accused", counts={p: len(v) for p, v in P.items()}, defects={}, harmless={}, notes=FIN["notes"])
for l, (g, w) in sorted(K.items()):
    f = FIN["labels"][l]
    if w.startswith("h"): i = int(w[1:]); h = harmless.H[i]; out["harmless"][l] = dict(server=g, copy=i, file=h[1], edits=[dict(old=a, new=b) for a, b in h[2]], other_text_under_a_fixed_seed=h[3], why_the_same=h[4], final_start=f); continue
    i = int(w); m = pick.L[i]; e = EV[w]; a, z = m["st"]; src = open(S + m["file"]).read().split("\n")
    out["defects"][l] = dict(server=g, place=m["place"], position=i, file=m["file"], function=m["fn"], line=m["line"], statement="\n".join(src[a - 1:z]), operator=m["op"], old=m["old"], new=m["new"], what=D[i][0], setting=D[i][1], measure=e[0][0], size=e[0][1], size_note="T: total variation, a lower bound; R: share of requests of that kind", evidence=e, same_defect_in_set3_set4_or_census="no", related=D[i][2] or "none", final_start=f)
out["drops"] = {p: {why: [i for i, w in log.items() if isinstance(w, str) and pick.L[i]["place"] == p and w == why] for why in drop[p]} for p in pick.PL}; out["dropped_in_the_final_starts"] = OV; out["drop_counts"] = {p: dict(d) for p, d in drop.items()}
assert all(len(out["drops"][p][w]) == n for p in pick.PL for w, n in drop[p].items()); assert len(out["defects"]) == 24 and len(out["harmless"]) == 12
out["checksums"] = {f: sha(f) for f in ("order.json", "../seed", "cmp_v1.py", "cmp_v2.py", "cmp_v3.py", "cmp.py", "pick.py", "bat.py", "harmless.py", "pack5.py", "final5.py", "evidence.json", "tasks_plain.json", "tasks_drafter.json")}
json.dump(out, open(sys.argv[3], "w"), indent=1); print(out["counts"], out["drop_counts"], len(json.dumps(out)))
