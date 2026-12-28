#!/usr/bin/env python3
"""Descriptive only, never part of a verdict: blocks.py FOLDER ... (folders with check.json and text.json.gz of kit/check.py; --all also shows labels that are not concerned, for a test of this script)
If a label is accused ONLY by pair tests on the boards of the text: in how many requests lie the draws that differ? The program counts the 64 answers of a request as independent, which can overstate the evidence when one request meets moved scores.
The saved answers are judged again by the unchanged kit/pathself2.py; majority() is watched, not changed. A request on a board has 64 answers, except batch chat (1) and the penalties (1 answer of 8 tokens)."""
import gzip, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); K = os.path.join(H, "..", "..", "kit"); sys.path.insert(0, K); import pathself as S, pathself2 as P
SEEN = {}; whole = P.majority


def watch(name, family, triples, chance=0.5): SEEN[name] = list(triples); return whole(name, family, SEEN[name], chance)


def size(name): return 1 if ": batch" in name or "penalty left out" in name else None if "left out, board: all endpoints" in name else P.FAN


def one(d, all_=False):
    x = json.load(open(d + "/check.json")); T = x["text"] or {}; bad = T.get("bad", []); board = [z for z in bad if z.get("family") == "pairs" and "board" in z["test"]]
    only = bool(board) and len(board) == len(bad) and not any(k for _, _, _, k in T.get("lists", [])) and x["evidence"]["rows"] != "wrong" and x["evidence"]["draws"] != "wrong"; r = dict(label=os.path.basename(d.rstrip("/")), only_board_pairs=only, tests=[])
    if only or all_:
        k = json.load(gzip.open(d + "/text.json.gz", "rt")); k = k.get("text", k) if "exchanges" not in k else k; prompts = [l.strip() for l in open(K + "/prompts.txt", encoding="utf-8") if l.strip()]; n = (k["seed"] - 1) * 37 % len(prompts); prompts = prompts[n:] + prompts[:n]; SEEN.clear(); P.majority = watch
        try: again = P.check(None, k["model"], prompts, k["defaults"], k["tokens"], k["room"], k["seed"], saved=k)[0]
        finally: P.majority = whole
        r["same_as_run"] = {z["test"]: z["p"] for z in again["tests"]} == {z["test"]: z["p"] for z in T["tests"]}
        for z in (board if only else [z for z in again["tests"] if z["family"] == "pairs" and "board" in z["test"]][:2]):
            t = SEEN[z["test"]]; n = size(z["test"]); at = [i for i, s in enumerate(t) if S.odd(*s) is not None]; w = {i // n for i in at} if n else None; r["tests"].append(dict(test=z["test"], p=z["p"], sets=len(t), differ=len(at), odd=sum(S.odd(*t[i]) is True for i in at), requests_with_a_difference=None if w is None else len(w), all_in_one_request=len(w) == 1 if w else None))
        r["all_in_one_request"] = all(V) if (V := [z["all_in_one_request"] for z in r["tests"] if z["all_in_one_request"] is not None]) else None
    return r


if __name__ == "__main__":
    a = sys.argv[1:]; A = "--all" in a
    for d in a:
        if d != "--all": print("BLOCKS " + json.dumps(one(d, A)), flush=True)
