#!/usr/bin/env python3
"""The page of cause.py and the scorer: a made-up page with taken-over groups. With OLD.py and saved cause.json files: the old and the new program differ in printing only.
test_cause_page.py [OLD.py cause.json ...]"""
import ast, copy, json, os, subprocess, sys, tempfile
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cause
SCORE = os.path.join(H, "..", "..", "..", "cert", "e1", "score_cause.py")


def made_up():
    """Four accused groups at completions and chat; the list of a neighbour was shown at chat only. Built by the code of cause.py itself, on a bench that answers from a table."""
    class B:
        D = {}; picks = []; known = {}; beside = [dict(value="top_k"), dict(value="allowed_token_ids")]
        def case(self, e, near, m, v, sent, only=None): return e, near, only
        def one(self, e, near, m, v, sent): return dict(state="right" if near == "alone" else "wrong", seen="")
        def ask(self, X): return [dict(state="wrong" if e == "chat" and only == 1 else "right") for e, near, only in X]
    S = cause.Search(B(), set(), ["chat", "completions"]); S.base = lambda e, m: dict(mode=m, sent={}); S.R = {"chat": {}, "completions": {}}; G = []
    for turn in (0, 1):
        for i, e in enumerate(("completions", "chat", "completions")):
            g = dict(group=f"g{i}", endpoint=e, mode="greedy", value="nothing", sent={}, near="end", text=f"{e}, nothing set")
            if any(r["group"] == g["group"] for r in G): continue
            state, x = S.group(g)
            if state == "not settled" and not turn: continue
            G.append(dict(group=g["group"], endpoint=e, text=g["text"], state=state, causes=[list(k) for k in x] if state == "explained" else [], why="" if state == "explained" else x))
    G.append(dict(group="g3", endpoint="chat", text="chat, x", state="not settled", causes=[], why="made up")); C = []
    for k, c in S.causes.items(): c["groups"] = [r["group"] for r in G if list(k) in r["causes"]]; C.append(c)
    return C, G


def test_made_up():
    C, G = made_up(); before = copy.deepcopy((C, G)); L = cause.page(C, G, [], [], 1.0); print("\n".join(L[:6])); assert (C, G) == before
    assert L[0].startswith("CAUSES: 1 named. Of 4 accused groups: explained 1, taken over from another endpoint 2, not settled 1, right when asked again 0, not asked 0;"), L[0]
    assert "Explains 1 group: g1. Taken over from another endpoint for 2 groups: g2, g0" in L[2] and any("taken over from another endpoint, not shown here" in x for x in L)
    d = tempfile.mkdtemp(); os.makedirs(d + "/cause-1"); open(d + "/exit.tsv", "w").write("check\t1\tx\t1\t1\ncause\t1\tx\t1\t1\n"); json.dump(dict(causes=C, groups=G, seconds=1.0, requests=1), open(d + "/cause-1/cause.json", "w"))
    r = json.loads(subprocess.run([sys.executable, SCORE, "THIRD:" + d], capture_output=True, text=True, check=True).stdout.splitlines()[0]); assert (r["explained"], r["taken over"], r["not settled"], r["accused"]) == (1, 2, 1, 4), r
    print("made-up page: right in cause.py and in score_cause.py")


def test_printing_only(old, pages):
    a, b = (ast.parse(open(f, encoding="utf-8").read()) for f in (old, os.path.join(H, "cause.py"))); A, N = ({getattr(x, "name", None) or ast.dump(x): x for x in t.body[1:]} for t in (a, b))      # without the text at the head of the file
    assert set(N) - set(A) == {"taken", "page"} and not set(A) - set(N), (set(N) ^ set(A)); changed = [k for k in A if ast.dump(A[k]) != ast.dump(N[k])]; assert changed == ["causes"], changed
    x, y = ([ast.dump(s) for s in t["causes"].body] for t in (A, N)); i = next(i for i, (p, q) in enumerate(zip(x, y)) if p != q); j = next(j for j, (p, q) in enumerate(zip(x[::-1], y[::-1])) if p != q); body = A["causes"].body
    print("changed statements of causes(), old:", [ast.unparse(s)[:60] for s in body[i:len(x) - j]]); print("new:", [ast.unparse(s)[:90] for s in N["causes"].body[i:len(y) - j]])
    assert len(y) - j - i == 1; lines = ast.Module(body[i:len(x) - j], []); names = {n.id for s in lines.body for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}; print("names the old statements set:", sorted(names))
    for f in pages:
        J = json.load(open(f)); C, G = J["causes"], J["groups"]; was = copy.deepcopy((C, G)); env = dict(vars(cause), C=C, result=G, bad=G, texts=[], beam=[], t0=0.0, time=type("T", (), dict(time=staticmethod(lambda: J["seconds"])))); exec(compile(ast.fix_missing_locations(lines), old, "exec"), env); assert (C, G) == was
        L = cause.page(C, G, [], [], J["seconds"]); assert (C, G) == was; M = env["L"]; assert M[1:] == L[1:], f; print(f"{f}: {len(G)} groups, {len(C)} causes: only the first line differs\n  old {M[0]}\n  new {L[0]}")


if __name__ == "__main__":
    test_made_up()
    if len(sys.argv) > 2: test_printing_only(sys.argv[1], sys.argv[2:])
