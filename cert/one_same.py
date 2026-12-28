#!/usr/bin/env python3
"""Is the judging code of kit/check.py the code of kit/answercheck.py and kit/pathcheck.py? Compares the syntax trees of all functions, classes and constants, after the few names that had to change. usage: one_same.py [kit folder]"""
import ast, os, sys
K = sys.argv[1] if sys.argv[1:] else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../kit")
REN = dict(judge="judge_token", examine="examine_traffic", evidence="evidence_traffic", plus="merge", add="plus", LEAK="LEAKS", in_words="in_words_traffic")      # of answercheck.py; pathcheck.py keeps its names


def parts(f, ren):
    t = ast.parse(open(os.path.join(K, f), encoding="utf-8").read()); out = {}
    for n in ast.walk(t):
        if isinstance(n, ast.Name): n.id = ren.get(n.id, n.id)
        if isinstance(n, ast.FunctionDef): n.name = ren.get(n.name, n.name)
    for n in t.body:
        if isinstance(n, ast.ClassDef):
            for m in n.body: out[f"{n.name}.{getattr(m, 'name', 'text')}"] = ast.dump(m)
        elif isinstance(n, ast.FunctionDef): out[n.name] = ast.dump(n)
        elif isinstance(n, ast.Assign): out[ast.unparse(n.targets[0])] = ast.dump(n)
    return out


new, bad = parts("check.py", {}), 0; known = set(); FINE = ("write", "main", "PLACES", "measure", "bar", "examine", "prepare", "check", "repeat", "Client.model_files", "DRAWS", "RARE", "table")      # the report and the command are new; PLACES of answercheck.py belongs to its own requests, which check.py does not send. Changed on purpose in the final program: the bar of the goodness of fit (measure), the share of the rows (bar), the third reading (examine, and prepare and model_files for the size of the vocabulary), the text part (check), pieces of characters in Responses (examine, prepare) and an accusation by one answer alone (repeat). DRAWS, RARE and table of answercheck.py are other things with the same name
for f, ren in (("answercheck.py", REN), ("pathcheck.py", {})):
    old = parts(f, ren); same = [k for k in old if new.get(k) == old[k]]; other = [k for k in old if k in new and new[k] != old[k]]; known |= set(same)
    print(f"{f}: {len(same)} of {len(old)} parts are the same in check.py; not in it: {', '.join(k for k in old if k not in new)}; different: {', '.join(other) or 'none'}"); bad += len([k for k in other if k not in FINE])
print("new in check.py:", ", ".join(k for k in new if k not in known)); sys.exit(bool(bad))
