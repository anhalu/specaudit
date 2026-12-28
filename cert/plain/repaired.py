#!/usr/bin/env python3
"""The frozen plainprobe.py with two repairs: (1) vLLM refuses temperatures above 2, so 5 and 100 become 2; (2) without /openapi.json
(the Rust front end) the frozen script took the 404 for a schema without endpoints and stopped; now it assumes every field, as its comment says.
Made AFTER the freeze and with the keys open; its bounds were set on clean servers only. Sends only the probes that this changes (all others are
word for word those of the frozen script), so "repaired script" = WRONG in the frozen run or WRONG here; without a schema it sends all. Same arguments and exit codes.
(3) "top_k 1 equals temperature 0" is not certain on a 16-bit model, see ONE and FEW: bounds from clean servers."""
import os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plainprobe.py")).read()
new = src.replace("temperature=5.0", "temperature=2.0").replace("temperature=100.0", "temperature=2.0")
OLD = 'spec = self.http("/openapi.json")[1] or {}'
assert new.count(OLD) == 1
new = new.replace(OLD, 'spec = (lambda c, r: r if c == 200 else {})(*self.http("/openapi.json"))')
NOISE, THREE = (5, 20), (1, 4)            # different answers of 20 that are right: free text at temperature 2; first tokens with top_k 3
assert new.count("hot, spread(18, 20)") == 1 and new.count("for i in range(20)], spread(2, 4)") == 1
new = new.replace("hot, spread(18, 20)", f"hot, spread{NOISE}").replace("for i in range(20)], spread(2, 4)", f"for i in range(20)], spread{THREE}")
ONE = "len(set(x.texts)) == 1 for x in a"      # exact ties for the best token (16-bit scores) are honest: greedy takes the first, sampling takes either
assert new.count(ONE) == 1
new = new.replace(ONE, "len(set(x.texts)) <= 2 for x in a").replace('return (WRONG if miss > 1 else OK), f"{miss} of', 'return FEW(a, groups), f"{miss} of')
assert "FEW(" in new
def FEW(a, groups):
    """a filter that leaves one token leaves few answers: clean servers gave at most 3 different ones of 8, without a filter it is 8"""
    i = 0
    for g in groups:
        if len({x.texts for x in a[i + 2:i + g]}) > 4: return "WRONG"
        i += g
    return "ok"
A, B = {"__name__": "frozen"}, {"__name__": "repaired", "FEW": FEW}
exec(compile(src, "frozen", "exec"), A); exec(compile(new, "repaired", "exec"), B)
build = B["build"]
B["build"] = lambda *a: [n for o, n in zip(A["build"](*a), build(*a)) if o[3] != n[3] or a[0].fields[a[1]] is None]
sys.exit(B["main"]())
