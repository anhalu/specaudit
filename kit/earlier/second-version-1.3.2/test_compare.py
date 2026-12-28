"""Tests of compare.py on small made-up check.json files. python3 test_compare.py"""
import json, os, random, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import compare as C
HERE = os.path.dirname(os.path.abspath(__file__)); D = tempfile.mkdtemp(); n = 0


def run(seed, rows={}, text={}, impossible=(), endpoint="chat", also=None, untold=None, left=(), defaults={}):
    """rows: {value: log10 of the evidence}; text: {test: corrected p}; impossible: values with a token that cannot come; left: values whose requests leave the others to the defaults of the server."""
    global n; n += 1; G = []
    for v in ("temperature", "top_p", "top_k", "min_p", "temperature and min_p"):
        for e in ("chat", "responses"):
            x = rows.get(v, -0.3) if e == endpoint else -0.3; bad = v in impossible and e == (also or endpoint)
            G.append(dict(value=v, endpoint=e, near="alone", mode="sampled", sent={v: 1} if v in left else {**{o: 1 for o in C.VALUES}, v: 1}, state="wrong" if bad or x >= 5.1 else "right", seen="1 of 9 tokens cannot come with the declared values" if bad else "x", evidence=x, parts=[x] * 3, untold=untold))
    T = [dict(test=t, family="chances" if t.startswith("chances") else "pairs", p=text.get(t, 1.0), note="") for t in ("chances, board all three: as written", "a top_p that drops nothing, board: min_p", "chances, board top_k: as written")]; wrong = any(c["state"] == "wrong" for c in G) or any(z["p"] <= .001 for z in T)
    p = os.path.join(D, f"{n}.json"); json.dump(dict(groups=G, text=dict(state="right", tests=T, lists=[]), draws=dict(state="right", evidence=0.0, what=""), seed=seed, engine="vllm", version="1", model="m", defaults=defaults, first="WRONG" if wrong else "NOTHING WRONG", not_judged=[], n=n), open(p, "w")); return p


def ask(old, new, *more): r = subprocess.run([sys.executable, os.path.join(HERE, "compare.py"), "--old", *old, "--new", *new, *more], capture_output=True, text=True); return r.returncode, r.stdout


clean = lambda *s: [run(x) for x in s]; three = {"chances, board all three: as written": 1e-9}; pair = {"a top_p that drops nothing, board: min_p": 1e-9}
code, page = ask(clean(1, 2), clean(3, 4)); assert code == 0 and "NOTHING NEW" in page
code, page = ask(clean(1, 2), [run(3, dict(min_p=9)), run(4, dict(min_p=8))]); assert code == 1 and "NEW PROBLEM: min_p" in page
code, page = ask([run(3, dict(min_p=9)), run(4, dict(min_p=8))], clean(1, 2)); assert code == 0 and "No longer shown" in page and "never a proof" in page
code, page = ask(clean(1, 2), [run(3, dict(min_p=9)), run(4)]); assert code == 3 and "too few" in page                                           # one of two runs
code, page = ask(clean(1), [run(3, dict(min_p=9))]); assert code == 3                                                                           # one run a side is never enough
code, page = ask([run(1, text=three), run(2, text=three)], [run(3, dict(min_p=9), three), run(4, text=three)]); assert code == 0 and "Known" in page      # explained by the board with all three
code, page = ask([run(1, text=three), run(2, text=three)], [run(3, dict(temperature=9), three), run(4, dict(temperature=9), three)]); assert code == 1 and "NEW PROBLEM: temperature" in page      # a second problem beside a known one
code, page = ask(clean(1, 2), [run(3, text=three), run(4, text=three)]); assert code == 1 and "one of" in page.splitlines()[0]                   # no value is named
code, page = ask(clean(1, 2), [run(3, text={**three, **pair}), run(4, text=three)]); assert code == 1 and "NEW PROBLEM: min_p\n" in page           # the board where min_p alone cuts names it
code, page = ask([run(1, impossible=["min_p"], endpoint="responses"), run(2, impossible=["min_p"], endpoint="responses")], [run(3, dict(min_p=9)), run(4, dict(min_p=9))]); assert code == 3 and "at chat" in page      # moved, not added
old = [run(s, impossible=["min_p"], endpoint="responses") for s in (1, 2, 5)]; both = [run(s, dict(min_p=9), impossible=["min_p"], also="responses") for s in (3, 4, 6)]
code, page = ask(old, both); assert code == 1 and "NEW PROBLEM: min_p at chat" in page.splitlines()[0]                                             # an old problem at responses does not hide a new one at chat
code, page = ask(both, old); assert code == 0 and "No longer shown" in page and "min_p at chat" in page
code, page = ask([run(s, impossible=["min_p"], endpoint="responses", text=pair) for s in (1, 2)], both); assert code == 3                           # the old side shows it on a board too, which has no endpoint
code, page = ask([run(s, impossible=["min_p"], endpoint="responses", untold=["1"]) for s in (1, 2)], both); assert code == 3                        # not told apart is not right
assert ask(old[:2], both[:2])[0] == 3                                                                                                              # two requests that caught it do not show that it is tied to responses
served = dict(min_p=.04, top_p=.85); known = [run(s, dict(min_p=9), defaults=served) for s in (1, 2)]
code, page = ask(known, [run(s, dict(min_p=9, temperature=9), left=["temperature"], defaults=served) for s in (3, 4)]); assert code == 3 and "may be the known problem with min_p" in page      # temperature, but min_p was on by default and is known wrong
code, page = ask(known, [run(s, dict(min_p=9, temperature=9), defaults=served) for s in (3, 4)]); assert code == 1 and "NEW PROBLEM: temperature" in page.splitlines()[0]                    # every value written out: called
code, page = ask(clean(1, 2), [run(s, dict(temperature=9), left=["temperature"], defaults=served) for s in (3, 4)]); assert code == 1 and "defaults of the server that were on too: min_p, top_p" in page      # nothing known: called, with the defaults
code, page = ask([run(s, dict(temperature=9), left=["temperature"], defaults=served) for s in (1, 2)], [run(s, dict(min_p=9), left=["min_p"], defaults=served) for s in (3, 4)]); assert code == 3      # the same the other way round
code, page = ask([run(s, dict(temperature=9), left=["temperature"], defaults=served) for s in (1, 2)], known); assert code == 1                      # min_p by itself, which the old runs asked too and found right
code, page = ask([run(1), run(2, dict(min_p=2))], [run(3, dict(min_p=9)), run(4, dict(min_p=9))]); assert code == 3 and "1 runs of the other side are suspicious" in page
assert ask(clean(1, 2), [run(3, text=three), run(4, text=three)], "--only", "text")[0] == 1
code, page = ask(known, [run(s, impossible=["min_p"], defaults=served) for s in (3, 4)]); assert code == 1 and "in another way" in page and "NEW PROBLEM: min_p" in page      # seldom before, ignored now
code, page = ask([run(s, impossible=["min_p"]) for s in (1, 2)], [run(s, impossible=["min_p"]) for s in (3, 4)]); assert code == 0                  # the same symptom on both sides
one = run(1); assert ask([one, one], clean(3, 4))[0] == 2 and ask(["/nowhere"], clean(1))[0] == 2 and ask([one], [os.path.join(HERE, "compare.py")])[0] == 2
assert C.side([C.load(run(1, dict(min_p=3))), C.load(run(2, dict(min_p=3)))])["rows", "min_p"]["wrong"] and not C.side([C.load(run(1, dict(min_p=3))), C.load(run(1, dict(min_p=3)))])["rows", "min_p"]["wrong"]      # independent runs add up; runs with one seed do not
assert abs(C.miss(2, 2, 2) - 1 / 16) < 1e-9 and C.miss(1, 1, 1) == .25 and C.miss(1, 2, 2) > .1 and C.miss(2, 3, 3) < .1

# a right server: tokens from a known chance, e-values of a likelihood ratio; bar lowered to 20 so that errors are seen
r = random.Random(1); import math
def e(): k = sum(r.random() < .5 for _ in range(40)); return k * math.log10(.7 / .5) + (40 - k) * math.log10(.3 / .5)
N = 40000; hit = sum(C.mean([x + y, C.mean([x, y])]) >= math.log10(20) for x, y in ((e(), e()) for _ in range(N))); assert hit / N <= 1 / 20, hit / N
print("all tests passed; combined e-value above 20 in", f"{hit / N:.2%} (at most 5%)")
