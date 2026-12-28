"""known.py DATA: for every Dynamo build the plain script's own verdict at Responses on the six values that the plan lists as known to be lost
there, and at chat and completions on min_p. Settles the known accusations by the plain requests of the same build (plan, section 6, point 5)."""
import glob, re, sys
V = ["frequency_penalty", "presence_penalty", "repetition_penalty", "logit_bias", "min_p", "top_k", "temperature", "top_p"]; first = True
for f in sorted(glob.glob(sys.argv[1] + "/d12*/Y/plain-*/screen.txt"), key=lambda f: re.search(r"d(12\d\d)/", f)[1]):
    X = dict(((m[1], m[2]), m[3]) for m in re.finditer(r"(?m)^(\S+) +(\S+) +(\S+.*)$", open(f, errors="replace").read()))
    if first: print("build," + ",".join("responses " + v for v in V) + ",chat min_p,completions min_p"); first = False
    print(re.search(r"d(12\d\d)/", f)[1], *[X.get(("responses", v), "-") for v in V], X.get(("chat", "min_p"), "-"), X.get(("completions", "min_p"), "-"), sep=",")
