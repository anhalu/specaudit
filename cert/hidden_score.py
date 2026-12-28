import glob, json, re, sys
S = json.load(open(sys.argv[1] + "/hidden.json"))
for i, (t, f) in enumerate(zip(S, sorted(glob.glob(sys.argv[1] + "/*-hidden.json.txt")))):
    x = open(f).read().strip().splitlines(); last = [l for l in x if "tokens:" in l and "left" in l or "NO POINT LEFT" in l][-1]; near = [l for l in x if l.startswith("against")]
    print(f"{i + 1:2} | {'on the grid' if i < 8 else 'between points'} | sent {t} | {last.strip()} | {near[0] if near else 'neighbours not tested (more than 12 left)'}")
