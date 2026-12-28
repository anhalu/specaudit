"""Do all starts look alike? samestart.py <folder of a run>: start part of each server.log (up to the first answer), numbers taken out, compared within each group."""
import collections, glob, os, re, sys
R = sys.argv[1]; bad = 0
def norm(s):
    s = re.sub(r"\x1b\[[0-9;]*m", "", s); s = s.split("\r")[-1]; s = re.sub(r"\([A-Za-z]+ pid=\d+\)|pid=\d+", "", s); s = re.sub(r"vllm_dist_\w+", "vllm_dist", s); s = re.sub(r"\d\d-\d\d \d\d:\d\d:\d\d", "", s); s = re.sub(r"\|[^|]*\| *\d+/(\d+) \[.*", r"| \1", s); return re.sub(r"0x[0-9a-f]+|[0-9a-f]{8}-[0-9a-f-]+|\d+(\.\d+)?(e-?\d+)?", "N", s).strip()
for g in ("plain", "drafter"):
    T = {}; Q = {}
    for f in sorted(glob.glob(f"{R}/{g}/*/server.log")):
        l = f.split("/")[-2]; x = [re.sub(r"\r[^\n]*\r", "\r", y) for y in open(f, errors="replace").read().split("\n")]; i = next((k for k, y in enumerate(x) if '"GET /health' in y or '"POST' in y or '"GET /v1' in y), len(x))
        T[l] = collections.Counter(norm(y) for y in x[:i]); T[l].pop("", None); Q[l] = (open(os.path.dirname(f) + "/patch.txt").read(), len([y for y in x if re.search(r"WARNING|ERROR", y)]), sum(T[l].values()))
    A = collections.Counter(k for t in T.values() for k in t); n = len(T); print(g, "labels", n, "| patch text", len({q[0] for q in Q.values()}), "| start lines", sorted({q[2] for q in Q.values()}), "| warnings and errors in the whole log", sorted({q[1] for q in Q.values()}))
    for k, c in A.items():
        cs = {t[k] for t in T.values()}
        if c < n or len(cs) > 1: bad += 1; print("   differs: in", c, "of", n, "| counts", sorted(cs), "|", ",".join(sorted(l for l in T if k in T[l]))[:60], "|", k[:230])
print("lines that differ:", bad)
