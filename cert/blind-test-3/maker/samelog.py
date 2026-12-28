"""Whole server logs of all labels of a server, line numbers kept, clocks and process numbers taken out: which lines are not in every log? samelog.py <folders of runs>"""
import glob, re, sys
T = {}
for R in sys.argv[1:]:
    for f in sorted(glob.glob(f"{R}/*/*/server.log")):
        g, l = f.split("/")[-3:-1]; s = set()
        for y in open(f, errors="replace").read().split("\n"):
            y = re.sub(r"\x1b\[[0-9;]*m", "", y.split("\r")[-1])
            if re.search(r"CUDA graphs \(|throughput|leaked semaphore|SpecDec", y) or not y.strip(): continue
            y = re.sub(r"JIT kernel warmup \((\d+) compile keys\).*", r"JIT kernel warmup (\1 compile keys)", y); y = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+|\d\d-\d\d \d\d:\d\d:\d\d|(EngineCore )?pid[= ]\d+|(process) \[\d+\]|127\.0\.0\.1:\d+|vllm_dist_\w+|\d+(\.\d+)? secs|\d+\.\d+ (s|seconds|GiB)\b|\d+\.\d+s\b", "_", y); s.add(re.sub(r"\d+\.\d+", "F", y).strip()[:240])
        T.setdefault(g, {})[l] = s
for g, t in T.items():
    print(g, "labels", len(t))
    for k in sorted(set().union(*t.values())):
        v = [l for l in t if k in t[l]]
        if len(v) < len(t): print("  in", len(v), v if len(v) < 6 else "", k)
