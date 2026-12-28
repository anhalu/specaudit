"""frontend.py DATA BUILD...: the start log's line on the chosen front end, per server of the named builds (12DD, or smoke folders of 26 December)."""
import glob, os, re, sys
print("| build | folder | server | line in the start log |\n|---|---|---|---|")
for b in sys.argv[2:]:
    for f in sorted(glob.glob(f"{sys.argv[1]}/*-bw*v{b}*/*/server.log")):
        t = re.sub(r"\x1b\[[0-9;]*m", "", open(f, errors="replace").read())
        L = sorted(set(re.findall(r"Frontend selection:.*", t))) or ["no such line"]
        p = f.split("/"); print(f"| {b[2:]} December | {p[-3]} | {p[-2]} | {'; '.join(L)[:300]} |")
