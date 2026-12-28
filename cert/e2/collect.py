#!/usr/bin/env python3
"""One folder with every started label, from the folders of all runs: collect.py RESULT RUNFOLDER ...    Links only, nothing is copied, changed or judged.
A label whose server never started has no ways.jsonl and is left out (the calls of 26 December that stopped before a server started). A label found twice in one stage is an error."""
import glob, json, os, sys


def main(res, *runs):
    top = res + "/all"; starts = {}; old = {}
    for r in runs:
        for stage in ("main", "after", "old"):
            for g in ("plain", "drafter"):
                base = f"{r}/{stage}-{g}"
                S = {}
                for line in open(base + "/launch.txt", errors="replace") if os.path.exists(base + "/launch.txt") else []:
                    p = line.split()
                    if p[:1] == ["LABEL"] and len(p) == 6 and p[2].startswith("group="): S[p[1]] = dict(x.split("=") for x in p[2:])
                for d in sorted(glob.glob(f"{base}/{g}/*/")):
                    d = d.rstrip("/"); l = os.path.basename(d)
                    if not os.path.exists(d + "/ways.jsonl"): continue
                    s = S[l]; s = dict(exit=int(s["exit"]), start=int(s["start"].rstrip("s")), run=os.path.basename(r))
                    if stage == "old":
                        n = f"{top}/old-{g}/{g}/none"; os.makedirs(n, exist_ok=True)
                        for x in glob.glob(d + "/old-*/") + glob.glob(d + "/again-*/"): os.symlink(x.rstrip("/"), f"{n}/{os.path.basename(x.rstrip('/'))}")
                        for w in map(json.loads, open(d + "/ways.jsonl")): old[f"{g} {w['name']}"] = dict(s, seconds=w["seconds"], rc=w["rc"])
                    else:
                        os.makedirs(f"{top}/{stage}-{g}/{g}", exist_ok=True); os.symlink(d, f"{top}/{stage}-{g}/{g}/{l}"); starts[f"{stage} {l}"] = s
    json.dump(dict(starts=starts, old=old), open(res + "/starts.json", "w"), indent=1)
    n = lambda k: sum(x.startswith(k) for x in starts); print(f"collected: main {n('main ')}, after {n('after ')}, published code {len(old)}; start codes other than 0: {[k for k, v in {**starts, **old}.items() if v['exit']] or 'none'}")


if __name__ == "__main__": main(*sys.argv[1:])
