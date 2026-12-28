#!/usr/bin/env python3
"""The requests for the way "server's log": those of kit/pathcheck.py, sent as it sends them, and its plan.json; nothing is judged. Under --logprobs-mode processed_logprobs the rows hold minus infinity, and pathcheck.py stops in its judging before it writes the plan; this way needs the plan only.
usage: asklog.py --url U --out DIR --defaults D.json      (the arguments of pathcheck.py)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "kit")); import pathcheck as pc


class Asked(Exception): pass


KEPT = []; first = pc.Asker.__init__


def keep(self, *a): first(self, *a); KEPT.append(self)


def stop(*a): raise Asked


if __name__ == "__main__":
    pc.Asker.__init__ = keep; pc.judge = stop; out = sys.argv[sys.argv.index("--out") + 1]; given = json.load(open(sys.argv[sys.argv.index("--defaults") + 1]))
    try: pc.main()
    except Asked: pass
    os.makedirs(out, exist_ok=True); json.dump(dict(defaults={**pc.API, **{k: v for k, v in given.items() if k in pc.API and v is not None}}, requests=KEPT[0].log), open(os.path.join(out, "plan.json"), "w")); print(f"asked: {len(KEPT[0].log)} requests")
