#!/usr/bin/env python3
"""Helper of cert/path.sh. `list`: the groups to run; `<group> <out>`: model, environment, flags, labels and options of one group, as shell variables; `show <folder> <exit code> <label>`: the short form of a report."""
import json, os, sys
from shlex import quote
G = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "path_groups.json"))); E = os.environ; array = lambda n, x: f"{n}=({' '.join(quote(str(v)) for v in x)})"


def labels(g): L = ["-"] + [l for l in G[g]["labels"] if l != "-"]; only = E.get("PATH_LABELS", "").split(); return [l for l in L if not only or l in only]


def after(F, name):
    """The value of a flag, written `--name value` or `--name=value`."""
    out = None
    for i, f in enumerate(F):
        if f == name and i + 1 < len(F): out = F[i + 1]
        elif f.startswith(name + "="): out = f[len(name) + 1:]
    return out


def show(d, rc, label):
    try: r = json.load(open(d + "/result.json"))
    except OSError: print(f"no result (exit code {rc}): " + open(d + "/log.txt").read()[-800:]); return
    print(r["first"]); bad = [c for c in r["groups"] if c["state"] == "wrong"]
    for c in bad[:12]: x = c["example"]; print(f"- {c['text']}: {c['seen']}. Seems to have applied: {c['what'] or 'not clear'}." + "".join(f" Round {k}: {dict(wrong='WRONG', right='nothing wrong', again='undecided').get(v, 'no verdict')} ({seen})." for k, (v, seen, _) in enumerate(c.get("rounds", []), 1) if len(c["rounds"]) > 1) + (f" Example {x['id']}, token {x['step'] + 1}: {x['why']}" if x else ""))
    if bad[12:]: print(f"- and {len(bad) - 12} more, see {d}/report.md")
    if label == "-": [print("  not tested: " + x[:260]) for x in r["not_tested"]]
    print(f"{r['seconds']:.0f} s ({r['asked']:.0f} s to ask), {len(r['groups'])} groups, {sum(c.get('rows') or 0 for c in r['groups']):,} rows, highest evidence of a right group 10^{max([c.get('evidence') or 0 for c in r['groups'] if c['state'] == 'right'] or [0]):.1f}")


if sys.argv[1] == "list": only = E.get("PATH_ONLY", "").split(); g = [x for x in G if not only or x in only]; print(f"GROUPS_={quote(' '.join(g))}; TOTAL={sum(len(labels(x)) for x in g)}")
elif sys.argv[1] == "show": show(sys.argv[2], sys.argv[3], sys.argv[4])
else:
    import shlex
    g = G[sys.argv[1]]; F = [*g["flags"], *shlex.split(E.get("PATH_FLAGS", ""))]; new = json.loads(after(F, "--override-generation-config") or "{}"); D = []
    if new or after(F, "--generation-config") == "vllm":                       # what an operator knows: the model's file, changed by the flag. Without the flag pathcheck.py reads the model's file itself
        try: base = {} if after(F, "--generation-config") == "vllm" else json.load(open(os.path.join(g["model"], "generation_config.json")))
        except OSError: base = {}
        f = f"{sys.argv[2]}/{sys.argv[1]}-defaults.json"; json.dump({**base, **new}, open(f, "w")); D = ["--defaults", f]
    at = after(F, "--max-num-seqs"); print("; ".join([f"M={quote(g['model'])}", array("E", [f"{k}={v}" for k, v in g["env"].items()]), array("F", F), array("L", labels(sys.argv[1])), array("D", D), array("AT", ["--at-once", at] if at else []), f"EACH={int(g['start_per_label'])}"]))
