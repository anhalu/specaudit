"""Tables from main.jsonl and plant.jsonl. python3 table.py <folder>"""
import json, os, sys
D = sys.argv[1]; R = [json.loads(l) for l in open(os.path.join(D, "main.jsonl"))]; G = {(r["data"], r["version"], r["only"], r["k"], r["pair"]): r for r in R}; p = lambda r, t: 100 * r.get(t, 0) / r["choices"] if r["choices"] else None
f = lambda x: "-" if x is None else f"{x:.1f}"
for data in ("d13", "d12"):
    for only in ("rows", "all"):
        print(f"\n{data} {only}: v2 / v3, percent of the choices; [new runs in a wrong or right call; blocks without a shared run, exit 1 of all]")
        for pairs, t in ((("d1->d1", "d2->d2"), "exit 1"), (("d1->d1", "d2->d2"), "exit 3"), (("c2->d1", "c4->d2"), "exit 1"), (("c2->d1", "c4->d2"), "exit 0"), (("c2->d1", "c4->d2"), "new, min_p named"), (("d1->c2", "d2->c4"), "exit 1"), (("d1->c2", "d2->c4"), "gone"), (("c1->c1", "c2->c2", "c3->c3", "c4->c4", "c1->c2", "c3->c4"), "exit 1")):
            for q in pairs:
                X = [(G[data, "v2", only, k, q], G[data, "v3", only, k, q]) for k in (2, 3, 5, 6)]
                print(f"  {q} {t:18s} " + " | ".join(f"k={a['k']} {f(p(a, t))} / {f(p(b, t))} [{b.get('new_runs_ever_in_a_call', '-')} of {b['runs'][1]}; {b.get('in_blocks', {}).get('exit 1', 0)} of {b.get('blocks', 0)}]" for a, b in X))
P = [json.loads(l) for l in open(os.path.join(D, "plant.jsonl"))]
for r in sorted(P, key=lambda r: (r["data"], r["only"], r["pair"], r["plant"], r["k"], r["version"])):
    if r["choices"] and r["version"] == "v3":
        o = next(x for x in P if x["version"] == "v2" and all(x[z] == r[z] for z in ("data", "only", "pair", "plant", "k"))); t = {"presence": "presence_penalty"}.get(r["plant"].split("-")[0], r["plant"].split("-")[0])
        print(r["data"], r["only"], r["pair"], f"k={r['k']}", f"{r['plant']:22s}", "exit 0/1/3: v2 " + "/".join(f(p(o, f"exit {e}")) for e in (0, 1, 3)), " v3 " + "/".join(f(p(r, f"exit {e}")) for e in (0, 1, 3)), f"  named in the call: {f(p(o, f'new, {t} named'))} / {f(p(r, f'new, {t} named'))}")
