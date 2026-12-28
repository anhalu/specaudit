#!/usr/bin/env python3
"""Helper of cert/halves.sh: the methods of METHODS (default: all) on every label of a server (rule: two-halves.md). path: kit/pathcheck.py of 35b02230; self: cert/pathself.py of 5d677eb0, both unchanged; self2: cert/pathself2.py, version 2 of the text-only rival.
halves.py starts                                      one line of shell variables for each start of a server, from HALVES_PART (inside, before, release), METHODS (such as self2) and HALVES_LABELS (names as printed, such as "1C 1B"; empty: all)
halves.py self <url> <defaults> <tokens> <at once> <out>     the same-server test as its own command line runs it; every exchange is kept in <out>.answers.json.gz
halves.py self2 <the same five>                       the same for version 2
halves.py again <folder of a run>                     judges the kept answers of both same-server tests again, without a server (for the path check: cert/path_again.py)
halves.py line <folder> <name> <truth> <method> <exit code> <seconds> <made before> <made after> <Rust frontend without a reasoning parser: 1>     one line for one label and method
halves.py sum <folder>                                the table at the end"""
import glob, gzip, json, os, sys, threading
from collections import defaultdict, deque
from shlex import quote
H = os.path.dirname(os.path.abspath(__file__)); E = os.environ; BUILD = "28813522cd95f1b49abcffa2d9a47616b507893e"; NEWEST = "22b45754ab824e0c46dd482731087a3fb8adef4f"
NAME = dict(path="path check", self="same-server test", self2="same-server test, version 2"); CLEAN = {"1C", "1G", "2C", "2E"}; NAMES = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"); FLAG = "--override-generation-config"; DSPARK = dict(method="dspark", model="MODELS/deepseek-ai/dspark_qwen3_8b_block7", num_speculative_tokens=7, draft_sample_method="probabilistic")


def starts(part, want):
    G = json.load(open(H + "/path_groups.json")); one = G["1"]; served = one["flags"][one["flags"].index(FLAG) + 1]; S = []; both = ["path", "self", "self2"]; some = E.get("METHODS", "").split() or both; [sys.exit(f"METHODS has {m!r}") for m in some if m not in both]
    if part == "inside":                                                        # the server of path group 1, so that there are defaults to leave out; ten labels in one server, as in cert/sealed.sh
        for n, f in (("1", "faults10.py"), ("2", "faults20.py")): S.append(dict(name=n, sha=BUILD, patch=f, model=one["model"], env=one["env"], flags=one["flags"], labels=[(l, n + l, "clean" if n + l in CLEAN else "fault") for l in "ABCDEFGHIJ"], methods=both, tokens=80000))
    elif part == "before":
        for g, x in G.items():
            L = [(l, g + ("-" if l == "-" else l), "clean" if l in "-KNZ" else "defect") for l in ["-", *x["labels"]]]
            for i, now in enumerate([[l] for l in L] if x["start_per_label"] else [L]): S.append(dict(name=f"{g}{i or ''}", sha=BUILD, patch="path_labels.py", model=x["model"], env=x["env"], flags=x["flags"], labels=now, methods=["path", "self2"], tokens=47000 if g == "2" else 80000, picks=g))
    elif part == "release":                                                     # deployment e of path-sweep.md, with the defaults of path group 1
        flags = ["--gpu-memory-utilization", "0.8", "--max-model-len", "8192", "--reasoning-parser", "qwen3", "--speculative-config", json.dumps(DSPARK), FLAG, served]
        for n, sha, truth in (("0.35.0", "", "lost token"), ("newest", NEWEST, "clean")): S.append(dict(name=n, sha=sha, patch="", model="MODELS/Qwen/Qwen3-8B", env={"VLLM_USE_RUST_FRONTEND": "1"}, flags=flags, labels=[("-", n, truth)], methods=both, tokens=80000))
    else: sys.exit(f"HALVES_PART is {part!r}")
    for s in S: s["labels"] = [l for l in s["labels"] if not want or l[1] in want]
    for s in S: s["methods"] = [m for m in s["methods"] if m in some]
    return [s for s in S if s["labels"] and s["methods"]]


def shell(s):
    f = s["flags"]; array = lambda n, x: f"{n}=({' '.join(quote(str(v)) for v in x)})"; own = json.load(open(s["model"] + "/generation_config.json")); d = {**own, **(json.loads(f[f.index(FLAG) + 1]) if FLAG in f else {})}
    room = f[f.index("--max-num-seqs") + 1] if "--max-num-seqs" in f else ""; loose = s["env"].get("VLLM_USE_RUST_FRONTEND") == "1" and "--reasoning-parser" not in f
    return "; ".join([f"N={quote(s['name'])}", f"SHA={s['sha']}", f"PATCH={s['patch']}", f"M={quote(s['model'])}", array("E", [f"{a}={b}" for a, b in s["env"].items()]), array("F", f), array("L", [l[0] for l in s["labels"]]), array("LN", [l[1] for l in s["labels"]]), array("LT", [l[2] for l in s["labels"]]), array("W", s["methods"]),
                      f"D={quote(json.dumps({a: b for a, b in d.items() if a in NAMES}))}", f"ROOM={room or 100}", array("AT", ["--at-once", room] if room else []), f"TOKENS={s['tokens']}", f"TOKENS2={s['tokens'] * 5 // 4}", f"PICKS={quote(s.get('picks', s['name']))}", f"LOOSE={int(loose)}"])


def load(): sys.path.insert(0, H); import pathself; return pathself, [x.strip() for x in open(H + "/../kit/prompts.txt", encoding="utf-8") if x.strip()]


def given(S, r):
    if set(r) == {"refused"}: raise S.Refused(r["refused"])
    if set(r) == {"failed"}: raise RuntimeError(r["failed"])
    return r


def ask(url, D, tokens, room, out):
    S, prompts = load(); post = S.http(url); lock = threading.Lock(); log = []; answers = []; whole = S.Asker.many

    def kept(path, b):
        try: r = post(path, b)
        except S.Refused as x: r = dict(refused=str(x))
        except Exception as x: r = dict(failed=str(x))
        with lock: log.append((path, b, r))
        return given(S, r)

    def many(self, jobs): x = whole(self, jobs); answers.append(x); return x     # in the order of the plan, which the texts alone do not show: twins send the same words
    S.Asker.many = many; x = S.check(kept, post("/v1/models", None)["data"][0]["id"], prompts, json.loads(D), int(tokens), int(room)); print("\n".join(S.lines(x))); json.dump(x, open(out + ".json", "w"), indent=1)
    with gzip.open(out + ".answers.json.gz", "wt", compresslevel=1) as f: json.dump(dict(defaults=json.loads(D), tokens=int(tokens), room=int(room), answers=answers, exchanges=log), f)
    return 2 if not x["measured"] else int(x["accused"])


def ask2(url, D, tokens, room, out):
    S, prompts = load(); import pathself2; post = S.http(url); x, k = pathself2.check(post, post("/v1/models", None)["data"][0]["id"], prompts, json.loads(D), int(tokens), int(room)); print("\n".join(pathself2.lines(x))); json.dump(x, open(out + ".json", "w"), indent=1)
    with gzip.open(out + ".answers.json.gz", "wt", compresslevel=1) as f: json.dump(k, f)
    return 2 if not x["measured"] else int(x["accused"])


def again(folder):
    S, prompts = load(); bad = 0; import pathself2
    for f in sorted(glob.glob(folder + "/*/self2.answers.json.gz")):
        k = json.load(gzip.open(f, "rt")); x = json.loads(json.dumps(pathself2.check(None, k["model"], prompts, k["defaults"], k["tokens"], k["room"], k["seed"], k)[0])); old = json.load(open(f.replace(".answers.json.gz", ".json"))); same = all(x[n] == old[n] for n in ("accused", "names", "tests", "lists", "families")); bad += not same
        print(f"{f.split('/')[-2]}, version 2: {'ACCUSED' if x['accused'] else 'not accused'}, {'as on the server' if same else 'NOT as on the server'}")
    for f in sorted(glob.glob(folder + "/*/self.answers.json.gz")):
        k = json.load(gzip.open(f, "rt")); Q = defaultdict(deque); [Q[p, json.dumps(b, sort_keys=True)].append(r) for p, b, r in k["exchanges"]]; saved = deque(k["answers"])

        def post(path, b):
            q = Q[path, json.dumps(b, sort_keys=True)]; r = q[0] if len(q) == 1 else q.popleft()
            return given(S, r)
        S.Asker.many = lambda self, jobs: saved.popleft(); model = k["exchanges"][0][1]["model"]; x = json.loads(json.dumps(S.check(post, model, prompts, k["defaults"], k["tokens"], k["room"]))); old = json.load(open(f.replace(".answers.json.gz", ".json"))); same = all(x[n] == old[n] for n in ("accused", "names", "tests", "lists")); bad += not same
        print(f"{f.split('/')[-2]}: {'ACCUSED' if x['accused'] else 'not accused'}, {'as on the server' if same else 'NOT as on the server'}")
    return int(bad)


def line(d, name, truth, method, rc, seconds, before, after, loose):
    R = dict(name=name, truth=truth, method=method, seconds=float(seconds), made=int(float(after) - float(before)) if before and after else None); aside = 0
    try:
        if method != "path": x = json.load(open(f"{d}/{method}.json")); R["families"] = [k for k, v in x.get("families", {}).items() if v]; bad = x["names"]; ok = x["measured"]; R["tokens"] = x["tokens"]; note = x["not_asked"]
        else:
            x = json.load(open(d + "/result.json")); w = [c for c in x["groups"] if c["state"] == "wrong"]; ok = int(rc) < 2; note = x["not_tested"]
            if loose == "1": aside = sum(c["value"] == "thinking_token_budget" for c in w); w = [c for c in w if c["value"] != "thinking_token_budget"]      # #70098, a defect of the untouched build: rule of two-halves.md
            bad = [f"{c['text'].split(' (')[0]}: {c['what'] or 'cause not clear'}" for c in w]; R["tokens"] = sum(len(a["steps"]) for a in json.load(gzip.open(d + "/answers.json.gz", "rt")))
    except (OSError, ValueError, KeyError) as e: ok, bad, note = False, [], [f"no result: {type(e).__name__} {e}"]; R["tokens"] = 0
    R.update(verdict="NOT MEASURED" if not ok else "ACCUSED" if bad else "not accused", names=bad, aside=aside, not_asked=note); json.dump(R, open(f"{d}/{method}-line.json", "w"))
    by = f" | by: {', '.join(R['families'])}" if R.get("families") else ""; print(f"LABEL {name} ({truth}) | {NAME[method]} | {R['verdict']} | {R['seconds']:.0f} s | {R['tokens']:,} tokens judged, {'not counted' if R['made'] is None else format(R['made'], ',')} made by the server" + by + (f" | {len(bad)} named: " + "; ".join(b[:130] for b in bad[:3]) if bad else "") + (f" | set aside: thinking budget, {aside} groups (#70098)" if aside else ""))


def total(folder):
    R = [json.load(open(f)) for f in sorted(glob.glob(folder + "/*/*-line.json"))]
    for m, text in NAME.items():
        x = [r for r in R if r["method"] == m]
        if not x: continue
        hit = [r["name"] for r in x if r["truth"] != "clean" and r["verdict"] == "ACCUSED"]; false = [r["name"] for r in x if r["truth"] == "clean" and r["verdict"] == "ACCUSED"]; lost = [r["name"] for r in x if r["verdict"] == "NOT MEASURED"]
        print(f"TOTAL {text}: accused {len(hit)} of {sum(r['truth'] != 'clean' for r in x)} ({' '.join(hit)}); clean accused {len(false)} of {sum(r['truth'] == 'clean' for r in x)} ({' '.join(false)}); not measured {len(lost)} ({' '.join(lost)}); {sum(r['seconds'] for r in x) / len(x):.0f} s and {sum(r['tokens'] for r in x) / len(x):,.0f} tokens a label")
        for f in dict.fromkeys(f for r in x for f in r.get("families", [])): print(f"  by {f}: " + " ".join(r["name"] for r in x if f in r["families"]))
        for k in dict.fromkeys(k for r in x for k in r["not_asked"]): print(f"  not asked: {k[:200]}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "starts": [print(shell(s)) for s in starts(E.get("HALVES_PART", ""), E.get("HALVES_LABELS", "").split())]
    else: sys.exit(dict(self=ask, self2=ask2, again=again, line=line, sum=total)[a[0]](*a[1:]))
