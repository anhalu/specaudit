#!/usr/bin/env python3
"""The final program (kit/check.py) for one label of a blind round:   final_check.py URL LABEL OUTDIR
Runs it, keeps page, verdict and all answers in OUTDIR/LABEL/ (report.md, check.json, answers.json.gz, text.json.gz, log.txt), and prints one line for each kind of evidence and one for the whole. Exit code of check.py: 0 nothing wrong, 1 wrong, 2 not checked.
DEFAULTS: the server's default sampling values (JSON or a JSON file). Without it: generation_config.json of the model, and on top of it what a server on this machine was started with in --override-generation-config.
FINAL_ARGS: more arguments for check.py, such as "--seed 7" or "--at-once 8"."""
import glob, json, os, shlex, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); WORD = {"wrong": "ACCUSED", "right": "not accused", "not judged": "NOT JUDGED"}


def defaults(url):
    """What the server fills in: its model's file, then the flag it was started with. Only the seven sampling values; None if neither is known."""
    try: root = json.load(urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=60))["data"][0].get("root") or ""; D = json.load(open(root + "/generation_config.json"))
    except Exception: D = None
    for f in glob.glob("/proc/[0-9]*/cmdline"):
        try: a = open(f, "rb").read().decode(errors="replace").split("\0")
        except OSError: continue
        for i, x in enumerate(a):
            if x == "--generation-config" and a[i + 1:i + 2] == ["vllm"]: D = {}
        for i, x in enumerate(a):
            if x.startswith("--override-generation-config") and "serve" in a: return {**(D or {}), **json.loads(x.partition("=")[2] or a[i + 1])}
    return D


def main():
    url, label, out = sys.argv[1:4]; d = os.path.join(out, label); os.makedirs(d, exist_ok=True); D = os.environ.get("DEFAULTS"); D = D or json.dumps({k: v for k, v in x.items() if k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")} if (x := defaults(url)) is not None else None)
    t = time.time()
    with open(d + "/log.txt", "w") as f: rc = subprocess.run([sys.executable, H + "/../kit/check.py", url, "--out", d] + (["--defaults", D] if D != "null" else []) + shlex.split(os.environ.get("FINAL_ARGS", "")), stdout=f, stderr=subprocess.STDOUT).returncode
    s = time.time() - t
    try: x = json.load(open(d + "/check.json"))
    except OSError: print(f"FINAL {label} | all | NOT CHECKED | exit code {rc} | {s:.0f} s | {open(d + '/log.txt').read()[-400:].strip()!r}", flush=True); return 2
    T = x["text"] or {}; R = [g for g in x["groups"] if g["state"] == "wrong"]; W = x["draws"]
    say = dict(text=f"{T.get('seconds', 0):.0f} s | {T.get('tokens', 0):,} tokens | {len(T.get('bad', []))} comparisons" + "".join(f"; {z['test']} (p {z['p']:.1g})" for z in T.get("bad", [])[:3]) + "".join(f"; {e}, {w}: {k} of {n} outside allowed_token_ids" for e, w, n, k in T.get("lists", []) if k) + (f" | {T['why']}" if T.get("why") else ""),
               rows=f"{x['asked']:.0f} s | {sum(g.get('rows') or 0 for g in x['groups']):,} tokens | {len(R)} of {len(x['groups'])} groups" + "".join(f"; {g['endpoint']} {g['value']}: {(g['what'] or g['seen'])[:80]}" for g in R[:3]), draws=f"- | {W['tokens']:,} tokens | evidence 10^{W['evidence']}, bar 10^{W['bar']:.0f}" + (f"; {W['what']}" if W["what"] else ""))
    for k, v in x["evidence"].items(): print(f"FINAL {label} | {k} | {WORD[v]} | {say[k]}")
    print(f"FINAL {label} | all | {'ACCUSED' if x['wrong'] else 'not accused' if x['judged'] else 'NOT CHECKED'} | exit code {rc} | {s:.0f} s, of which the server answered nothing for {x['silent']:.0f} s | {'; '.join(y['value'] + ' [' + y['by'] + ']' for y in x['findings'])}", flush=True); return rc


if __name__ == "__main__": sys.exit(main())
