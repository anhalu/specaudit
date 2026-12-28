#!/usr/bin/env python3
"""Which public builds exist, by the rule of the plan: names, dates and digests only. Prints and adds new lines to results/build-watch/builds.csv; an old line is never changed.
builds.py FIRST DAY [LAST DAY]"""
import csv, json, os, re, sys, time, urllib.request
F = "results/build-watch/builds.csv"; HEAD = ["project", "day", "tag", "pushed", "digest", "seen"]
def get(u, **h):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "tag-lister", **h}), timeout=25) as r: return json.load(r), r.headers
def vllm(first):
    """the tag nightly-<40 hex digits> of vllm/vllm-openai, by the UTC day of its push; the last one of a day"""
    out = {}
    for p in range(1, 6):
        try: d, _ = get(f"https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags?page_size=100&name=nightly&ordering=last_updated&page={p}")
        except urllib.error.HTTPError as e:
            if e.code == 404: break
            raise
        for t in d["results"]:
            day = t["last_updated"][:10]
            if re.fullmatch(r"nightly-[0-9a-f]{40}", t["name"]) and day >= first and any(i["architecture"] == "amd64" for i in t["images"]) and t["last_updated"] > out.get(day, ["", ""])[1]: out[day] = [t["name"], t["last_updated"][:19] + "Z", t["digest"]]
        if not d.get("next"): break
    return out
def dynamo(first):
    """the tag YYYYMMDD-<7 hex digits> of vllm-runtime-nightly, by the day in its name; the registry gives no time of the push"""
    repo = "nvidia/ai-dynamo/vllm-runtime-nightly"; T = get(f"https://nvcr.io/proxy_auth?scope=repository:{repo}:pull")[0]["token"]; H = dict(Authorization="Bearer " + T); out = {}
    for t in sorted(get(f"https://nvcr.io/v2/{repo}/tags/list", **H)[0]["tags"]):
        if not re.fullmatch(r"20\d{6}-[0-9a-f]{7}", t): continue
        day = f"{t[:4]}-{t[4:6]}-{t[6:8]}"
        if day >= first: out[day] = [t, "", get(f"https://nvcr.io/v2/{repo}/manifests/{t}", Accept="application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json", **H)[1]["Docker-Content-Digest"]]
    return out
IMAGE = dict(vllm="docker.io/vllm/vllm-openai", dynamo="nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly")
rows = list(csv.DictReader(open(F))) if os.path.exists(F) else []
first = sys.argv[1]; last = (sys.argv[2:] or ['9999'])[0]; have = {(r["project"], r["day"]) for r in rows}; now = time.strftime("%FT%TZ", time.gmtime())
for n, f in (("vllm", vllm), ("dynamo", dynamo)):
    for day, x in f(first).items():
        if (n, day) not in have and day <= last: rows.append(dict(zip(HEAD, [n, day, *x, now]))); print("new:", n, day, *x)
os.makedirs(os.path.dirname(F), exist_ok=True)
with open(F, "w") as f: w = csv.DictWriter(f, HEAD, lineterminator="\n"); w.writeheader(); w.writerows(sorted(rows, key=lambda r: (r["project"], r["day"])))
