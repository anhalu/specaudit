"""BLIND_CMD of the final starts: the set maker's tests on one packed label, the same for every label and padded to one time for each server. Results only in the key folder, nothing printed."""
import glob, hashlib, json, os, subprocess, sys, time, urllib.request
t = time.time(); H = os.path.dirname(os.path.abspath(__file__)); U, L, _ = sys.argv[1:4]; MD = os.environ["BLIND_MODEL"]; g = "drafter" if "1.7B" in MD else "plain"; D = f"{H}/final/{os.environ['B5_ROUND']}"; os.makedirs(D, exist_ok=True); o = f"{D}/{g}-{L}"
get = lambda u: json.load(urllib.request.urlopen(U + u, timeout=30)); m = get("/v1/models")
for x in m["data"]: x.pop("created", None); [p.update(id="", created=0) for p in x.get("permission") or []]
seen = dict(version=get("/version"), models=m, folder={os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in sorted(glob.glob(MD + "/*.json") + glob.glob(MD + "/*.txt") + glob.glob(MD + "/*.jinja"))})
e = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}; e.update(OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
try: r = subprocess.run([sys.executable, H + "/bat.py", U, g, o + ".s1.gz", "1", "-", "2"], env=e, capture_output=True, text=True, timeout=420); out = (r.returncode, r.stdout[-500:], r.stderr[-500:])
except subprocess.TimeoutExpired: out = (124, "", "timeout")
json.dump(dict(label=L, group=g, seen=seen, bat=out, seconds=round(time.time() - t)), open(o + ".json", "w")); time.sleep(max(0, (90 if g == "plain" else 210) - (time.time() - t))); sys.exit(0 if out[0] == 0 else 2)
