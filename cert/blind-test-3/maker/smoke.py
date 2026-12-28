"""One GPU, both groups: coverage, one stock server, one entry of the list each. Results apart from the real ones."""
import os, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); t = time.time()
def go(**k): r = subprocess.run([sys.executable, H + "/drv.py"], env=dict(os.environ, **k)).returncode; subprocess.run("rm -r /tmp/w0", shell=True); print("==", round(time.time() - t), k.get("B5_MODE"), k.get("B5_GROUP"), "rc", r, flush=True)
for g in ("plain", "drafter"): go(B5_MODE="cov", B5_GROUP=g)
subprocess.run([sys.executable, H + "/pick.py", "tasks", "1"], check=True); os.system(f"cd {H}; for g in plain drafter; do python3 -c 'import json,sys; json.dump(json.load(open(sys.argv[1]))[:1], open(sys.argv[2], \"w\"))' tasks_$g.json smoke_$g.json; done")
for g in ("plain", "drafter"): go(B5_MODE="ref", B5_GROUP=g, B5_N="1"); go(B5_MODE="mut", B5_GROUP=g, B5_N="1", B5_RES="res_smoke", B5_TASKS=f"smoke_{g}.json")
