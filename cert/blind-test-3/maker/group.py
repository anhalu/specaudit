"""All steps of one group in one pod: coverage, stock runs, order of tests, then (while make/GO exists) the entries of the list. B5_FIRST = 1 all | 2 no coverage | 0 only the entries"""
import glob, json, os, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); G = os.environ["B5_GROUP"]; F = os.environ.get("B5_FIRST", "1"); TAG = os.environ.get("CERT_TAG", "x"); t = time.time()
def go(**k):
    r = subprocess.run([sys.executable, H + "/drv.py"], env=dict(os.environ, **k)).returncode; print("==", round(time.time() - t), k["B5_MODE"], G, "rc", r, flush=True)
def wait(f):
    while not os.path.exists(f"{H}/{f}"): time.sleep(2)
if F == "1": go(B5_MODE="cov"); open(f"{H}/covered_{G}", "w").close()
if F != "0":
    go(B5_MODE="ref"); sys.path.insert(0, H); import cmp
    for sd in (0, 1, 2, 11, 12):   # noise: each stock file of this pod against all others
        A = sorted(glob.glob(f"{H}/ref/{G}/s{sd}-*.json.gz"))
        for a in A:
            if f"-{TAG}-" in a and len(A) > 2: j = cmp.judge(a, [x for x in A if x != a]); json.dump(j, open(a[:-8] + ".noise", "w")); print("stock against stock", sd, "of", len(A), "kinds that differ", len(j["kinds"]), flush=True)
wait("covered_plain"); wait("covered_drafter")
if F == "1" and G == "plain": subprocess.run([sys.executable, H + "/pick.py", "tasks", "80"], check=True); open(H + "/listed", "w").close()
wait("listed"); wait("GO"); go(B5_MODE="mut", B5_TASKS=f"tasks_{G}.json")
