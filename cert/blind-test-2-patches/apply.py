"""Puts one label of the second blind test into a COPY of the vLLM 0.36.0 package.
python3 apply.py LABEL FOLDER     FOLDER holds the folder vllm/ of an unpacked, unchanged 0.36.0 package. Start again from a fresh copy for another label.
python3 apply.py --list"""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); L = json.load(open(H + "/edits.json"))["labels"]; NEW = "vllm/v1/sample/ops/topk_topp_rows.py"
if sys.argv[1:] == ["--list"]: [print(l, "|", x["server"], "|", x["repair"] or x["kind"]) for l, x in L.items()]; sys.exit()
if len(sys.argv) != 3 or sys.argv[1] not in L: sys.exit(__doc__)
label, root = sys.argv[1:]; T = {}
if os.path.exists(os.path.join(root, NEW)): sys.exit("this copy was changed before: start from a fresh one")
for f, a, b in L[label]["edits"]:
    s = T.get(f) or open(os.path.join(root, f), encoding="utf-8").read()
    if s.count(a) != 1: sys.exit(f"a change does not apply to {f}: is this vLLM 0.36.0?")
    T[f] = s.replace(a, b)
T[NEW] = open(H + "/topk_topp_rows.py", encoding="utf-8").read()      # every label had this file, only UR uses it
for f, s in T.items(): compile(s, f, "exec")
for f, s in T.items(): open(os.path.join(root, f), "w", encoding="utf-8").write(s); print("written", f)
