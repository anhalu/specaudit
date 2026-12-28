"""All kernel caches into one: merge.py <out.tar> <tars>. Same name = same kernel; reports names whose content differs. Fixed order, owner and time."""
import hashlib, io, re, sys, tarfile
F = {}; diff = {}; n = {}
for t in sys.argv[2:]:
    with tarfile.open(t) as T:
        for m in T:
            if not m.isfile() or re.search(r"\.lock$|/locks/|/tmp[^/]*$|\.tmp", m.name): continue
            b = T.extractfile(m).read(); n[t] = n.get(t, 0) + 1
            if m.name in F and F[m.name][0] != b: diff[m.name] = diff.get(m.name, 1) + 1; continue
            F.setdefault(m.name, (b, m.mode))
with tarfile.open(sys.argv[1], "w") as O:
    for k in sorted(F):
        i = tarfile.TarInfo(k); i.size = len(F[k][0]); i.mode = F[k][1]; O.addfile(i, io.BytesIO(F[k][0]))
top = {}
for k in F: p = "/".join(k.split("/")[:4]); top[p] = top.get(p, 0) + 1
print("files per input", list(n.values()), "| union", len(F), top); d = {}
for k in diff: e = k.split("/")[-1].split(".", 1)[-1] if "triton/0" in k else "/".join(k.split("/")[:4]); d[e] = d.get(e, 0) + 1
print("names with other content:", len(diff), d); print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())
