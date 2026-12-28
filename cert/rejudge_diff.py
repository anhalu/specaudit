#!/usr/bin/env python3
"""Two sets of outputs of cert/path_again.py, made with two kits: every group with another verdict, by name, and how far the evidence moved. usage: rejudge_diff.py "old/*.json" "new/*.json" """
import json,glob,sys,collections
a,b=sys.argv[1:3]
def load(p): return {x["folder"]:x for f in glob.glob(p) for x in json.load(open(f))}
A,B=load(a),load(b); n=g=0; ch=[]; big=collections.Counter()
for d in sorted(set(A)&set(B)):
    n+=1; X={q["group"]:q for q in A[d]["groups"]}
    if (A[d]["draws"] or {}).get("state")!=(B[d]["draws"] or {}).get("state"): ch.append((d,"DRAWS"))
    for q in B[d]["groups"]:
        o=X[q["group"]]; g+=1
        if o["new"]!=q["new"]: ch.append((d.split("/")[-4:],q["group"],o["new"],"->",q["new"],q["text"][:120],"|",o["seen"][:200],"|",o["what"][:60],"||",q["seen"][:120]))
        e=abs((o["evidence"] or 0)-(q["evidence"] or 0)); big[0 if e<.05 else 1 if e<1 else 2]+=1
print(len(A),len(B),"common",n,"groups",g,"changed",len(ch),"evidence diff <.05,<1,more",dict(big)); [print(*c) for c in ch]
