# replays the saved text answers of one check and counts, for each board and each block (one request of 64 answers), how the third way of writing and the twins differ
import sys,json,gzip,os
sys.path.insert(0,"/tmp/kitcopy/kit"); import pathself2 as P
C="DATA/"; pr=[x.strip() for x in open("/tmp/kitcopy/kit/prompts.txt",encoding="utf-8") if x.strip()]
D=dict(frozen_BG=C+"raw/blind-test/first-run/plain/plain/BG/BG",again_BG=C+"raw/blind-test/final-version-seed-1/plain/plain/BG/BG",again_clean_MO=C+"raw/blind-test/final-version-seed-1/plain/plain/MO/MO",frozen_clean_MO=C+"raw/blind-test/first-run/plain/plain/MO/MO")
old=P.majority
for n in sys.argv[1:]:
    T={}
    def m(name,fam,z,chance=0.5): z=list(z); T[name]=z; return old(name,fam,z,chance)
    P.majority=m; k=json.load(gzip.open(D[n]+"/text.json.gz"))
    try: x,_=P.check(None,k["model"],pr,k["defaults"],k["tokens"],k["room"],k["seed"],saved=k)
    except Exception as e: print(n,"REPLAY FAILED",type(e).__name__,str(e)[:200]); continue
    print("==",n,"accused",x["accused"],x["names"]); q=[]
    for name,z in T.items():
        if ", board: " in name and len(z)==320 and "left out" not in name:
            r=[]
            for i in range(0,320,64):
                b=z[i:i+64]; tw=sum(a!=c for a,c,_ in b); ot=sum(a!=c for a,_,c in b); r.append(f"{tw}/{ot}")
            if any(s!="0/0" for s in r): q.append((name,r))
    print("  per block of 64: twins differ / third differs from the first twin"); [print("  ",a,b) for a,b in q]
