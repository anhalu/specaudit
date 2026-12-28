# Replays the saved text answers of checks with the test code of the kit: python3 replay_seeds.py FOLDER_WITH_text.json.gz ...
# For each board comparison: accused or not. For the boards: in how many requests (64 answers, one seed each) identical requests drew different tokens.
import sys,json,gzip; sys.path.insert(0,"/tmp/kitcopy/kit"); import pathself2 as P
from multiprocessing import Pool
pr=[x.strip() for x in open("/tmp/kitcopy/kit/prompts.txt",encoding="utf-8") if x.strip()]; old=P.majority
def one(d):
    T={}
    def m(name,fam,z,chance=0.5): z=list(z); T[name]=z; return old(name,fam,z,chance)
    P.majority=m; k=json.load(gzip.open(d+"/text.json.gz")); out=[]
    r=(k["seed"]-1)*37%len(pr); x,_=P.check(None,k["model"],pr[r:]+pr[:r],k["defaults"],k["tokens"],k["room"],k["seed"],saved=k)
    twin={}; tests=[]
    for name,z in T.items():
        if ", board: " not in name or len(z)!=320 or "left out" in name: continue
        board=name.split(", board: ")[1]; b=[z[i:i+64] for i in range(0,320,64)]
        tw=[sum(a!=c for a,c,_ in s) for s in b]; third=[sum(a==c!=t for a,c,t in s) for s in b]
        twin[board]=max(twin.get(board,[]),tw,key=sum) if board in twin else tw
        if sum(third): tests.append((name,third))
    hit=[n for n in x["names"]] if x["accused"] else []
    out.append(f"== {d.split('/cert/')[-1]} seed {k['seed']} | text accused {bool(x['accused'])} | requests in which identical ones differ {sum(t>0 for v in twin.values() for t in v)} of {5*len(twin)} on {sum(any(v) for v in twin.values())} of {len(twin)} boards")
    out.append(f"   named: {hit}")
    for n,t in sorted(tests,key=lambda q:-sum(q[1]))[:14]: out.append(f"   only the third differs, for each request: {t}  {n}")
    return "\n".join(out)
if __name__=="__main__":
    with Pool(12) as p: [print(r,flush=True) for r in p.imap(one,sys.argv[1:])]
