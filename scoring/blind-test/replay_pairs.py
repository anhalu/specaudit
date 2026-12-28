# How near do the pair tests on boards come to the bar on clean servers? Replays the saved text answers with the test code of the kit. One request = 64 answers = one block.
import sys,json,gzip,os,glob,math
from multiprocessing import Pool
sys.path.insert(0,"/tmp/kitcopy/kit"); import pathself2 as P
C="DATA/"; pr=[x.strip() for x in open("/tmp/kitcopy/kit/prompts.txt",encoding="utf-8") if x.strip()]; old=P.majority
def one(d):
    T={}
    def m(name,fam,z,chance=0.5): z=list(z); T[name]=(z,chance); return old(name,fam,z,chance)
    P.majority=m
    try:
        k=json.load(gzip.open(d+"/text.json.gz")); s=(k["seed"]-1)*37%len(pr); x,_=P.check(None,k["model"],pr[s:]+pr[:s],k["defaults"],k["tokens"],k["room"],k["seed"],saved=k)
    except Exception as e: return dict(d=d,fail=f"{type(e).__name__} {str(e)[:120]}")
    c=json.load(open(d+"/check.json")); t={z["test"]:z for z in x["tests"]}; out=dict(d=d[len(C):],seed=k["seed"],accused=x["names"],page=[z["test"] for z in c["text"]["bad"]],closed=[s[:150] for s in c["text"]["not_asked"] if s.startswith("boards")],tests=0,blocks=0,odd=[],near=(1.0,""),differ=0,twins=0)
    for name,(z,ch) in T.items():
        if "board" not in name or name not in t: continue
        out["tests"]+=1
        if t[name]["p"]<out["near"][0]: out["near"]=(t[name]["p"],name+" | "+t[name]["note"])
        if ", board: " in name and "left out" not in name and "all together" not in name:
            for i in range(0,len(z),64):
                b=z[i:i+64]; out["blocks"]+=1; tw=sum(a!=c for a,c,_ in b); th=sum(a==c and a!=o for a,c,o in b); out["differ"]+=th; out["twins"]+=tw
                if tw or th: out["odd"].append((name,i//64,tw,th))
    return out
if __name__=="__main__":
    F=[]
    for g in sys.argv[1:]: F+=sorted(os.path.dirname(f) for f in glob.glob(C+g,recursive=True))
    with Pool(20) as p: R=p.map(one,F,1)
    json.dump(R,open("/tmp/clean.json","w"))
    G={}
    for r in R: G.setdefault(r["d"].split("/")[0] if "fail" not in r else "FAILED",[]).append(r)
    for g,r in G.items():
        if g=="FAILED": print(g,len(r),r[0]); continue
        print(f"{g}: {len(r)} checks, board pair tests {sum(x['tests'] for x in r)}, blocks {sum(x['blocks'] for x in r)}, blocks with any difference {sum(len(x['odd']) for x in r)}, draws where only the third differs {sum(x['differ'] for x in r)}, twins differ {sum(x['twins'] for x in r)}, boards closed in {sum(bool(x['closed']) for x in r)}, replay accuses {sum(bool(x['accused']) for x in r)}, page {sum(bool(x['page']) for x in r)}")
        for x in sorted(r,key=lambda x:x["near"][0])[:2]: print("    nearest: p",f"{x['near'][0]:.2g}",x["near"][1],"|",x["d"].split("/",1)[1])
        for x in r:
            for o in x["odd"][:3]: print("    odd block",x["seed"],o)
