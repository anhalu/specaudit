"""How often two identical requests of the check (same body, same seed or greedy) got different answers. Reads the saved answers of the text part; nothing is asked."""
import glob,json,gzip,os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
C=os.path.join(os.path.dirname(os.path.abspath(__file__)),"../../raw/blind-test-3/")
def text(r):
  if "output" in r: return json.dumps([[c.get("text") for c in o.get("content") or []] for o in r["output"]])
  return json.dumps([[c.get("text"),(c.get("message") or {}).get("content"),c.get("token_ids")] for c in r["choices"]]) if r.get("choices") else None
def one(a):
  l,v=a;d=glob.glob(C+(f"third-version/{l}/keep/check14-1/" if v=="1.4" else f"second-version-and-script/{l}/keep/{l}/"))[0]; S=defaultdict(list)
  for p,b,r in json.load(gzip.open(d+"text.json.gz"))["exchanges"]:
    if p!="/tokenize" and isinstance(r,dict) and text(r): S[p,json.dumps(b,sort_keys=True)].append((text(r),b))
  out=[]
  for greedy in (False,True):
    X=[v for v in S.values() if len(v)>1 and (v[0][1].get("temperature")==0)==greedy and (greedy or "seed" in v[0][1])]
    out.append((sum(x[0][0]!=x[1][0] for x in X),len(X)))
  return dict(label=l,version=v,seeded=out[0],greedy=out[1])
if __name__=="__main__":
  with ProcessPoolExecutor(12) as p:
    for r in p.map(one,[(l,v) for v in("1.4","1.3.2") for l in("LC","BH","GD","QP","RC","RU","CC","CT","IS","OB","SI","TB","XZ")]): print(json.dumps(r))
