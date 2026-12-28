import json,csv,os,re
from collections import defaultdict
D=os.path.dirname(os.path.abspath(__file__));k=json.load(open(D+"/KEY.json"));V=defaultdict(dict)
for f in("verdicts_ab.csv","verdicts_c.csv"):
  for r in csv.DictReader(open(f"{D}/{f}")): V[r["label"]][r["way"]]=r
W=["check 1.3.2","check 1.4","plain script, one run","plain script, three runs, two rules"];m={"accused":"found","not accused":"no","no verdict":"no verdict"}
CH={"LC","OB","SI","TB","HP","VY"}
pl=lambda d:"with a drafter" if d["server"]!="plain" else {"outside":"before the sampler","inside":"inside"}[d["place"]]
ord_={"before the sampler":0,"inside":1,"with a drafter":2}
def rests(l,w):  # read after the opening, by the standard in RESULT.md
  if V[l][w]["verdict"]!="accused": return ""
  if w==W[2] and l in CH: return "no: only an accusation that clean copies get too"
  return "yes, but names another value (top_k, min_p, top_p; the script: top_k)" if l=="BL" else "yes"
WHY={"NB":"not asked: streaming","VY":"not asked: streaming with stream_options","LK":"not asked: choice, regex, grammar","WY":"not asked: repetition_detection","GG":"seen, not counted: refused requests, told on the page","DO":"seen, not counted: empty token_ids, told on the page as refused","LC":"seen, not counted, not told on the page: 102 of 248 pairs of identical seeded requests differ, clean copies 0 to 2 (corrected 2026-12-27; before: outside its evidence)"}
R=[]
for l,d in sorted(k["defects"].items(),key=lambda x:(ord_[pl(x[1])],x[0])):
  R.append([l,"defect",pl(d),d["what"],d["setting"],d["measure"],d["size"]]+[m[V[l][w]["verdict"]] for w in W]+[rests(l,w) for w in W]+[WHY.get(l,"")])
for l,d in sorted(k["harmless"].items()):
  R.append([l,"harmless copy","with a drafter" if d["server"]!="plain" else "plain",d["why_the_same"],"","",""]+[V[l][w]["verdict"] for w in W]+[""]*5)
with open(D+"/table.csv","w",newline="") as f: csv.writer(f).writerows([["label","kind","place","what","setting","measure","size"]+W+["rests on the defect: "+w for w in W]+["why 1.4 misses it"]]+R)
for r in R[:24]: print("| "+" | ".join([r[0],r[2],re.split(r"[;:] ",r[3])[0],f"{r[5]} {r[6]:.3g}"]+[{"found":"yes","no":"**no**","no verdict":"none"}.get(x,"by chance*") for x in ["by chance" if y.startswith("no:") else x for x,y in zip(r[7:11],r[11:15])]])+" |")
S=defaultdict(list)
for x in open(D+"/starts.txt"): S[x.split()[0],re.search(r"group=(\w+)",x)[1]].append(int(re.search(r"start=(\d+)",x)[1]))
print({a:(len(v),round(sum(v)/len(v)),max(v)) for a,v in S.items()})
for w in W: a=[rests(l,w) for l in k["defects"]];print(w,sum(x!="" for x in a),"found;",sum(x.startswith("yes") for x in a),"rest on the defect;",sum(x=="yes" for x in a),"and name its value")
