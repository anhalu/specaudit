import json,csv,os
from collections import defaultdict,Counter
D=os.path.dirname(os.path.abspath(__file__));k=json.load(open(D+"/KEY.json"));V=defaultdict(dict)
for f in("verdicts_ab.csv","verdicts_c.csv"):
  for r in csv.DictReader(open(f"{D}/{f}")): V[r["way"]][r["label"]]=r
S=[json.loads(x) for x in open(D+"/steps.jsonl")];gs=defaultdict(lambda:defaultdict(list))
for s in S:
  g="drafter" if (k["defects"].get(s["label"]) or k["harmless"][s["label"]])["server"]!="plain" else "plain"
  t=Counter()
  for x in s["steps"]:
    n=x["step"]
    if n=="check": t["check 1.3.2"]+=x["seconds"]
    elif n=="check14": t["check 1.4"]+=x["seconds"]
    else:
      t["plain script, three runs, two rules"]+=x["seconds"]
      if n.endswith("5216"): t["plain script, one run"]+=x["seconds"]
  for w,v in t.items(): gs[w][g].append(v)
pl=lambda d:"drafter" if d["server"]!="plain" else d["place"]
print(Counter(map(pl,k["defects"].values())),len(k["harmless"]),set(k["defects"])|set(k["harmless"])==set(V["check 1.4"]))
for w in V:
  f=Counter(pl(k["defects"][l]) for l,r in V[w].items() if l in k["defects"] and r["verdict"]=="accused")
  a=[l for l,r in V[w].items() if l in k["harmless"] and r["verdict"]=="accused"]
  n=[l for l,r in V[w].items() if r["verdict"]=="no verdict"]
  print(w,"| out",f["outside"],"in",f["inside"],"dr",f["drafter"],"all",sum(f.values()),"| harmless accused",len(a),a,"| none",[(l,"defect" if l in k["defects"] else "harmless") for l in n],{g:round(sum(v)/len(v)) for g,v in gs[w].items()})
print()
for l,d in sorted(k["defects"].items(),key=lambda x:(pl(x[1]),x[0])): print(l,pl(d),d["measure"],d["size"],"".join({"accused":"X","not accused":"-","no verdict":"?"}[V[w][l]["verdict"]] for w in V),d["what"][:110],"|",d["setting"][:60])
print("again:",[(s["label"],s["part"],len(s["starts"]),s["all"]) for s in S if len(s["starts"])>1 or not s["all"]])
