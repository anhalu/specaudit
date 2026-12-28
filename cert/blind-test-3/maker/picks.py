import json,os,pick
T=json.load(open("tasks_plain.json"))+json.load(open("tasks_drafter.json")); K={p:[] for p in pick.PL}; st=set(); fn={}; stop=set()
for x in T:
    m=pick.L[x]; p=m["place"]; a=(m["file"],*m["st"]); q=(m["file"],m["fn"])
    if len(K[p])>=8 or p in stop or a in st or fn.get(q,0)>=2: continue
    if not os.path.exists(f"res/{x:05d}.json"): stop.add(p); print("gap",p,x); continue
    k,w=pick.decide(json.load(open(f"res/{x:05d}.json")))
    if k is None: stop.add(p); print("undecided",p,x,w)
    if k: K[p].append(x); st.add(a); fn[q]=fn.get(q,0)+1
json.dump(dict(plain=K["outside"]+K["inside"],drafter=K["drafter"]),open("picked.json","w")); print(K)
