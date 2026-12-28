import subprocess,re,csv,sys,os
d=os.path.dirname(os.path.abspath(__file__))
t=subprocess.run(["git","show","<revision>:g23_paper/data/real_defects_census.md"],capture_output=True,text=True).stdout.split("\n")
first={}
for l in t[17:69]:
    c=[x.strip() for x in l.strip("|").split("|")]
    first[c[0]]=(c,[re.split(r"[\s,;:(.]",c[k].strip("*"))[0].strip("*").lower() for k in (8,9,10)])
sec={r["no"]:r for r in csv.DictReader(open(d+"/census_labels_second.tsv"),delimiter="\t")}
def kap(p):
    n=len(p);po=sum(a==b for a,b in p)/n
    pe=sum((sum(a==v for a,_ in p)/n)*(sum(b==v for _,b in p)/n) for v in("yes","no"))
    return po,(po-pe)/(1-pe)
for i,q in enumerate(("rows","m1","m2")):
    p=[(first[n][1][i],sec[n][q]) for n in first]
    po,k=kap(p); c={x:p.count(x) for x in sorted(set(p))}
    print(f"{q}: agree {round(po*52)}/52 = {po:.3f}, kappa {k:.3f}, first yes {sum(a=='yes' for a,_ in p)}, second yes {sum(b=='yes' for _,b in p)}, table(first,second) {c}")
allp=[(first[n][1][i],sec[n][q]) for i,q in enumerate(("rows","m1","m2")) for n in first]; print("pooled agree",sum(a==b for a,b in allp),"/156 kappa %.3f"%kap(allp)[1])
print()
for n in first:
    for i,q in enumerate(("rows","m1","m2")):
        if first[n][1][i]!=sec[n][q]: print(f"#{n} {sec[n]['engine']} {sec[n]['pr']} {q}: first {first[n][1][i]}, second {sec[n][q]} ({sec[n]['conf']})\n   mech: {first[n][0][4]}\n   request: {first[n][0][5]} | size: {first[n][0][6]}\n   first cell: {first[n][0][8+i]}\n   second: {sec[n]['reason']}")
