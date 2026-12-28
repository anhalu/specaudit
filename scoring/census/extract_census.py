"""Write the PR numbers and the definitions of the classes, without any label or count."""
import subprocess,re,sys
t=subprocess.run(["git","show","<revision>:g23_paper/data/real_defects_census.md"],capture_output=True,text=True).stdout.split("\n")
print("## definitions, lines 3-12, numbers masked")
for l in t[2:12]: print(re.sub(r"\d+","N",l))
print("## repairs")
for l in t[17:69]:
    c=[x.strip() for x in l.strip("|").split("|")]
    eng="vllm" if "vllm" in c[1].lower() else "sglang" if "sglang" in c[1].lower() else "?"
    print(c[0],eng,*re.findall(r"\d{4,6}",c[1]))
print("## definitions, lines 5-12, unmasked (no counts of repairs in them)")
print("\n".join(t[4:12]))
print("## the set of answer words used in each column (alphabetical, no counts)")
h=[x.strip() for x in t[15].strip("|").split("|")]
for k in (8,9,10,11):
    print(h[k], sorted({re.split(r"[\s,;:(.]",[x.strip() for x in l.strip("|").split("|")][k].strip("*"))[0].lower() for l in t[17:69]}))
