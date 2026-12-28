"""Settles dynamo-1213 from the answers alone.   python3 -I dynamo-1213-settle.py

Rows: the 20 log-probabilities the server reports at /v1/chat/completions (temperature 1) for 36 beginnings of the
same answer. They give the exact chance of the next token at any temperature T, top_k <= 20 and top_p.
Order used: temperature, top_k, top_p, min_p. min_p keeps tokens with p >= min_p * p(top).

Tests and limits
 T1 missing value: chance of the seen steps if the value is NOT applied (the served value, or 1, instead).
    The value is shown applied if every such chance is < 1e-6.
 T2 as asked: no seen token outside the kept set, and the log-likelihood of the steps lies within the middle 99%
    of 2000 simulated sets with the value applied.
 T3 min_p: number of steps where a token other than the top one is drawn. Chance of so few if min_p 0.05 is
    applied; limit 1e-6. For the one-token request: chance that no " white" comes in 200.
"""
import gzip,json,math,random,os,collections
d=json.load(gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'dynamo-1213-answers.json.gz')))
R={i+1:e for i,e in enumerate(x for x in d if x['times']==100)}
rows={}
def chat_steps(a):
    t='';o=[]
    for c in json.loads(a[1])['choices'][0]['logprobs']['content']:
        rows.setdefault(t,{x['token']:x['logprob'] for x in c['top_logprobs']}); o.append((t,c['token'])); t+=c['token']
    return o
G=collections.OrderedDict()
for e in d:
    if e['times']==1: G.setdefault((e['path'],e['what']),[]).append(e)
CH={w:[s for e in v for s in chat_steps(e['answers'][0])] for (p,w),v in G.items() if 'chat' in p}
def text(e,a):
    j=json.loads(a[1])
    if 'responses' in e['path']: return ''.join(c['text'] for o in j['output'] for c in o['content'])
    return j['choices'][0]['message'].get('content') or ''
word=lambda c:c.isascii() and c.isalpha()
def steps(t):
    p='';o=[]
    while p in rows:
        r=t[len(p):]
        c=[k for k in rows[p] if r.startswith(k) and (len(r)==len(k) or not(word(r[len(k)]) and word(k[-1])))]
        if not c: o.append((p,None)); break
        k=max(c,key=len); o.append((p,k)); p+=k
    return o
def dist(r,T,k=20,p=1.,m=0.):
    v=sorted(((x/T,t) for t,x in r.items()),reverse=True)[:k]; M=v[0][0]
    w=[(math.exp(x-M),t) for x,t in v]; z=sum(x for x,_ in w); c=0;o=[]
    for x,t in w:
        if c>=p: break
        o.append((x,t)); c+=x/z
    o=[(x,t) for x,t in o if x>=m*o[0][0]]; z=sum(x for x,_ in o)
    return {t:x/z for x,t in o}
def like(st,*a,**k):
    D={};s=0;bad=0
    for q,t in st:
        D.setdefault(q,dist(rows[q],*a,**k))
        if t in D[q]: s+=math.log(D[q][t])
        else: bad+=1
    return s,bad
def fit(st,*a,**k):           # T2; simulated conditional on the beginnings seen
    rnd=random.Random(1); D={q:dist(rows[q],*a,**k) for q in {q for q,_ in st}}
    n=collections.Counter(q for q,_ in st); s,bad=like(st,*a,**k); lo=0
    for _ in range(2000):
        x=sum(math.log(D[q][t]) for q in n for t in rnd.choices(list(D[q]),list(D[q].values()),k=n[q])); lo+=x<=s
    return dict(outside=bad,quantile=lo/2000)
def show(n,right,wrong):
    st=[s for a in R[n]['answers'] for s in steps(text(R[n],a))]
    print(f"req {n:2} {R[n]['path'][4:8]} {R[n]['what']}: steps {len(st)}, outside top 20: {sum(t is None for _,t in st)}")
    if right: print('     as asked  T,k,p =',right,fit(st,*right))
    for w in wrong:
        s,b=like(st,*w); print('     if instead T,k,p =',w,'chance', '0 (%d steps impossible)'%b if b else '1e%.1f'%(s/math.log(10)))
print('== 1 temperature, /v1/responses (chat beside it)')
for n in (1,2): show(n,None,[(.6,20,.95),(1,20,.95)])
for n in (7,8): show(n,None,[(.6,20,1.),(1,20,1.)])
for n in (3,4): show(n,(1.8,20,.95),[(.6,20,.95),(1,20,.95)])
for n in (9,):  show(n,(1.8,20,1.),[(.6,20,1.),(1,20,1.)])
show(10,None,[])
print('== 2 top_p, /v1/responses (chat beside it)')
for n in (11,12): show(n,None,[(1.8,20,.95),(1.8,20,1.)])
for n in (13,14): show(n,None,[(1,20,.95),(1,20,1.)])
for n in (15,16): show(n,(1,20,.6),[(1,20,.95),(1,20,1.)])
for n in (17,18): show(n,(1,20,1.),[(1,20,.95)])
print('== distinct answers', {n:len({text(R[n],a) for a in R[n]['answers']}) for n in R})
print('== 3 min_p, chat')
def few(st,**k):              # T3
    P=[1.]
    for q,t in st:
        a=max(dist(rows[q],1.,**k).values()); N=[0]*(len(P)+1)
        for i,x in enumerate(P): N[i]+=x*a; N[i+1]+=x*(1-a)
        P=[x for x in N[:400]]
    seen=sum(t!=max(rows[q],key=rows[q].get) for q,t in st); return seen,sum(P[:seen+1])
for w,st in CH.items():
    m=.0 if 'no min_p' in w else .05; p=1. if 'top_p 1' in w else .95
    print(w,'| steps',len(st),'| not the top token, chance of so few:',few(st,k=20,p=p,m=m),'| fit',fit(st,1.,20,p,m))
q=[s for s in CH[list(CH)[0]] if s[0].endswith('wants')]
print('kept at "wants": ',dist(rows[q[0][0]],1.,20,.95,.05),'steps',len(q),'chance all top %.1e'%(max(dist(rows[q[0][0]],1.,20,.95,.05).values())**len(q)))
print('== 4 min_p, completions')
def first(e): l=json.loads(e['answers'][0][1])['choices'][0]['logprobs']; return l['tokens'][0],l['top_logprobs'][0]
C={w:{e['body']['seed']:first(e) for e in v} for (p,w),v in G.items() if 'chat' not in p}
for w,v in C.items():
    print(w,collections.Counter(t for t,_ in v.values()).most_common())
r=next(iter(C.values()))[0][1]; k=dist(r,1.,20,.95,.05)
print('kept',k,'chance of no " white" in 200: %.1e'%((1-k[' white'])**200))
print('== side finding: top_k -1 at temperature 1.8, first token outside the top 20 of 100 answers')
o={n:sum(s[0]==('',None) for s in (steps(text(R[n],a)) for a in R[n]['answers'])) for n in (9,10)}
print(o,'chance of this split if both endpoints were alike (Fisher, one side): %.1e'%(sum(math.comb(100,i)*math.comb(100,o[9]+o[10]-i) for i in range(o[9]+1))/math.comb(200,o[9]+o[10])))
