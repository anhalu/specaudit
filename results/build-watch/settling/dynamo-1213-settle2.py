"""Second pass: the tests fixed in dynamo-1213-more-requests.json, on dynamo-1213-more-answers.json.gz.
python3 -I dynamo-1213-settle2.py
Each step is judged by the 20 log-probabilities in that same answer: temperature 1, top_k 20, top_p, then min_p."""
import gzip,json,math,os,collections,random
H=os.path.dirname(os.path.abspath(__file__))
d=json.load(gzip.open(os.path.join(H,'dynamo-1213-more-answers.json.gz')))
req={r['id']:r for r in json.load(open(os.path.join(H,'dynamo-1213-more-requests.json')))['requests']}
def dist(r,k,p,m):
    v=sorted(((x,t) for t,x in r.items()),reverse=True)[:k]; z=sum(math.exp(x) for x,_ in v); c=0;o=[]
    for x,t in v:
        if c>=p: break
        w=math.exp(x)/z; o.append((w,t)); c+=w
    o=[(w,t) for w,t in o if w>=m*o[0][0]]; z=sum(w for w,_ in o); return {t:w/z for w,t in o}
def steps(a):
    c=json.loads(a['answer'])['choices'][0]['logprobs']
    if 'content' in c and c['content']: return [(x['token'],{y['token']:y['logprob'] for y in x['top_logprobs']}) for x in c['content']]
    return list(zip(c['tokens'],c['top_logprobs']))
G=collections.OrderedDict()
for a in d: G.setdefault((a['id'],a['server']),[]).append(a)
def binom_low(ps,seen):
    P=[1.]
    for a in ps:
        if a>=1: continue
        N=[0.]*(len(P)+1)
        for i,x in enumerate(P): N[i]+=x*a; N[i+1]+=x*(1-a)
        P=N[:400]
    return sum(P[:seen+1])
for (i,s),v in G.items():
    r=req[i]; b=v[0]['body']
    same=all({k:x for k,x in a['body'].items() if k not in('model','seed')}=={k:x for k,x in r['body'].items() if k!='seed'} and a['path']==r['path'] for a in v)
    seeds=sorted(a['body']['seed'] for a in v)==list(range(len(v)))
    k,p,m=20,b.get('top_p',.95),b.get('min_p',0.)
    st=[x for a in v for x in steps(a)]; D=[dist(q,k,p,m) for _,q in st]
    out=[t for (t,_),x in zip(st,D) if t not in x]
    seen=sum(q.get(t,-99)<max(q.values()) for t,q in st)
    ps=[max(x.values()) for x in D]
    us=[json.loads(a['answer'])['usage']['prompt_tokens'] for a in v]
    print(i,s,r['path'],{x:b[x] for x in('min_p','top_p','top_k') if x in b},'n',len(v),'body as asked',same,'seeds',seeds,'status',set(a['status'] for a in v),'prompt tokens',set(us))
    print('    steps %d, open steps %d, not the top token %d, expected %.1f, chance of so few %.2g, outside kept set %d %s'%(len(st),sum(len(x)>1 for x in D),seen,sum(1-x for x in ps),binom_low(ps,seen),len(out),collections.Counter(out).most_common(5)))
    # would min_p left out be seen here? steps drawn from the served top_k/top_p without min_p: chance that none leaves the kept set
    q=1.
    for (_,l),x in zip(st,D):
        f=dist(l,k,p,0.); q*=sum(f[t] for t in x if t in f)
    print('    if min_p were missing: chance that nothing leaves the kept set %.2g'%q)
    w=[a for a in v if ' wants' in json.loads(a['answer'])['choices'][0].get('text',json.loads(a['answer'])['choices'][0].get('message',{}).get('content',''))]
    if w and i!='4C': print('    after "wants":',collections.Counter(steps(a)[7][0] for a in w))
    if i=='4C':
        for n in range(12): print('    position',n+1,collections.Counter(steps(a)[n][0] for a in v).most_common(4),'top-token chance %.3f..%.3f'%(min(D[12*j+n] and max(D[12*j+n].values()) for j in range(len(v))),max(max(D[12*j+n].values()) for j in range(len(v)))))
