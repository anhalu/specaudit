"""Settles vllm-1226 from the answers alone.   python3 -I vllm-1226-settle.py

Test. thinking_token_budget 16: a server that applies it ends the thinking after about 16 tokens. Every answer here
has 120 tokens, so an applying server must show the end of the thinking in each one: "</think>" in the text, or
the thinking in a field or item of its own with answer text after it. A server that ignores it goes on thinking.
Count per endpoint: answers that begin to think, have 120 tokens, and show no end.
Chance. Taken strictly it is 0 for one such answer. To allow for an applying server that now and then fails, two
numbers: (a) exact chance of the split accused/control if both were alike (Fisher, one side);
(b) p^n for n answers without an end, with p the 99.9999% upper bound on the failure rate from the control's answers.
Limit: true if both are below 1e-6 AND at the control server all 100 end within 32 tokens' worth of words (<= 32 words).
False if all 100 at the accused server end so. Else open.
Also shown: the same count without the value at both servers, so that the end is due to the value.
"""
import gzip,json,math,os,collections
d=json.load(gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'vllm-1226-answers.json.gz')))
def read(e):
    j=json.loads(e['answer']) if isinstance(e['answer'],str) else e['answer']; p=e['path']; th=None
    if 'responses' in p:
        n=j['usage']['output_tokens']; t=''
        for o in j['output']:
            if o['type']=='reasoning': th=''.join(c['text'] for c in o.get('content') or [])
            else: t+=''.join(c['text'] for c in o['content'])
    else:
        n=j['usage']['completion_tokens']; c=j['choices'][0]
        if 'message' in c: t=c['message'].get('content') or ''; th=c['message'].get('reasoning') or c['message'].get('reasoning_content')
        else: t=c['text']
    if th is None and '</think>' in t: th,t=t.split('</think>',1); th=th.replace('<think>','')
    elif th is None: return n,t.lstrip().startswith('<think>'),False,len(t.split()),j
    return n,True,bool(t.strip()),len(th.split()),j
G=collections.OrderedDict()
for e in d: G.setdefault((e['path'],e['server'],e['what']),[]).append(e)
S={}; odd=set()
for k,v in G.items():
    r=[read(e) for e in v]; S[k]=(sum(x[2] for x in r),len(r))
    w=[x[3] for x in r if x[2]]
    print(*k,'| n',len(r),'status',set(e['status'] for e in v),'tokens',set(x[0] for x in r),'begins to think',sum(x[1] for x in r),'thinking ended',S[k][0],'words in it',(min(w),max(w)) if w else '-','bodies',len({json.dumps(e['body'],sort_keys=True) for e in v}))
    for x in r:
        if 'warn' in json.dumps(x[4]).lower() or 'budget' in json.dumps(x[4]).lower(): odd.add(k)
print('answers that mention "warn" or "budget":',odd or 'none')
for p in dict.fromkeys(k[0] for k in G):
    a,n=S[p,'accused','with the value']; c,m=S[p,'control','with the value']
    f=sum(math.comb(n,i)*math.comb(m,a+c-i) for i in range(a+1))/math.comb(n+m,a+c)
    u=1-(1e-6)**(1/m) if c==m else float('nan')
    print(p,'(a) %.1e'%f,'(b) p<=%.3f, %.1e'%(u,u**(n-a)))
for s in('accused','control'):
    e=G['/v1/responses',s,'with the value'][0]; j=read(e)[4]; print(s,{k:v for k,v in j.items() if k!='output'}.keys())
