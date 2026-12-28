import json,glob,gzip,sys,math
from multiprocessing import Pool
R='DATA/e2-blind4-132-20261226'
def one(l):
    d=glob.glob(R+'/all/main-*/*/%s/%s/'%(l,l))[0]; x=json.load(open(d+'check.json')); G={str(g['group']):g for g in x['groups']}
    A=json.load(gzip.open(d+'answers.json.gz','rt'))
    ev=sorted(((g.get('evidence') if g.get('evidence') is not None else -9),g['group'],g['endpoint'],g['value'],g['mode']) for g in x['groups'])[-3:]
    s=f"== {l} answers {len(A)} tokens {sum(len(a['steps']) for a in A)}; highest group evidence {ev}; draws {x['draws']['evidence']} of {x['draws']['bar']}; tests with p<0.05: {sorted((z['p'],z['test']) for z in x['text']['tests'] if z['p']<.05)[:4]}\n"
    if l in('AT','DD','OR'):
        s+=' keys %s step %s\n'%(list(A[0]),str(A[0]['steps'][:1])[:200]); n=0; tot=0; late=0; ends={}
        for a in A:
            g=G.get(str(a['group']))
            if not g or g['value']!='min_tokens': continue
            k=len(a['steps']); ends[k]=ends.get(k,0)+1
            if k>30 and a['steps'][30][2]:
                row=dict((t,p) for t,p in a['steps'][30][2]); e=[(t,p) for t,p in row.items() if 'im_end' in str(t) or 'endoftext' in str(t) or str(t) in('151645','151643','token_id:151645','token_id:151643')]
                n+=1; tot+=sum(math.exp(p) for _,p in e); best=max(row.values()); late+=any(p>=best for _,p in e)
        s+=f'  min_tokens answers {sum(ends.values())}, lengths {dict(sorted(ends.items()))}; {n} have a 31st token; sum of the end token chance there {tot:.4f}; end token is the best {late} times\n'
    if l in('XE','YC','AT','NL','JH'):
        c=0; t1=0
        for a in A:
            g=G.get(str(a['group']))
            if g and g['mode']=='sampled':
                c+=len(a['steps']); q={**x['defaults'],**(g['sent'] or {})}
                if q.get('min_p',0)==0 and q.get('top_p',1)==1 and q.get('top_k',0) in(0,-1): t1+=len(a['steps'])
        s+=f'  sampled tokens {c}, of these with no cut at all {t1}\n'
    if l in('NL','JH'):
        c=0
        for a in A:
            g=G.get(str(a['group']))
            if g and g['mode']=='sampled' and {**x['defaults'],**(g['sent'] or {})}.get('top_k') in range(1,11): c+=len(a['steps'])
        s+=f'  sampled tokens with top_k 1..10: {c}\n'
    return s
if __name__=='__main__':
    with Pool(8) as p:
        for s in p.map(one,sys.argv[1:],1): print(s[:3000])
