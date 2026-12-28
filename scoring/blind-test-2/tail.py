import json,glob,gzip
from multiprocessing import Pool
R='DATA/e2-blind4-132-20261226'
def one(l):
    d=glob.glob(R+'/all/main-plain/*/%s/%s/'%(l,l))[0]; x=json.load(open(d+'check.json')); G={str(g['group']):g for g in x['groups']}; A=json.load(gzip.open(d+'answers.json.gz','rt')); n=0; c=[0]*4; lo=0; Ts={}
    for a in A:
        g=G.get(str(a['group'])); 
        if not g or g['mode']!='sampled': continue
        q={**x['defaults'],**(g['sent'] or {})}
        if q.get('min_p') or q.get('top_p',1)<1 or q.get('top_k',0)>0 or q['temperature']<1: continue
        for s in a['steps']:
            n+=1; Ts[q['temperature']]=Ts.get(q['temperature'],0)+1; b=max(p for _,p in s[2]) if s[2] else 0; v=s[1]-b; lo=min(lo,v)
            for i,k in enumerate((-10,-12,-14,-16)): c[i]+=v<k
    return f'{l}: {n} sampled tokens at T 1 or more without a cut {Ts}; drawn more than 10/12/14/16 below the best: {c}; lowest {lo:.1f}'
if __name__=='__main__':
    with Pool(12) as p: print('\n'.join(p.map(one,['XE','YC','AT','DV','OR','TI','WQ','DD','RQ'],1)))
