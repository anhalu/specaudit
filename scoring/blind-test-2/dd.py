import json,glob,gzip,sys,math
R='DATA/e2-blind4-132-20261226'
for l in ('DD','AT'):
    d=glob.glob(R+'/all/main-*/*/%s/%s/'%(l,l))[0]; x=json.load(open(d+'check.json')); G={str(g['group']):g for g in x['groups']}; A=json.load(gzip.open(d+'answers.json.gz','rt')); print('==',l)
    for a in A:
        g=G.get(str(a['group'])); 
        if not g or 'min_tokens' not in (g['sent'] or {}) : continue
        k=len(a['steps'])
        if k<=30 or not a['steps'][30][2]: continue
        row=dict(map(tuple,a['steps'][30][2])); out=[s[0] for s in a['steps'][:30]]; q={**x['defaults'],**g['sent']}
        e=max((t for t in row if t in(151645,151643)),key=row.get,default=None)
        if e is None: continue
        pe=math.exp(row[e]); 
        if pe<.02: continue
        n=lambda t: out.count(t); 
        z={t:v-q.get('frequency_penalty',0)*n(t)-q.get('presence_penalty',0)*(n(t)>0) for t,v in row.items()}      # without the repetition penalty (needs the size of the scores)
        print(g['group'],g['endpoint'],g['who'],g['near'],g['mode'],'T',q.get('temperature'),'rep',q.get('repetition_penalty'),'| P(end) %.3f'%pe,'drawn',a['steps'][30][0],'P %.3f'%math.exp(a['steps'][30][1]),'end is best after additive penalties',max(z,key=z.get)==e,'| used',g['used'],'of',g['rows'],'id',a['id'],'round',a['round'],'len',k)
