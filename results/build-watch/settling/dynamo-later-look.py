"""Not a test, only a look; the frozen scripts stay as they are.   python3 -I dynamo-later-look.py
1. every step at /v1/responses, temperature 1.8, that lies outside the kept set.
2. top_p 0.6: the step after " wants" (top token 0.593, just under 0.6) apart from all other steps."""
import os,re,math,collections
H=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(H,'dynamo-1213-settle.py')).read().split("print('== 1 temperature")[0]
for b in (13,14,16,17,19,20,21,22,23):
    g={'__file__':os.path.join(H,'x.py')}
    exec(src.replace('dynamo-1213-answers.json.gz',f'dynamo-12{b}-answers.json.gz'),g)
    R,text,steps,rows,dist=(g[k] for k in('R','text','steps','rows','dist'))
    print('##',b)
    for n,p in((3,.95),(9,1.)):
        for a in R[n]['answers']:
            t=text(R[n],a)
            for q,k in steps(t):
                if k is None: print('  req',n,'before',repr(q[-12:]),'text goes on',repr(t[len(q):][:28]),'| 20th listed',sorted(rows[q].values())[:2])
                elif k not in dist(rows[q],1.8,20,p): print('  req',n,'top_p edge before',repr(q[-12:]),repr(k),'cum. chance just before it %.4f'%sum(v for v in dist(rows[q],1.8).values() if v>dist(rows[q],1.8)[k]))
    for n in(15,16):
        c=collections.Counter(); ex=0;var=0;top=0
        for a in R[n]['answers']:
            for q,k in steps(text(R[n],a)):
                if q.endswith(' wants'): c[k]+=1
                else:
                    D=dist(rows[q],1.,20,.6); m=max(D.values()); ex+=m;var+=m*(1-m); top+=D.get(k)==m
        N=sum(c.values()); P=sum(math.comb(N,i)*.59267**i*.40733**(N-i) for i in range(c[' me'],N+1))
        print('  req',n,'after wants',dict(c),'chance of so many " me" %.2g'%P,'| other steps: top token',top,'expected %.1f'%ex)
