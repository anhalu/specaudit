import cmp,glob,collections,os,multiprocessing as mp,math
def g(f):
    R=cmp.load(f); o={}
    for k in ('d_topp8','d_t1','d_topk5','d_served','d_rep'):
        c=collections.defaultdict(collections.Counter)
        for i,r in R.get(k,{}).items(): c[int(i.split('.')[0])%3].update(str(x) for x in r.get('draws',[]))
        o[k]=c
    return f,o,cmp.load(f)['d_topp8'].get(list(R['d_topp8'])[0]) and len(R['d_topp8'])
if __name__=='__main__':
    F=sorted(glob.glob('ref/plain/s1-*.gz'))+['res_h/h2.s1.gz','res_h/h3.s1.gz','res_h/h4.s1.gz','res_h/h2.s1b.gz','res_h/h3.s1b.gz']+sorted(glob.glob('ref/plain/s11-*.gz'))[:2]+['res_h/h2.l1.gz']
    with mp.get_context('fork').Pool(7) as p: X=p.map(g,F)
    for k in ('d_topp8','d_t1'):
        for j in range(3):
            tot=collections.Counter(); [tot.update(o[k][j]) for _,o,_ in X]; top=[t for t,_ in tot.most_common(6)]; print(k,'prompt',j)
            for f,o,n in X: c=o[k][j]; s=sum(c.values()) or 1; print('  ',f.split('/')[-1][:14].ljust(15),s,' '.join('%.3f'%(c[t]/s) for t in top),'distinct',len(c))
