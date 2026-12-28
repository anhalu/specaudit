# One request of 64 answers whose scores moved by up to +-d for each token (uniform), same noise as its twins: how many of its draws change? Needed for the bar: k of k at chance 1/2, corrected for about 2 x 250 tests.
import sys,math,numpy as np
sys.path.insert(0,"/tmp/kitcopy/kit"); import pathself2 as P
r=np.random.default_rng(1); need=next(k for k in range(1,99) if .5**k*2*250<=1e-3); print("draws needed, all on the same side:",need,"of 64 (one request)")
for d in (.05,.1,.2,.45,.9,1.8):
    worst=[]
    for name,(i,v,x,most) in P.BOARDS.items():
        if not most: continue
        x=np.array(x,float); M=600; c=np.empty(M)
        for m in range(M):
            g=r.gumbel(size=(64,len(x))); a=np.log(np.maximum(P.law(x,v),1e-300)); y=x+r.uniform(-d,d,len(x)); b=np.log(np.maximum(P.law(y,v),1e-300)); c[m]=((a+g).argmax(1)!=(b+g).argmax(1)).sum()
        worst.append((np.mean(c>=need),np.mean(c),c.max(),name))
    w=max(worst); print(f"scores moved up to +-{d}: mean changed draws {np.mean([x[1] for x in worst]):.1f} of 64; most on one board {max(x[2] for x in worst):.0f}; chance that one such request alone reaches the bar: mean over boards {np.mean([x[0] for x in worst]):.4f}, worst {w[0]:.3f} ({w[3]})")
