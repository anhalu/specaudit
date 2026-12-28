"""The top-k / top-p kernel of the installed vLLM on real score rows, against an exact sort in float64. No engine, no draws: which tokens stay?"""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safetensors.torch import load_file
import vllm; from vllm.v1.sample.ops import topk_topp_sampler as M, topk_topp_triton as K
S = load_file(os.environ["FR_DIR"] + "/rows.st")["S"].cuda().float(); R, V = S.shape; say = lambda **r: print("RESULT " + json.dumps(r), flush=True)
def exact(y, k, p):
    v, ix = y.double().sort(dim=1, descending=True, stable=True); q = v.softmax(1); kth = v.gather(1, (k.long() - 1).clamp(max=V - 1)[:, None]); q = torch.where(v < kth, 0., q); q = q / q.sum(1, keepdim=True); b = q.cumsum(1) - q; keep = (b < p.double()[:, None]) & (q > 0)
    near = (((b - p.double()[:, None]).abs() < 2e-5) & (q > 1e-6)).any(1); n = keep.sum(1, keepdim=True); tie = v.gather(1, n - 1)[:, 0] == v.gather(1, n.clamp(max=V - 1))[:, 0]
    return torch.zeros_like(keep).scatter(1, ix, keep), near | tie, n[:, 0]
def run(y, k, p):
    kk = None if (k >= V).all() else k; return torch.isfinite(K.apply_top_k_top_p_triton(y.clone(), kk, p, has_topp_only_rows=bool(((k >= V) & (p < 1)).any())))
say(what="setup", vllm=vllm.__version__, split_max=K._SPLIT_MAX_BATCH)
# the one request of the smoke: row 3422, T 0.3, top-p 0.8, repetition 1.7 on its prompt
pr = sorted({96597, 46468, 9617, 60130, 61992, 104713, 16236, 1015, 44317, 2982, 3422}); y = S[3422].clone(); y[pr] = torch.where(y[pr] > 0, y[pr] / 1.7, y[pr] * 1.7); y = y / .3
for n in (1, 16, 64, 256):
    for mixed in (False, True):                                 # the other rows of the batch: copies, or rows with a top-k
        Y = y.repeat(n, 1); k = torch.full((n,), V, dtype=torch.int32, device="cuda"); p = torch.full((n,), .8, device="cuda")
        if mixed and n > 1: Y[1:] = S[:n - 1]; k[1:] = 20; p[1:] = 1.
        g = run(Y, k, p); e, _, m = exact(Y, k, p); say(what="the request", batch=n, others_have_top_k=mixed, kept=int(g[0].sum()), due=int(m[0]), kept_ids=g[0].nonzero()[:6, 0].tolist())
# every real row, plain, at each temperature and top-p of the test; batch 256 as in the filled test and 16
for n in (256, 16):
    for T in (1., .7, .6, .3):
        for pv in (.5, .8, .9, .95):
            for kv in (V, 40):
                more = less = odd = whole = 0; ex = []
                for a in range(0, R, n):
                    Y = S[a:a + n] / T; m = len(Y); k = torch.full((m,), kv, dtype=torch.int32, device="cuda"); p = torch.full((m,), pv, device="cuda"); g = run(Y, k, p); e, near, c = exact(Y, k, p); d = (g != e).any(1); odd += int((d & near).sum()); d &= ~near
                    x = (g & ~e).any(1) & d; more += int(x.sum()); less += int(((e & ~g).any(1) & d).sum()); whole += int((d & (g.sum(1) > 10000)).sum())
                    for i in d.nonzero()[:2, 0].tolist(): ex.append([a + i, int(g[i].sum()), int(c[i])])
                say(what="all rows", batch=n, T=T, topp=pv, topk=None if kv == V else kv, too_many=more, too_few=less, nearly_whole_row=whole, at_a_boundary=odd, examples=ex[:3])
