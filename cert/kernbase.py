"""Baseline: call the released sampler functions on recorded rows, no server. Which tokens stay, against the exact rule in 64 bits?"""
import os, json, inspect, torch, vllm
from safetensors.torch import load_file
from vllm.v1.sample.ops import topk_topp_sampler as M
from vllm.v1.worker.gpu.sample.min_p import apply_min_p
S = load_file(os.environ["FR_DIR"] + "/rows.st")["S"].cuda(); R, V = S.shape; say = lambda **r: print("RESULT " + json.dumps(r), flush=True); inf = float("inf"); D = "cuda"
SET = {"top-p": (.7, .8, 0, 0), "top-p, warm": (1., .95, 0, 0), "top-k + top-p": (.7, .8, 20, 0), "min-p": (.7, 1., 0, .05), "min-p + top-p": (.7, .95, 0, .05), "min-p + top-p + top-k 40": (.7, .95, 40, .05)}
sig = inspect.signature(M.apply_top_k_top_p).parameters
say(what="setup", vllm=vllm.__version__, rows=R, type=str(S.dtype), filter_arguments=list(sig), min_p_arguments=list(inspect.signature(apply_min_p).parameters))


def exact(y, p, k, m):
    v, ix = y.double().sort(dim=1, descending=True, stable=True); q = v.softmax(1); d = v - v[:, :1]; near = torch.zeros(len(y), dtype=torch.bool, device=D)
    if m: c = torch.tensor(m, dtype=torch.float64, device=D).log(); near |= ((d - c).abs() < 2e-4).any(1); q = torch.where(d < c, 0., q)
    if k: near |= v[:, k - 1] == v[:, k]; q[:, k:] = 0
    q = q / q.sum(1, keepdim=True); b = q.cumsum(1) - q; keep = q > 0
    if p < 1: near |= (((b - p).abs() < 2e-4) & (q > 1e-7)).any(1); keep &= b < p
    n = keep.sum(1); near |= v.gather(1, n[:, None] - 1)[:, 0] == v.gather(1, n[:, None].clamp(max=V - 1))[:, 0]
    return torch.zeros_like(keep).scatter(1, ix, keep), near, n


def prepare(y, T, m, dtype):
    y = y.to(dtype).clone().div_(T)
    if m: apply_min_p(y, torch.arange(len(y), device=D, dtype=torch.int32), torch.full((len(y),), m, device=D))
    return y


def triton(y, p, k):
    a = dict(has_topp_only_rows=not k and p < 1) if "has_topp_only_rows" in sig else {}; n = len(y); kk = torch.full((n,), k, dtype=torch.int32, device=D) if k else None; pp = torch.full((n,), p, device=D) if p < 1 else None
    return torch.isfinite(M.apply_top_k_top_p(y, kk, pp, **a))


for dtype in (torch.float32, S.dtype):
    try: triton(prepare(S[:2], .7, 0, dtype), .8, 0)
    except AssertionError as e: say(what="refused", bits=16, why="the filter of this release takes 32-bit scores only"); continue
    for n in (32, 256):
        for name, (T, p, k, m) in SET.items():
            more = less = whole = skip = 0; ex = []
            for a in range(0, R, n):
                y = S[a:a + n]; e, near, c = exact(y.double() / T, p, k, m); g = triton(prepare(y, T, m, dtype), p, k); x = (g & ~e).any(1) & ~near; z = (e & ~g).any(1) & ~near; more += int(x.sum()); less += int(z.sum()); whole += int((g.sum(1) > 10000).sum()); skip += int(near.sum())
                for i in (x | z).nonzero()[:1, 0].tolist(): ex.append(dict(row=a + i, kept=int(g[i].sum()), due=int(c[i])))
            say(what="Triton filter", bits=32 if dtype == torch.float32 else 16, batch=n, setting=name, rows=R, not_judged=skip, keeps_too_many=more, keeps_too_few=less, nearly_no_filter=whole, examples=ex[:3])
# FlashInfer only returns draws: 64 for each row. A forbidden token shows, a missing one does not without many more.
for name, (T, p, k, m) in SET.items():
    if p == 1 and not k: continue
    bad = 0; rows = 0
    for a in range(0, R, 256):
        y = S[a:a + 256]; e, near, _ = exact(y.double() / T, p, k, m); w = prepare(y, T, m, torch.float32); n = len(y); f = torch.zeros(n, dtype=torch.bool, device=D)
        for _ in range(64): t = M.flashinfer_sample(w.clone(), torch.full((n,), k, dtype=torch.int32, device=D) if k else None, torch.full((n,), p, device=D) if p < 1 else None).long(); f |= ~e.gather(1, t[:, None])[:, 0]
        bad += int((f & ~near).sum())
    say(what="FlashInfer sampler", bits=32, batch=256, setting=name, rows=R, draws=64, rows_with_a_forbidden_token=bad)
