"""python3 faults20.py <vllm package directory>: patches the installed vLLM (commit 28813522c).
Label A to J is read from /tmp/fault_label at each step; file missing or empty = original code."""
import os, sys, py_compile

MODULE = r'''# SPDX-License-Identifier: Apache-2.0
"""Alternative filter and draw, in float64, selected by /tmp/fault_label."""
import torch

_KIND = {'A': 6, 'B': 7, 'C': 1, 'D': 3, 'E': 0, 'F': 8, 'G': 5, 'H': 4, 'I': 2, 'J': 9}
_CHUNK = 32
_GEN = {}
_TOP, _STEP, _PARTS, _LEVELS, _SURE = 40.0, 4, 8, 128, 0.9


def label():
    try:
        with open("/tmp/fault_label") as f:
            return f.read(16).strip()
    except OSError:
        return ""


def _mix(h):
    # splitmix64 finaliser on wrapping int64
    h = (h ^ ((h >> 30) & 0x3FFFFFFFF)) * -4658895280553007687
    h = (h ^ ((h >> 27) & 0x1FFFFFFFFF)) * -7723592293110705685
    return h ^ ((h >> 31) & 0x1FFFFFFFF)


def uniforms(n, m, device, seed=None, pos=None, fixed=None):
    """[n, m] uniforms in (0, 1): fresh ones; rows in `fixed` depend on seed and position only."""
    g = _GEN.get(device)
    if g is None:
        g = _GEN[device] = torch.Generator(device=device)
        g.seed()
    u = torch.rand(n, m, dtype=torch.float64, device=device, generator=g)
    if fixed is not None:
        c = torch.arange(1, m + 1, device=device, dtype=torch.int64)
        h = _mix(_mix(seed.to(torch.int64) + 7046029254386353131)[:, None] ^ _mix(pos.to(torch.int64) * 2654435769 + 1)[:, None])
        h = _mix(h + c[None] * -7046029254386353131)
        v = ((h >> 11) & 0x1FFFFFFFFFFFFF).to(torch.float64) * 2.0**-53
        u = torch.where(fixed[:, None], v, u)
    return u.clamp_(min=2.0**-60, max=1 - 2.0**-53)


def prepare(kind, x, t, k, p, m):
    """x: scores before temperature [n, V]; t, k, p, m: [n]. Returns the state `pick` draws from."""
    V = x.shape[1]
    x = x.to(torch.float64)
    t = t.to(torch.float64)
    t = torch.where(t == 0, torch.ones_like(t), t)[:, None]
    k, p, m = k[:, None], p.to(torch.float64)[:, None], m.to(torch.float64)[:, None]
    s, order = torch.sort(x / t, dim=-1, descending=True, stable=True)
    q = torch.softmax(s, -1)
    rank = torch.arange(V, device=x.device)[None]
    keep = (q >= m * q[:, :1]) & (rank < k) & (q > 0)
    w = q * keep
    c = torch.cumsum(w, -1)
    keep = keep & ((c - w < p * c[:, -1:]) | (p >= 1))
    keep[:, 0] = True
    n = keep.sum(-1, keepdim=True)
    if kind == 5:
        q = torch.softmax(s.clamp(max=_TOP), -1)
    w = q * keep
    if kind == 9:
        w = (w / w.sum(-1, keepdim=True) + torch.finfo(torch.float32).eps) * keep
    c = torch.cumsum(w, -1)
    st = dict(kind=kind, order=order, w=w, c=c, n=n)
    if kind in (1, 7):
        st["a"] = w / c[:, -1:]
        g = torch.softmax(s * t, -1) * keep
        st["g"] = g / g.sum(-1, keepdim=True)
    return st


def columns(st):
    return int(st["n"].max()) if st["kind"] in (0, 2) else 3 if st["kind"] in (1, 7) else 1


def _find(c, u, n):
    i = torch.searchsorted(c, u * c[:, -1:], right=True)
    return torch.minimum(i, n - 1).clamp_(min=0)


def pick(st, u):
    """Token ids [n, m] for uniforms u [n, m]; kinds 0, 1, 2 and 7 use one row of uniforms per draw."""
    kind, order, w, c, n = st["kind"], st["order"], st["w"], st["c"], st["n"]
    if kind in (0, 2):
        e = u if kind == 2 else -torch.log(u)
        i = (e / w[:, :u.shape[1]]).argmin(-1, keepdim=True)
    elif kind in (1, 7):
        a, g = st["a"], st["g"]
        i = _find(torch.cumsum(g, -1), u[:, :1], n)
        ok = u[:, 1:2] * g.gather(-1, i) < a.gather(-1, i)
        r = a if kind == 7 else (a - g).clamp(min=0)
        j = _find(torch.cumsum(r, -1), u[:, 2:], n)
        # an empty rest is only possible through rounding
        ok = ok | (r.gather(-1, j) <= 0)
        i = torch.where(ok, i, j)
    elif kind == 3:
        i = _find(c, u, n)
        b = i // _STEP * _STEP
        z = c[:, -1:]
        d = c - torch.where(rank_of(c) >= _STEP, c.gather(-1, (rank_of(c) // _STEP * _STEP - 1).clamp(min=0).expand_as(c)), torch.zeros_like(c))
        cols = b[..., None] + torch.arange(_STEP, device=c.device)
        part = d.gather(-1, cols.clamp(max=c.shape[1] - 1).flatten(1)).view(cols.shape)
        i = b + (part <= (u * z)[..., None]).sum(-1).clamp(max=_STEP - 1)
        i = torch.minimum(i, n - 1)
    elif kind == 4:
        size = -(-c.shape[1] // _PARTS)
        part = order // size
        mass = torch.zeros(c.shape[0], _PARTS, dtype=c.dtype, device=c.device).scatter_add_(1, part, w)
        have = _PARTS - 1 - (mass > 0).flip(-1).to(torch.int64).argmax(-1, keepdim=True)
        h = _find(torch.cumsum(mass, -1), u, have + 1)
        i = torch.zeros_like(h)
        for r in [h] if u.shape[1] == 1 else range(_PARTS):
            v = w * (part == r)
            end = (v > 0) * rank_of(c)
            j = _find(torch.cumsum(v, -1), u, end.amax(-1, keepdim=True) + 1)
            i = torch.where(h == r, j, i)
    elif kind == 8:
        i = _find(c, torch.floor(u * _LEVELS) / _LEVELS, n)
    else:
        i = _find(c, u, n)
        if kind == 6:
            i = torch.where(w[:, :1] > _SURE * c[:, -1:], torch.zeros_like(i), i)
    return order.gather(-1, i)


def rank_of(c):
    return torch.arange(c.shape[1], device=c.device)[None]


def draw(kind, x, t, k, p, m, seed=None, pos=None, fixed=None):
    out = []
    for a in range(0, x.shape[0], _CHUNK):
        b = slice(a, a + _CHUNK)
        st = prepare(kind, x[b], t[b], k[b], p[b], m[b])
        f = (None, None, None) if fixed is None else (seed[b], pos[b], fixed[b])
        u = uniforms(st["order"].shape[0], columns(st), x.device, *f)
        out.append(pick(st, u)[:, 0])
    return torch.cat(out)


def begin(sampler, logits):
    sampler._alt_kind = _KIND.get(label())
    sampler._alt_x = logits


def note(sampler, logits):
    # the scores after the logits processors, before the in-place temperature
    if getattr(sampler, "_alt_kind", None) is not None:
        sampler._alt_x = logits.clone()


def finish(sampler, out, idx, idx_np, pos):
    kind, x = sampler._alt_kind, sampler._alt_x
    sampler._alt_kind = sampler._alt_x = None
    if kind is None:
        return out
    sampled, processed = out
    st = sampler.sampling_states
    t = st.temperature.gpu[idx]
    seeded, seed, fixed = st.seeds_set[idx_np], None, None
    if seeded.any():
        fixed = torch.from_numpy(seeded).to(x.device)
        seed = st.seeds.gpu[idx]
    new = draw(kind, x, t, st.top_k.gpu[idx], st.top_p.gpu[idx], st.min_p.gpu[idx], seed, pos, fixed)
    return torch.where(t == 0, sampled, new.to(sampled.dtype)), processed
'''

EDITS = [
    ("from vllm.v1.worker.gpu.sample.bad_words import BadWordsState\n",
     "from vllm.v1.worker.gpu.sample import alt_draw\nfrom vllm.v1.worker.gpu.sample.bad_words import BadWordsState\n"),
    ("        # Apply temperature in place.\n        self.sampling_states.apply_temperature(\n",
     "        alt_draw.note(self, logits)\n        # Apply temperature in place.\n        self.sampling_states.apply_temperature(\n"),
    ("        processed_logits = self.apply_sampling_params(\n",
     "        alt_draw.begin(self, logits)\n        processed_logits = self.apply_sampling_params(\n"),
    ("        return self._sample_random(\n            processed_logits,\n            expanded_idx_mapping,\n            idx_mapping_np,\n            pos,\n            top_k,\n            top_p,\n            use_fused_sampler,\n        )\n",
     "        out = self._sample_random(\n            processed_logits,\n            expanded_idx_mapping,\n            idx_mapping_np,\n            pos,\n            top_k,\n            top_p,\n            use_fused_sampler,\n        )\n        return alt_draw.finish(self, out, expanded_idx_mapping, idx_mapping_np, pos)\n"),
]


def main(root):
    d = os.path.join(root, "vllm") if os.path.isdir(os.path.join(root, "vllm", "v1")) else root
    d = os.path.join(d, "v1", "worker", "gpu", "sample")
    f = os.path.join(d, "sampler.py")
    s = open(f).read()
    if "alt_draw" in s:
        sys.exit("already patched")
    for old, new in EDITS:
        if s.count(old) != 1:
            sys.exit(f"edit does not apply exactly once ({s.count(old)}): {old.splitlines()[0]}")
        s = s.replace(old, new)
    compile(s, f, "exec")
    compile(MODULE, "alt_draw.py", "exec")
    for name, text in (("alt_draw.py", MODULE), ("sampler.py", s)):
        tmp = os.path.join(d, name + ".tmp")
        with open(tmp, "w") as g:
            g.write(text)
        os.replace(tmp, os.path.join(d, name))
        py_compile.compile(os.path.join(d, name), doraise=True)
    print("patched", f)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 faults20.py <vllm package directory>")
    main(sys.argv[1])
