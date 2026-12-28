"""python3 faults10.py <vllm package directory>: patches the installed vLLM (commit 28813522c).
Label A to J is read from /tmp/fault_label at each step; file missing or empty = original code."""
import os, sys, py_compile

MODULE = r'''# SPDX-License-Identifier: Apache-2.0
"""Alternative filter and draw, in float64, selected by /tmp/fault_label."""
import torch

_KIND = {'A': 8, 'B': 5, 'C': 0, 'D': 7, 'E': 6, 'F': 3, 'G': 9, 'H': 1, 'I': 2, 'J': 4}
_CHUNK = 32
_GEN = {}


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


def prepare(kind, x, t, k, p, m, head=None):
    """x: scores before temperature [n, V]; t, k, p, m: [n]. Returns the state `pick` draws from."""
    V = x.shape[1]
    x = x.to(torch.float64)
    t = t.to(torch.float64)
    t = torch.where(t == 0, torch.ones_like(t), t)[:, None]
    k, p, m = k[:, None], p.to(torch.float64)[:, None], m.to(torch.float64)[:, None]
    z = x / t
    s, order = torch.sort(z, dim=-1, descending=True, stable=True)
    q = torch.softmax(s, -1)
    rank = torch.arange(V, device=x.device)[None]
    keep = (q >= m * q[:, :1]) & (rank < k) & (q > 0)
    w = q * keep
    c = torch.cumsum(w, -1)
    base = c[:, -1:]
    keep = keep & ((c - w < p * base) | (p >= 1))
    keep[:, 0] = True
    n = keep.sum(-1, keepdim=True)
    if kind == 1:
        w = q * keep
        c = torch.cumsum(w, -1)
        keep = keep & ((c - w < p * c[:, -1:]) | (p >= 1))
        keep[:, 0] = True
        n = keep.sum(-1, keepdim=True)
    elif kind == 4:
        r = 2 ** torch.floor(torch.log2(n.to(torch.float64))).to(n.dtype)
        n = torch.where(m > 0, r, n)
        keep = keep & (rank < n)
    if kind == 7:
        y = (x / t).to(torch.bfloat16).to(torch.float64).gather(-1, order)
        q = torch.where(t == 1, q, torch.softmax(y, -1))
    w = q * keep
    c = torch.cumsum(w, -1)
    total = c[:, -1:]
    scale = total
    if kind == 3:
        scale = torch.where(k < V, torch.ones_like(total), total)
    elif kind == 5:
        scale = torch.where(p < 1, torch.minimum(p * base, total), total)
    elif kind == 6:
        head = total[:1].clone() if head is None else head
        scale = head.expand_as(total)
    return dict(kind=kind, s=s, order=order, w=w, c=c, n=n, scale=scale, head=head)


def columns(kind, V):
    return V if kind == 9 else 1024 if kind == 8 else 1


def pick(st, u):
    """Token ids [n, m] for uniforms u [n, m]; the kinds with a race take one row of uniforms per draw."""
    kind, order, n = st["kind"], st["order"], st["n"]
    if kind in (8, 9):
        noise = -torch.log(-torch.log(u))
        noise = noise.gather(-1, order % u.shape[1])
        i = (torch.log(st["w"]) + noise).argmax(-1, keepdim=True)
    else:
        i = torch.searchsorted(st["c"], u * st["scale"], right=True)
        if kind == 3:
            i = torch.where(i >= n, torch.zeros_like(i), i)
        i = torch.minimum(i, n - 1).clamp_(min=0)
        if kind == 2:
            v = st["s"].gather(-1, i)
            i = torch.searchsorted(-st["s"], -v)
    return order.gather(-1, i)


def draw(kind, x, t, k, p, m, seed=None, pos=None, fixed=None):
    out, head = [], None
    for a in range(0, x.shape[0], _CHUNK):
        b = slice(a, a + _CHUNK)
        st = prepare(kind, x[b], t[b], k[b], p[b], m[b], head)
        head = st["head"]
        f = (None, None, None) if fixed is None else (seed[b], pos[b], fixed[b])
        u = uniforms(st["order"].shape[0], columns(kind, x.shape[1]), x.device, *f)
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
        sys.exit("usage: python3 faults10.py <vllm package directory>")
    main(sys.argv[1])
