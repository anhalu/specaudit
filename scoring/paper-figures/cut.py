"""Figure 2. (a) row 15 (scores 21.25, 20.5, 17.875, 17.375 of run ec349ff7, request 5974) at temperature 0.7, relative to the largest probability; (b) the lead near 0 for 131,072 seeds,
noise rule of vLLM 0.35.0 (cert/edge.py). One column wide.py"""
import os, glob, numpy as np, matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
H = os.path.dirname(os.path.abspath(__file__)); BLUE, RED = "#0072B2", "#D55E00"
for p in glob.glob("/usr/local/texlive/*/texmf-dist/fonts/truetype/google/arimo/Arimo-*.ttf"): fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Arimo", "font.size": 7, "axes.linewidth": .5, "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
M = 0xFFFFFFFF; N = 1 << 17
def rot(v, k): return ((v << k) | (v >> (32 - k))) & M
def mix(h, k): k = (k * 0xCC9E2D51) & M; k = (rot(k, 15) * 0x1B873593) & M; h = rot(h ^ k, 13); return (h * 5 + 0xE6546B64) & M
def noise(seeds, pos, tok):
    h = np.zeros(len(seeds), np.uint64)
    for k in (seeds & M, seeds >> 32, np.full_like(seeds, pos), np.full_like(seeds, tok)): h = mix(h, k)
    h = h ^ 16; h ^= h >> 16; h = (h * 0x85EBCA6B) & M; h ^= h >> 13; h = (h * 0xC2B2AE35) & M; h ^= h >> 16
    return -np.log(-np.log1p(-(h.astype(float) + .5) / 2 ** 32))
T, x = .7, np.array([21.25, 20.5, 17.875, 17.375]); gap = x[0] - x[1]; rel = np.exp((x - x[0]) / T); S = np.arange(1, N + 1, dtype=np.uint64)
lead = gap / T + noise(S, 1, 400) - noise(S, 1, 481); d = gap / T - gap / (T * 1.001)
print(dict(rel=rel.round(4).tolist(), below=round(rel[1] * .9995, 4), above=round(rel[1] * 1.0005, 4), share=round(rel[1] / (1 + rel[1]), 4), flipped_high=int(((lead > 0) & (lead < d)).sum()), flipped_low=int(((lead < 0) & (lead > gap / T - gap / (T * .999))).sum()), seeds=N))
f = plt.figure(figsize=(3.33, 1.62)); a = f.add_axes([.12, .235, .365, .64]); b = f.add_axes([.565, .235, .395, .64])
a.bar(range(4), rel, color=["#B8C4CE", BLUE, "#B8C4CE", "#B8C4CE"], width=.7, lw=0); a.axhline(rel[1], color="k", lw=.7, ls=(0, (3, 2))); a.set(ylim=(0, 1.12), xlim=(-.5, 3.5), ylabel="Relative prob."); a.set_yticks([0, .5, 1]); a.set_xticks(range(4)); a.set_xticklabels(["$", "-", "Swim", "Sw"]); a.tick_params(axis="x", length=0)
a.text(3.45, rel[1] + .3, "min-p 0.3423:\nstays, 26% of draws", ha="right", va="center", color=BLUE, fontsize=6.3); a.text(3.45, rel[1] - .15, "0.3427: never", ha="right", va="center", color=RED, fontsize=6.3)
w = .004; z = lead[abs(lead) < w]; up = (z > 0) & (z < d); dn = (z < 0) & (z > -d)
for m, col, x0 in ((up, RED, 0), (dn, BLUE, -d)): b.axvspan(x0, x0 + d, color=col, alpha=.15, lw=0); b.vlines(z[m], 0, .5, color=col, lw=.6)
b.vlines(z[~up & ~dn], 0, .5, color="#8895A0", lw=.35); b.axvline(0, color="k", lw=.7)
b.set(xlim=(-w, w), ylim=(0, 1), xlabel="Lead of the first token"); b.set_yticks([]); b.spines["left"].set_visible(False); b.set_xticks([-w, 0, w]); b.set_xticklabels(["−0.004", "0", "0.004"])
b.text(d + .0002, .97, "changes if\ntemperature\n0.1% high", va="top", color=RED, fontsize=6.3); b.text(-d - .0002, .97, "changes if\ntemperature\n0.1% low", va="top", ha="right", color=BLUE, fontsize=6.3)
for x0, s in ((0., "a"), (.52, "b")): f.text(x0, .985, s, weight="bold", fontsize=8, va="top")
f.savefig(H + "/cut.pdf"); f.savefig(H + "/cut.svg")
