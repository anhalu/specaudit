"""Figure 3. Real commits: one column per official build in time order, one row per reading, dark where the build is wrong; four releases at the right. Data: data/commits.json (copy of frozen-network/commits_second_pass.json).
py"""
import os, glob, json, matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
H = os.path.dirname(os.path.abspath(__file__)); DARK, NONE, MID = "#33475B", "#F1F3F5", "#D55E00"
for p in glob.glob("/usr/local/texlive/*/texmf-dist/fonts/truetype/google/arimo/Arimo-*.ttf"): fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Arimo", "font.size": 7, "pdf.fonttype": 42})
D = json.load(open(H + "/../data/commits.json")); C = D["commits"]; n = len(C); assert [c["date"] for c in C] == sorted(c["date"] for c in C)
REL = ["0.25.1", "0.26.0", "0.30.0", "0.35.0"]; W, G = 2.3, n + 1.2   # releases: wider columns after a gap
COL = [(i, 1, c) for i, c in enumerate(C)] + [(G + W * j, W, D["releases"][v]) for j, v in enumerate(REL)]
R = [("seeded", "Seeded answers, beside the cut", 64), ("lp_ordinary", "Log-prob., ordinary settings", 64), ("lp_cut", "Log-prob., beside the cut", 128), ("lp_full", "Log-prob., full batch", 256), ("lp_small", "Log-prob., small batches", 48), ("heavy_default", "Heavy token, default path", 28), ("heavy_greedy", "Heavy token, beside greedy", 28)]
f = plt.figure(figsize=(7.0, 2.2)); a = f.add_axes([.232, .165, .765, .62]); right = G + W * 4
def block(x, w, y, vals, hatch=False):
    a.add_patch(plt.Rectangle((x, y - .42), w, .84, fc="#C3CCD4" if hatch else DARK, ec=DARK if hatch else "none", lw=.5))
    lo, hi = min(vals), max(vals); s = str(lo) if lo == hi else f"{lo} to {hi}"
    if hatch: a.text(x + w / 2, y + .03, s, ha="center", va="center", fontsize=5)
    elif w >= 3 or lo == hi: a.text(x + w / 2, y + .03, s, ha="center", va="center", color="white", fontsize=6 if w > 1 else 5)
for y, (k, _, of) in enumerate(R):
    for x, w, c in COL: a.add_patch(plt.Rectangle((x + .04, y - .42), w - .08, .84, fc="white" if c.get("error") else NONE, ec="none"))
    i = 0
    while i < len(COL):
        x, w, c = COL[i]; v = c.get(k); j = i
        if v:
            special = c is C[8]     # the 16-bit build stands alone
            while not special and j + 1 < n and i < n and C[j + 1].get(k) and j + 1 != 8 : j += 1
            block(x, (COL[j][0] + COL[j][1]) - x, y, [COL[q][2][k] for q in range(i, j + 1)], hatch=k == "seeded" and i == 0)
        i = j + 1
assert C[8]["sha"].startswith("425c4eafb0")
bad = [i for i, c in enumerate(C) if c.get("error")]
for i in bad: a.text(i + .5, 3, "did not start", rotation=90, ha="center", va="center", fontsize=5, color="#606060")
y = len(R) + .15; runs = []   # noise rule of each build
for x, w, c in COL:
    k = c.get("noise") or runs[-1][2]
    if runs and runs[-1][2] == k and x < n: runs[-1][1] = x + w
    else: runs.append([x, x + w, k])
NAME = {"neither": "A", "flip": "B: new formula", "hash": "C: new generator"}
for x0, x1, k in runs:
    a.add_patch(plt.Rectangle((x0, y - .4), x1 - x0, .8, fc="white", ec="k", lw=.5)); a.text((x0 + x1) / 2, y + .03, NAME[k] if x1 - x0 > 5 else NAME[k][0], ha="center", va="center", fontsize=6 if x1 - x0 > 1 else 5)
a.set(xlim=(0, right), ylim=(y + .45, -.5)); a.set_yticks(list(range(len(R))) + [y]); a.set_yticklabels([f"{l} ({of})" for _, l, of in R] + ["Noise rule of the build"]); a.set_xticks([]); a.tick_params(length=0, pad=2)
m, xt, xl = None, [], []
for i, c in enumerate(C):
    if c["date"][:7] != m: m = c["date"][:7]; xt.append(i); xl.append(["June", "July", "Aug", "Sept", "Oct", "Nov", "Dec"][int(m[5:]) - 6])
for x in xt[1:]: a.plot([x, x], [-.5, y + .75], color="#707070", lw=.5, ls=(0, (2, 2)), clip_on=False)
for x, l in zip(xt, xl): a.text(x + .15, y + .6, l, va="top", ha="left", fontsize=7)
for j, v in enumerate(REL): a.text(G + W * (j + .5), -.62, v, rotation=60, ha="left", va="bottom", fontsize=6.5, rotation_mode="anchor")
a.text(G + W * 2, y + .6, "Releases", va="top", ha="center")
L = {"16908e132e": ("#45996", 0), "425c4eafb0": ("#48641", 0), "1134545b6f": ("revert", 1.3), "405bc86768": ("#51507", 0), "bf95f58d10": ("#54651", 0), "18553c5c9f": ("#51367", 0), "9792639fe1": ("#66792", 0)}
for i, c in enumerate(C):
    if c["sha"][:10] in L: s, dx = L[c["sha"][:10]]; a.plot([i + .5, i + .5, i + .5 + dx], [-.48, -.68, -.8], color="k", lw=.6, clip_on=False); a.text(i + .75 + dx, -.85, s, rotation=35, ha="left", va="bottom", fontsize=6.5, rotation_mode="anchor")
for s in a.spines.values(): s.set_visible(False)
f.savefig(H + "/commits.pdf"); f.savefig(H + "/commits.svg"); print(n, "columns,", len(bad), "did not start")
