"""Figure 1: one returned token and the row of its own step. Source: run 21163676 (release vLLM 0.26.0, ordinary traffic), third saved example, data/21163676.jsonl.
Token texts from the vocabulary of Qwen3-0.6B. One column wide.py"""
import os, json, math, glob, matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
H = os.path.dirname(os.path.abspath(__file__)); BLUE, RED, DARK = "#0072B2", "#D55E00", "#33475B"
for p in glob.glob("/usr/local/texlive/*/texmf-dist/fonts/truetype/google/arimo/Arimo-*.ttf"): fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Arimo", "font.size": 7, "pdf.fonttype": 42})
e = json.loads(open(H + "/../data/21163676.jsonl").readline())["examples"][2]; row = e["row"]; T, TOPP = .7, .8
TEXT = {323: "“ and”", 11: "“,”", 13: "“.”", 1156: "“ first”"}
seen = sum(math.exp(l) for _, l in row); tail = (1 - seen + 2e-6) * math.exp(row[-1][1] * (1 / T - 1) - row[0][1] / T)      # bound for the tokens that are not shown
w = [math.exp((l - row[0][1]) / T) for _, l in row]; Z = sum(w); p = [x / Z for x in w]; assert e["token"] == row[1][0]
print(dict(token=e["token"], first=[(TEXT[t], round(l, 3), round(q, 4)) for (t, l), q in zip(row[:4], p)], in_front=round(p[0], 4), in_front_least=round(1 / (Z + tail), 4), unseen_at_most=tail, n=len(row)))
f = plt.figure(figsize=(3.33, 1.92)); a = f.add_axes([0, .40, 1, .60]); b = f.add_axes([.03, 0, .94, .40])
a.set(xlim=(0, 1), ylim=(0, 6.1)); a.axis("off"); X = (.05, .43, .62, .72)
for x, s, h in ((X[0], "token", "left"), (X[1], "log-prob.\nas returned", "right"), (X[2], "probability\nat temp. 0.7", "right")): a.text(x, 5.05, s, ha=h, va="bottom", color=DARK, fontsize=6.3, linespacing=1.05)
a.plot([.03, .97], [4.93, 4.93], color="#8895A0", lw=.5)
for i in range(4):
    y = 4.35 - .95 * i; hit = i == 1; c = RED if hit else "k"
    if hit: a.axhspan(y - .45, y + .45, .03, .97, color=RED, alpha=.13, lw=0)
    a.text(X[0], y, TEXT[row[i][0]], va="center", color=c, weight="bold" if hit else "normal"); a.text(X[1], y, f"−{-row[i][1]:.3f}", ha="right", va="center", color=c); a.text(X[2], y, f"{100 * p[i]:.1f}%", ha="right", va="center", color=c)
    if hit: a.text(.655, y, "◂ token returned", va="center", color=RED, weight="bold", fontfamily=["Arimo", "DejaVu Sans"])
a.text(X[0], .55, "and 16 more tokens", va="center", color=DARK, fontsize=6.3)
b.set(xlim=(0, 1), ylim=(-.95, 2.35)); b.axis("off"); x = 0; P = p[:3] + [1 - sum(p[:3])]
for q, c, s in zip(P, ("#B8C4CE", RED, "#D9E0E5", "#EEF1F4"), ("“ and”", "“,”", "“.”", "")):
    b.barh(0, q, left=x, height=1, color=c, edgecolor="white", lw=.8)
    if s: b.text(x + q / 2, 0, s, ha="center", va="center", color="white" if c == RED else "k", weight="bold" if c == RED else "normal")
    x += q
b.plot([TOPP, TOPP], [-.75, 1.0], color="k", lw=1); b.text(TOPP - .008, .62, "top-p = 0.8: the cut", ha="right", va="bottom", fontsize=6.6)
b.annotate("", xy=(p[0], .5), xytext=(p[0], 1.35), arrowprops=dict(arrowstyle="-|>", color=RED, lw=.8, shrinkA=0, shrinkB=0, mutation_scale=6)); b.text(1, 1.4, f"{100 * p[0]:.1f}% lies in front of “,”: forbidden", ha="right", va="bottom", color=RED, fontsize=6.6)
b.text(0, -.6, "0", ha="center", va="top", fontsize=6.3); b.text(1, -.6, "1", ha="center", va="top", fontsize=6.3)
f.savefig(H + "/row.pdf"); f.savefig(H + "/row.svg")
