"""Which errors of top-p the answers still allow. One cell is one value of our list. Data: data/evidence.json (figs/evidence_data.py, from the saved answers). One column wide.py"""
import os, json, glob, matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt; from matplotlib import font_manager as fm; from matplotlib.patches import Rectangle
H = os.path.dirname(os.path.abspath(__file__)); BLUE, RED, GREY = "#0072B2", "#F0C3A3", "#C9D0D6"
for p in glob.glob("/usr/local/texlive/*/texmf-dist/fonts/truetype/google/arimo/Arimo-*.ttf"): fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Arimo", "font.size": 7, "pdf.fonttype": 42})
D = {(r["part"], r["server"]): r for r in json.load(open(H + "/../data/evidence.json"))}
ROWS = [("Ordinary traffic, 89,600 tokens", [("traffic", "release", "0.35.0", 0), ("traffic", "topp*0.99", "top-p 1% too small", -1), ("traffic", "topp*0.999", "top-p 0.1% too small", -.1), ("traffic", "topp*1.001", "top-p 0.1% too large", .1), ("traffic", "0.26.0", "0.26.0", None)]),
        ("Beside a cut, 768 tokens", [("cut", "release", "0.35.0", 0), ("cut", "topp*0.999", "top-p 0.1% too small", -.1), ("cut", "topp*1.01", "top-p 1% too large", 1)])]
V = [e for e, _ in D["traffic", "release"]["curve"]]; n = len(V); X0 = .30
f = plt.figure(figsize=(3.33, 2.02)); a = f.add_axes([0, 0, 1, 1]); a.set(xlim=(0, 1), ylim=(0, 1)); a.axis("off"); w = (.985 - X0) / n; h = .068; y = .925; top = y
for title, rows in ROWS:
    a.text(0.005, y, title, weight="bold", va="center"); y -= .078
    for part, srv, name, true in rows:
        c = D[part, srv]["curve"]; assert [e for e, _ in c] == V; a.text(X0 - .012, y, name, ha="right", va="center", fontsize=6.6); left = []
        for i, (e, ev) in enumerate(c):
            col = GREY if ev is None else RED if ev >= 3 else BLUE; left += [e] if col == BLUE else []
            a.add_patch(Rectangle((X0 + i * w, y - h / 2), w * .9, h, color=col, lw=0))
        if true is not None: i = V.index(true); a.plot([X0 + (i + .45) * w], [y], "o", ms=1.9, color="white" if c[i][1] is not None and c[i][1] < 3 else "k", mew=0)
        print(part, srv, "left:", left); y -= .082
    y -= .022
bottom = y + .05
for e, s in ((-20, "−20"), (-1, "−1"), (-.1, "−0.1"), (0, "0"), (.1, "+0.1"), (1, "+1"), (20, "+20%")):
    i = V.index(e); a.text(X0 if e == -20 else min(X0 + (i + .45) * w, .985), bottom - .012, s, ha="right" if e == 20 else "left" if e == -20 else "center", va="top", fontsize=6.3); a.plot([X0 + (i + .45) * w] * 2, [bottom - .008, bottom + .012], color="k", lw=.5)
a.text(X0 - .012, bottom - .012, "error of top-p", ha="right", va="top", fontsize=6.3)
for x, col, s in ((.005, BLUE, "still possible"), (.255, RED, "1,000 times worse than others"), (.665, GREY, "forbids a returned token")):
    a.add_patch(Rectangle((x, .012), .022, .045, color=col, lw=0)); a.text(x + .03, .034, s, va="center", fontsize=6.3)
f.savefig(H + "/left.pdf"); f.savefig(H + "/left.svg")
