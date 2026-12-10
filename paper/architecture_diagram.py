"""Fig. 2 of the paper: overall benchmark pipeline in four stages (a schematic; no data is read).
Every number on the figure is stated in Section 4 of the manuscript.
Usage (from this folder):  python architecture_diagram.py  ->  figures/architecture_pipeline.pdf and .png (300 dpi)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
(HERE / "figures").mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.dpi": 300})

# Okabe-Ito hues, used as light fills with a darker edge of the same hue
STAGES = [("#0072B2", "#DCEBF5"), ("#009E73", "#DAF1EA"), ("#E69F00", "#FBEED3"), ("#CC79A7", "#F6E4EE")]
INK = "#222222"

W, H = 7.0, 2.72                       # inches; scaled to \linewidth (about 6.4 in) in the paper
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

COL_W, GAP_X, X0 = 1.56, 0.20, 0.07     # column width, gap between stages (arrow room), left margin
TOP, BOT = H - 0.05, 0.05
HEAD_H = 0.40
PX = 0.07                                # inner padding of a stage
PW = COL_W - 2 * PX                      # width of a sub-box
LH_T, LH_B = 0.135, 0.112                # line heights (in) of title and body text
PAD = 0.07                               # vertical padding inside a sub-box
boxes = []                               # (text artist, box extent) for the containment check


def box(x, y, w, h, edge, fill, lw=0.8, r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                linewidth=lw, edgecolor=edge, facecolor=fill))


def height(body):
    return 2 * PAD + LH_T + 0.03 + LH_B * (body.count("\n") + 1)


def item(x, y, edge, title, body):
    h = height(body)
    box(x, y, PW, h, edge, "white", lw=0.7, r=0.04)
    t = ax.text(x + PW / 2, y + h - PAD, title, ha="center", va="top", fontsize=7.0, fontweight="bold", color=INK)
    b = ax.text(x + PW / 2, y + h - PAD - LH_T - 0.03, body, ha="center", va="top", fontsize=6.3, color=INK,
                linespacing=1.22)
    boxes.extend([(t, (x, y, x + PW, y + h)), (b, (x, y, x + PW, y + h))])
    return h


def stack(col, edge, items):
    """Place sub-boxes top to bottom with equal gaps; arrows join consecutive boxes unless marked 'sep'."""
    x = cols[col] + PX
    top, bot = TOP - HEAD_H - 0.07, BOT + 0.07
    hs = [height(b) for _, b, _ in items]
    gap = (top - bot - sum(hs)) / (len(items) - 1)
    y = top
    for k, ((title, body, link), h) in enumerate(zip(items, hs)):
        item(x, y - h, edge, title, body)
        if k < len(items) - 1 and link:
            ax.add_patch(FancyArrowPatch((x + PW / 2, y - h), (x + PW / 2, y - h - gap), arrowstyle="-|>",
                                         mutation_scale=7, lw=0.8, color=edge, shrinkA=0, shrinkB=0))
        elif k < len(items) - 1:
            ym = y - h - gap / 2
            ax.plot([x + 0.12, x + PW - 0.12], [ym, ym], ls=(0, (2, 2)), lw=0.6, color=edge)
        y -= h + gap


cols = [X0 + i * (COL_W + GAP_X) for i in range(4)]
heads = [("1", "Data and temporal\npartitioning"), ("2", "Unsupervised\nrepresentation"),
         ("3", "Label-scarce methods\n($B$ = 20 to 500 labels)"), ("4", "Training and\nstatistical evaluation")]

for i, (x, (edge, fill)) in enumerate(zip(cols, STAGES)):
    box(x, BOT, COL_W, TOP - BOT, edge, fill, lw=0.9, r=0.07)
    box(x, TOP - HEAD_H, COL_W, HEAD_H, edge, edge, lw=0.9, r=0.07)
    n = ax.text(x + 0.10, TOP - HEAD_H / 2, heads[i][0], ha="left", va="center", fontsize=11, fontweight="bold",
                color="white")
    t = ax.text(x + 0.30, TOP - HEAD_H / 2, heads[i][1], ha="left", va="center", fontsize=7.0, fontweight="bold",
                color="white", linespacing=1.15)
    boxes.extend([(n, (x, TOP - HEAD_H, x + COL_W, TOP)), (t, (x, TOP - HEAD_H, x + COL_W, TOP))])
    if i < 3:   # arrow from this stage to the next, centred in the gap
        xa, xb = x + COL_W + 0.015, cols[i + 1] - 0.015
        ax.add_patch(FancyArrowPatch((xa, (TOP - HEAD_H + BOT) / 2), (xb, (TOP - HEAD_H + BOT) / 2),
                                     arrowstyle="-|>", mutation_scale=11, lw=1.3, color="#555555",
                                     shrinkA=0, shrinkB=0))

stack(0, STAGES[0][0], [
    ("Four NetFlow-v3 datasets", "UNSW, ToN, BoT, CIC18\n66.9 million flows, 5 to 15 families", True),
    ("Per-family chronological split", "flows ordered by time within\neach attack family: 60% unlabelled\n"
                                       "pool, 10% discarded gap, 30% later\ntest; no single global time cut", False),
    ("Control", "uniformly random 60/40 split", True)])
stack(1, STAGES[1][0], [
    ("Rank-Gauss transform", "quantile transform to a normal,\nfitted on $10^6$ pool flows", True),
    ("Contrastive MLP encoder", "SCARF-style corruption, no labels;\n$p$-256-256-32, InfoNCE loss;\n"
                                "retrained for every seed", True),
    ("Embeddings", r"$z_i=\phi(x_i)\in\mathbb{R}^{32}$, shared by" "\nevery rule that needs a geometry", True)])
stack(2, STAGES[2][0], [
    ("7 selection rules", "Random, Margin, k-Center,\nTypiClust, ProbCover,\nMaxHerding, FLOWSEED", True),
    ("Two arms per rule", "coverage-gated propagation\nof pseudo-labels, or -plain", False),
    ("5 learners on random labels", "Supervised, Self-training, Label\nspreading, TabPFN v2, TabICL v2", True)])
stack(3, STAGES[3][0], [
    ("Shared backbones", "histogram gradient boosting, MLP;\nOracle on 500,000 labelled flows", True),
    ("Test scoring", "500,000 test flows per seed;\nmacro-F1, MCC, recall per family", True),
    ("Statistics", "Holm-corrected Wilcoxon,\nFriedman with Nemenyi CD,\nbootstrap intervals;\n5,196 result rows", True)])

fig.savefig(HERE / "figures" / "architecture_pipeline.pdf")
fig.savefig(HERE / "figures" / "architecture_pipeline.png", dpi=300)

# clipping check: every text must lie inside the box it belongs to, and no two texts may overlap
fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = ax.transData.inverted()
out, ext = [], []
for t, (bx0, by0, bx1, by1) in boxes:
    (x0, y0), (x1, y1) = inv.transform(t.get_window_extent(r))
    ext.append((t, x0, y0, x1, y1))
    if x0 < bx0 + 0.02 or x1 > bx1 - 0.02 or y0 < by0 + 0.015 or y1 > by1 - 0.015:
        out.append((t.get_text()[:28], round(x0 - bx0, 3), round(bx1 - x1, 3), round(y0 - by0, 3), round(by1 - y1, 3)))
ov = [(a.get_text()[:18], b.get_text()[:18]) for i, (a, *p) in enumerate(ext) for (b, *q) in ext[i + 1:]
      if p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3]]
print("texts touching or crossing their box edge:", out or "none")
print("overlapping text pairs:", ov or "none")
