"""Fig. 1 of the paper: schematic of the per-family chronological split (no data is read; times are illustrative).
Usage (from this folder):  python split_schematic.py   ->  figures/split_schematic.pdf and .png (300 dpi)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
(HERE / "figures").mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "pdf.fonttype": 42, "savefig.dpi": 300})

POOL, GAP, TEST = "#0072B2", "#BBBBBB", "#E69F00"   # Okabe-Ito blue, grey, orange
FRAC = [(0.0, 0.6, POOL), (0.6, 0.7, GAP), (0.7, 1.0, TEST)]


def segment(ax, y, t0, t1, h=0.56):
    """Draw one family's time range [t0, t1] split 60/10/30 by its own flow order."""
    for a, b, col in FRAC:
        ax.add_patch(Rectangle((t0 + a * (t1 - t0), y - h / 2), (b - a) * (t1 - t0), h, facecolor=col,
                               edgecolor="white", linewidth=0.6, hatch="////" if col == GAP else None))


fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.28})

# (a) within-family order: every family is split by its own flow order
fams_a = ["Benign", "Attack A", "Attack B", "Attack C"]
for i, f in enumerate(fams_a):
    segment(axa, len(fams_a) - 1 - i, 0, 100)
axa.set_yticks(range(len(fams_a))); axa.set_yticklabels(fams_a[::-1])
axa.set_xlim(0, 100); axa.set_ylim(-0.7, len(fams_a) - 0.3)
axa.set_xticks([0, 60, 70, 100]); axa.set_xticklabels(["0%", "60%", "70%", "100%"])
axa.set_xlabel("Position in the family's own flows, sorted by start time")
for x0, x1, txt in [(0, 60, "pool (60%)"), (60, 70, "gap"), (70, 100, "test (30%)")]:
    axa.text((x0 + x1) / 2, len(fams_a) - 0.45, txt, ha="center", va="bottom", fontsize=7)
axa.set_title("(a) Split within each family", loc="left", fontsize=8.5)
for s in ("top", "right"):
    axa.spines[s].set_visible(False)

# (b) absolute time: campaigns of different families overlap across families
spans = {"Benign": (0, 100), "Attack A": (8, 26), "Attack B": (36, 50), "Attack C": (68, 92)}
fams_b = list(spans)
for i, f in enumerate(fams_b):
    segment(axb, len(fams_b) - 1 - i, *spans[f])
axb.set_yticks(range(len(fams_b))); axb.set_yticklabels(fams_b[::-1])
axb.set_xlim(0, 100); axb.set_ylim(-0.7, len(fams_b) + 0.45)
axb.set_xticks([]); axb.set_xlabel("Absolute flow start time (one capture)")
axb.axvline(60, color="black", linestyle="--", linewidth=0.8)
axb.text(61.0, len(fams_b) - 0.6, "one global time cut:\nA and B lie wholly before it,\nC wholly after it",
         fontsize=6.5, va="bottom")
# A's test flows start before B's and C's pool flows: cross-family overlap
ya = len(fams_b) - 1 - fams_b.index("Attack A")
yb = len(fams_b) - 1 - fams_b.index("Attack B")
axb.annotate("", xy=(37, yb + 0.30), xytext=(24.5, ya - 0.30),
             arrowprops=dict(arrowstyle="->", color="black", linewidth=0.7))
axb.text(29, ya + 0.02, "A's test flows start before\nB's and C's pool flows", fontsize=6.5, va="center")
axb.set_title("(b) The same split on the absolute time axis", loc="left", fontsize=8.5)
for s in ("top", "right"):
    axb.spines[s].set_visible(False)

handles = [Rectangle((0, 0), 1, 1, facecolor=POOL), Rectangle((0, 0), 1, 1, facecolor=GAP, hatch="////", edgecolor="white"),
           Rectangle((0, 0), 1, 1, facecolor=TEST)]
fig.legend(handles, ["Pool (unlabelled; labels are queried here)", "Discarded gap", "Test"], loc="lower center",
           ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(bottom=0.25, top=0.88, left=0.08, right=0.99)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"split_schematic.{ext}", bbox_inches="tight")
print("wrote figures/split_schematic.pdf and .png")
