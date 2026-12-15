"""Schematic: which views are positives for SimCLR, SupCon and SupCon+U.

Each small pair of circles is the two augmented views of one image.  A vertical
line joins the two views of the same image; a shaded box marks images of the
same class (all their views are mutual positives).  Grouping and colours are
only illustrative: the real batch has 512 images and the labeled pool 5,000.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

COL = {"A": "#2C6FBB", "B": "#D97706", "U": "#6B7280"}
LIGHT = {"A": "#DCE9F7", "B": "#FBE7C6", "U": "#E5E7EB"}
ROWS = [
    dict(title="SimCLR  (no labels)", subtitle="Positives = the two views of the same image",
         kind={i: "U" for i in range(6)}, boxes=[], used=set(range(6)), note=None),
    dict(title="SupCon  (labeled images only)", subtitle="Positives = any two views of the same class",
         kind={0: "A", 1: "A", 2: "B", 3: "B", 4: "U", 5: "U"},
         boxes=[(0, 1, "class A"), (2, 3, "class B")], used={0, 1, 2, 3},
         note="5–6: unlabeled, not used"),
    dict(title="SupCon+U  (mix)", subtitle="Labeled: same class.   Unlabeled: own two views only",
         kind={0: "A", 1: "A", 2: "B", 3: "B", 4: "U", 5: "U"},
         boxes=[(0, 1, "class A"), (2, 3, "class B")], used=set(range(6)),
         note="5–6: unlabeled"),
]
XS = [0.7 + i * 0.95 for i in range(6)]
YB, YT = 0.55, 1.45

fig, axes = plt.subplots(3, 1, figsize=(11, 6.9))
for ax, row in zip(axes, ROWS):
    ax.set_xlim(-0.55, 6.0); ax.set_ylim(-0.15, 2.55); ax.axis("off")
    ax.text(-0.48, 2.38, row["title"], fontsize=13.5, weight="bold", va="center")
    ax.text(-0.48, 2.12, row["subtitle"], fontsize=10.2, color="#333333", va="center")
    if row["note"]:
        ax.text(5.55, 2.30, row["note"], fontsize=8.6, color="#555555", ha="right", va="center")
    for start, end, lab in row["boxes"]:
        x0 = XS[start] - 0.30
        x1 = XS[end] + 0.30
        box = FancyBboxPatch((x0, 0.18), x1 - x0, 1.55,
                             boxstyle="round,pad=0.02,rounding_size=0.10",
                             facecolor=LIGHT[row["kind"][start]], edgecolor=COL[row["kind"][start]],
                             lw=1.1, alpha=0.75, zorder=0)
        ax.add_patch(box)
        ax.text((x0 + x1) / 2, 1.80, lab, ha="center", fontsize=9.2,
                color=COL[row["kind"][start]], zorder=3)
    for i, x in enumerate(XS):
        kind = row["kind"][i]
        used = i in row["used"]
        alpha = 1.0 if used else 0.30
        ls = "-" if used else (0, (2, 2))
        ax.plot([x, x], [YB + 0.14, YT - 0.14], color=COL[kind], lw=1.6, ls=ls,
                alpha=alpha, zorder=1)
        for y in (YB, YT):
            ax.add_patch(Circle((x, y), 0.135, facecolor=COL[kind], edgecolor="white",
                                lw=1.2, alpha=alpha, zorder=2))
        ax.text(x, 0.07, str(i + 1), ha="center", fontsize=8.6,
                color="#333333" if used else "#999999")
    ax.text(-0.48, YT, "view 2", fontsize=7.8, color="#777777", ha="right", va="center")
    ax.text(-0.48, YB, "view 1", fontsize=7.8, color="#777777", ha="right", va="center")

fig.text(0.5, 0.025,
         "Two circles = two augmented views of one image   ·   vertical line = same-image positive pair\n"
         "Shaded box = labeled images of the same class: all their views are mutual positives   ·   "
         "blue/orange = labeled classes, gray = unlabeled",
         ha="center", va="bottom", fontsize=8.5, color="#333333")
fig.subplots_adjust(left=0.04, right=0.985, top=0.99, bottom=0.11, hspace=0.15)
out = "/tmp/positive_pairs.png"
fig.savefig(out, dpi=220, facecolor="white")
print("wrote", out)
