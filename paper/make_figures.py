"""Generate vector figures for the paper from the audited result archives."""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["Fixed25", "Early", "Late", "Shuffled"]
CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

SCHED_COLORS = {
    "Fixed25": "#0072B2",
    "Early": "#D55E00",
    "Late": "#009E73",
    "Shuffled": "#7F7F7F",
}
LR_COLORS = {"cosine": "#2166AC", "constant": "#D6604D"}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }
)


def read_csv(name: str) -> list[dict]:
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_all():
    rows = {
        "cosine": read_csv("course_main_s5_runs.csv"),
        "constant": read_csv("constant.csv"),
    }
    preds = {}
    for sched in ("cosine", "constant"):
        preds[sched] = {}
        suffix = "" if sched == "cosine" else "_constant"
        with zipfile.ZipFile(ROOT / "results" / f"e100_{sched}.zip") as z:
            for group in GROUPS:
                stack = []
                for seed in range(5):
                    name = f"dyn_{group.lower()}_e100{suffix}_s{seed}"
                    with np.load(io.BytesIO(z.read(name + "/preds.npz"))) as d:
                        stack.append(d["linear_lab"])
                preds[sched][group] = np.stack(stack)
    labels = np.load(ROOT / "results" / "test_labels_cifar10.npy")
    return rows, preds, labels


def values(rows, sched, group):
    rec = [r for r in rows[sched] if r["group"] == group]
    assert len(rec) == 5
    return np.array([float(r["lp5k"]) for r in rec])


def lr_curve(steps=9700, base=0.25, warmup_frac=0.05, schedule="cosine"):
    warmup = max(1, int(warmup_frac * steps))
    t = np.arange(steps)
    lr = np.empty(steps)
    lr[:warmup] = base * (t[:warmup] + 1) / warmup
    if schedule == "cosine":
        progress = (t[warmup:] - warmup) / max(1, steps - warmup)
        lr[warmup:] = base * 0.5 * (1.0 + np.cos(np.pi * progress))
    else:
        lr[warmup:] = base
    return lr


def labeled_share(steps=9700):
    seq = {"Fixed25": np.full(steps, 128.0)}
    early = np.full(steps, 64.0)
    early[: steps // 2] = 192.0
    seq["Early"] = early
    seq["Late"] = early[::-1]
    shuffled = np.repeat([192.0, 64.0], steps // 2)
    np.random.RandomState(0).shuffle(shuffled)
    seq["Shuffled"] = shuffled
    return {k: v / 512.0 for k, v in seq.items()}


def bootstrap_ci_from_report():
    """Values copied from the audited reports (20,000 stratified draws)."""
    return {}


def add_panel_label(ax, text):
    ax.set_title(text, loc="left", pad=5)


def fig1(rows):
    fig = plt.figure(figsize=(7.05, 2.02))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.12, 1.28], wspace=0.39)

    # (a) schedules
    ax = fig.add_subplot(gs[0, 0])
    shares = labeled_share()
    x = np.arange(9700)
    ax.plot(x, shares["Shuffled"], drawstyle="steps-post", color="#9A9A9A", lw=0.30, alpha=0.28, zorder=1)
    ax.plot(x, shares["Fixed25"], drawstyle="steps-post", color=SCHED_COLORS["Fixed25"], lw=1.5, zorder=3)
    ax.plot(x, shares["Early"], drawstyle="steps-post", color=SCHED_COLORS["Early"], lw=1.5, zorder=4)
    ax.plot(x, shares["Late"], drawstyle="steps-post", color=SCHED_COLORS["Late"], lw=1.5, ls=(0, (4, 1.7)), zorder=4)
    ax.axvline(4850, color="#333333", lw=0.55, ls=(0, (2, 2)), zorder=2)
    ax.set_xlim(0, 11900)
    ax.set_ylim(0.02, 0.44)
    ax.set_xticks([0, 4850, 9700])
    ax.set_xticklabels(["0", "4,850", "9,700"])
    ax.set_yticks([0.125, 0.25, 0.375])
    ax.set_yticklabels(["12.5%", "25%", "37.5%"])
    ax.set_xlabel("Gradient step")
    ax.set_ylabel("Labeled images per batch")
    add_panel_label(ax, "(a) Four batch schedules")
    ax.text(9870, 0.375, "Late", color=SCHED_COLORS["Late"], va="center", ha="left", fontsize=6.6)
    ax.text(9870, 0.25, "Fixed25", color=SCHED_COLORS["Fixed25"], va="center", ha="left", fontsize=6.6)
    ax.text(9870, 0.125, "Early", color=SCHED_COLORS["Early"], va="center", ha="left", fontsize=6.6)
    ax.text(
        6100,
        0.295,
        "Shuffled\n(random order)",
        color="#505050",
        va="center",
        ha="center",
        fontsize=5.9,
        linespacing=0.95,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.0),
        zorder=5,
    )

    # (b) LP-5k means
    ax = fig.add_subplot(gs[0, 1])
    for i, group in enumerate(GROUPS):
        for j, sched in enumerate(("cosine", "constant")):
            v = values(rows, sched, group)
            dx = -0.11 if j == 0 else 0.11
            marker = "o" if j == 0 else "s"
            ax.errorbar(
                i + dx,
                v.mean(),
                yerr=v.std(ddof=1),
                color=LR_COLORS[sched],
                marker=marker,
                ms=4.0,
                lw=0.9,
                capsize=2.0,
                capthick=0.7,
                elinewidth=0.9,
                zorder=3,
            )
            if j == 0:
                ax.text(i + dx, v.mean() + v.std(ddof=1) + 0.12, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=5.9, color=LR_COLORS[sched])
            else:
                ax.text(i + dx, v.mean() - v.std(ddof=1) - 0.12, f"{v.mean():.2f}", ha="center", va="top", fontsize=5.9, color=LR_COLORS[sched])
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Fixed25", "Early", "Late", "Shuffled"], rotation=0)
    ax.set_ylim(78.30, 83.18)
    ax.set_ylabel("LP-5k test accuracy (%)")
    ax.grid(axis="y", color="#DDDDDD", lw=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    add_panel_label(ax, "(b) Accuracy (5-seed mean ± SD)")
    ax.legend(
        handles=[
            Line2D([0], [0], color=LR_COLORS["cosine"], marker="o", ms=3.5, lw=0.9, label="Cosine"),
            Line2D([0], [0], color=LR_COLORS["constant"], marker="s", ms=3.5, lw=0.9, label="Constant"),
        ],
        loc="upper center",
        frameon=False,
        ncol=2,
        handlelength=1.5,
        columnspacing=0.9,
        borderaxespad=0.1,
        fontsize=6.3,
    )

    # (c) Early-Late per seed and CI
    ax = fig.add_subplot(gs[0, 2])
    cis = {"cosine": (1.20, 0.65, 1.74), "constant": (1.28, 0.75, 1.80)}
    ypos = {"cosine": 1.0, "constant": 0.0}
    diffs = {s: values(rows, s, "Early") - values(rows, s, "Late") for s in ("cosine", "constant")}
    jitter = np.array([-0.07, -0.035, 0.0, 0.035, 0.07])
    for sched in ("cosine", "constant"):
        y = ypos[sched]
        for seed in range(5):
            ax.plot(
                [diffs["cosine"][seed], diffs["constant"][seed]],
                [ypos["cosine"], ypos["constant"]],
                color="#BBBBBB", lw=0.45, zorder=1,
            )
            ax.scatter(diffs["cosine"][seed], ypos["cosine"] + jitter[seed], s=9, color=LR_COLORS["cosine"], alpha=0.65, zorder=3, linewidths=0)
            ax.scatter(diffs["constant"][seed], ypos["constant"] + jitter[seed], s=9, color=LR_COLORS["constant"], alpha=0.65, zorder=3, linewidths=0)
        mean, lo, hi = cis[sched]
        ax.errorbar(
            mean,
            y,
            xerr=[[mean - lo], [hi - mean]],
            fmt="D",
            ms=3.6,
            color="#111111",
            ecolor="#111111",
            elinewidth=1.0,
            capsize=2.2,
            capthick=0.8,
            zorder=5,
        )
        ax.text(hi + 0.08, y, f"+{mean:.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="left", fontsize=6.0)
    ax.axvline(0, color="#333333", lw=0.65, ls=(0, (2, 2)))
    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels(["Cosine", "Constant"])
    ax.set_ylim(-0.48, 1.48)
    ax.set_xlim(-0.25, 2.45)
    ax.set_xlabel("Early − Late (LP-5k points)")
    add_panel_label(ax, "(c) Ordering effect per seed")

    fig.savefig(OUT / "fig1_overview.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT / "fig1_overview.png", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def fig2(rows):
    fig = plt.figure(figsize=(7.05, 1.86))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.22, 1.02], wspace=0.43)

    # (a) LR curves
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(9700)
    for sched in ("cosine", "constant"):
        lr = lr_curve(schedule=sched)
        ax.plot(x, lr, color=LR_COLORS[sched], lw=1.35)
        first = 100 * lr[:4850].sum() / lr.sum()
        ax.text(
            9500,
            0.022 if sched == "cosine" else 0.212,
            f"{first:.1f}% ({sched})",
            color=LR_COLORS[sched],
            ha="right",
            va="bottom",
            fontsize=6.2,
        )
    ax.axvline(4850, color="#333333", lw=0.5, ls=(0, (2, 2)))
    ax.set_xlim(0, 9700)
    ax.set_ylim(0, 0.292)
    ax.set_xticks([0, 4850, 9700])
    ax.set_xticklabels(["0", "4,850", "9,700"])
    ax.set_yticks([0, 0.10, 0.20, 0.25])
    ax.set_xlabel("Gradient step")
    ax.set_ylabel("Learning rate")
    add_panel_label(ax, "(a) LR profiles")

    # (b) LR-weighted labeled share
    ax = fig.add_subplot(gs[0, 1])
    data = {}
    steps = 9700
    counts = {"Fixed25": np.full(steps, 128)}
    counts["Early"] = np.repeat([192, 64], steps // 2)
    counts["Late"] = np.repeat([64, 192], steps // 2)
    shuffled = np.repeat([192, 64], steps // 2)
    np.random.RandomState(0).shuffle(shuffled)
    counts["Shuffled"] = shuffled
    for sched in ("cosine", "constant"):
        lr = lr_curve(steps=steps, schedule=sched)
        data[sched] = {
            group: float(100 * (lr * counts[group]).sum() / (512 * lr.sum()))
            for group in GROUPS
        }
    width = 0.34
    xpos = np.arange(4)
    for j, sched in enumerate(("cosine", "constant")):
        vals = [data[sched][g] for g in GROUPS]
        offset = -width / 2 if j == 0 else width / 2
        bars = ax.bar(xpos + offset, vals, width=width * 0.92, color=LR_COLORS[sched], edgecolor="white", linewidth=0.3, zorder=2)
        for x0, v in zip(xpos + offset, vals):
            ax.text(x0, v - 1.15, f"{v:.2f}", ha="center", va="top", fontsize=5.5, rotation=90, color="white", zorder=3)
    ax.axhline(25, color="#444444", lw=0.55, ls=(0, (2, 2)), zorder=1)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["Fixed25", "Early", "Late", "Shuffled"])
    ax.set_ylim(0, 38)
    ax.set_ylabel("LR-weighted labeled share (%)")
    add_panel_label(ax, "(b) Label exposure under LR weighting")
    ax.grid(axis="y", color="#DDDDDD", lw=0.4, alpha=0.7)
    ax.set_axisbelow(True)

    # (c) difference-in-differences by seed
    ax = fig.add_subplot(gs[0, 2])
    ddid = (values(rows, "constant", "Early") - values(rows, "constant", "Late")) - (
        values(rows, "cosine", "Early") - values(rows, "cosine", "Late")
    )
    ys = np.arange(4, -1, -1)
    for seed, y in enumerate(ys):
        ax.hlines(y, 0, ddid[seed], color="#777777", lw=0.55)
        ax.scatter(ddid[seed], y, s=15, color="#333333", zorder=3, linewidths=0)
    ax.errorbar(0.084, -1.25, xerr=[[0.084 + 0.654], [0.834 - 0.084]], fmt="D", ms=3.3, color="#111111", capsize=2.0, elinewidth=0.9, capthick=0.7, zorder=4)
    ax.axvline(0, color="#333333", lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(list(ys) + [-1.25])
    ax.set_yticklabels(["s0", "s1", "s2", "s3", "s4", "mean"])
    ax.set_ylim(-1.85, 4.55)
    ax.set_xlim(-0.82, 1.05)
    ax.set_xlabel("Constant − cosine (Early − Late)")
    add_panel_label(ax, "(c) Difference-in-differences")

    fig.savefig(OUT / "fig2_control.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT / "fig2_control.png", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def fig3(rows, preds, labels):
    fig = plt.figure(figsize=(7.05, 1.96))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.45], wspace=0.38)

    # (a) test CDNV
    ax = fig.add_subplot(gs[0, 0])
    cdnv = {}
    for sched in ("cosine", "constant"):
        cdnv[sched] = {}
        for group in GROUPS:
            rec = [r for r in rows[sched] if r["group"] == group]
            cdnv[sched][group] = np.mean([float(r["cdnv_test"]) for r in rec])
    width = 0.34
    xpos = np.arange(4)
    for j, sched in enumerate(("cosine", "constant")):
        vals = [cdnv[sched][g] for g in GROUPS]
        offset = -width / 2 if j == 0 else width / 2
        ax.bar(xpos + offset, vals, width=width * 0.92, color=LR_COLORS[sched], edgecolor="white", linewidth=0.3, zorder=2)
        for x0, v in zip(xpos + offset, vals):
            ax.text(x0, v + 0.035, f"{v:.3f}", ha="center", va="bottom", fontsize=5.4, color=LR_COLORS[sched])
    ax.set_xticks(xpos)
    ax.set_xticklabels(["Fixed25", "Early", "Late", "Shuffled"])
    ax.set_ylim(0, 2.44)
    ax.set_ylabel("CDNV on test images (lower = tighter)")
    add_panel_label(ax, "(a) Test-set class tightness")
    ax.legend(
        handles=[
            Patch(facecolor=LR_COLORS["cosine"], label="Cosine"),
            Patch(facecolor=LR_COLORS["constant"], label="Constant"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        ncol=2,
        handlelength=1.0,
        columnspacing=0.8,
        borderaxespad=0.1,
        fontsize=5.8,
    )

    # (b) per-class Early - Late
    ax = fig.add_subplot(gs[0, 1])
    for sched, marker in (("cosine", "o"), ("constant", "s")):
        diffs = []
        for c in range(10):
            mask = labels == c
            early = 100 * (preds[sched]["Early"][:, mask] == labels[mask]).mean()
            late = 100 * (preds[sched]["Late"][:, mask] == labels[mask]).mean()
            diffs.append(early - late)
        diffs = np.array(diffs)
        ys = np.arange(9, -1, -1)
        ax.scatter(diffs, ys, s=16, marker=marker, color=LR_COLORS[sched], label="Cosine" if sched == "cosine" else "Constant", zorder=3, linewidths=0)
        if sched == "cosine":
            cos_diffs = diffs
        else:
            const_diffs = diffs
    for y, a, b in zip(np.arange(9, -1, -1), cos_diffs, const_diffs):
        ax.plot([min(a, b), max(a, b)], [y, y], color="#BBBBBB", lw=0.55, zorder=1)
    # Highlight the two negative exceptions
    ax.annotate("deer", xy=(cos_diffs[4], 5), xytext=(cos_diffs[4] - 0.1, 5.42), fontsize=5.8, ha="right", arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
    ax.annotate("dog", xy=(const_diffs[5], 4), xytext=(const_diffs[5] + 0.1, 4.42), fontsize=5.8, ha="left", arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
    ax.axvline(0, color="#333333", lw=0.65, ls=(0, (2, 2)))
    ax.set_yticks(np.arange(9, -1, -1))
    ax.set_yticklabels(CLASSES)
    ax.set_xlim(-2.0, 4.6)
    ax.set_ylim(-0.55, 9.75)
    ax.set_xlabel("Early − Late accuracy difference (points)")
    add_panel_label(ax, "(b) Per-class Early−Late effect")
    ax.legend(loc="lower right", frameon=False, ncol=2, handlelength=0.9, columnspacing=0.8, borderaxespad=0.2, fontsize=6.0)

    fig.savefig(OUT / "fig3_analysis.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT / "fig3_analysis.png", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def main():
    rows, preds, labels = load_all()
    fig1(rows)
    fig2(rows)
    fig3(rows, preds, labels)
    print("wrote", *sorted(str(p) for p in OUT.glob("fig*.pdf")), sep="\n  ")


if __name__ == "__main__":
    main()
