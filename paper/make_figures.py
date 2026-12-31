"""Generate vector figures for the paper from the audited result archives."""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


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
    "Early": "#BD5000",
    "Late": "#008060",
    "Shuffled": "#424650",
}
LR_COLORS = {"cosine": "#2166AC", "constant": "#BD4C38"}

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
    shares = {}
    for sched in ("cosine", "constant"):
        preds[sched] = {}
        shares[sched] = {}
        suffix = "" if sched == "cosine" else "_constant"
        with zipfile.ZipFile(ROOT / "results" / f"e100_{sched}.zip") as z:
            for group in GROUPS:
                stack = []
                runs = []
                for seed in range(5):
                    name = f"dyn_{group.lower()}_e100{suffix}_s{seed}"
                    # Use the recorded batches, including the seed-specific shuffle.
                    rec = json.loads(z.read(name + "/result.json"))
                    counts = np.empty(rec["steps"], dtype=int)
                    pos = 0
                    for start, count, length in rec["labeled_segments"]:
                        assert start == pos
                        counts[start:start + length] = count
                        pos += length
                    assert pos == len(counts) == 9700 and counts.sum() == 1241600
                    runs.append(counts / rec["args"]["batch_size"])
                    with np.load(io.BytesIO(z.read(name + "/preds.npz"))) as d:
                        stack.append(d["linear_lab"])
                preds[sched][group] = np.stack(stack)
                shares[sched][group] = np.stack(runs)
    labels = np.load(ROOT / "results" / "test_labels_cifar10.npy")
    for group in GROUPS:
        assert np.array_equal(shares["cosine"][group], shares["constant"][group])
    return rows, preds, labels, shares["cosine"]


def values(rows, sched, group):
    rec = sorted((r for r in rows[sched] if r["group"] == group), key=lambda r: int(r["seed"]))
    assert [int(r["seed"]) for r in rec] == list(range(5))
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


def ordering_ci(schedule):
    """Read the paired interval from the archived 20,000-draw analysis."""
    text = (ROOT / "results" / f"{schedule}_report.txt").read_text(encoding="utf-8")
    match = re.search(r"^Early - Late .*?95% CI \[([+\-.0-9]+), ([+\-.0-9]+)\]", text, re.M)
    if not match:
        raise ValueError(f"Missing Early - Late CI for {schedule}")
    return tuple(map(float, match.groups()))


def add_panel_label(ax, text):
    ax.set_title(text, loc="left", pad=5)


def fig1(rows, shares):
    fig = plt.figure(figsize=(7.05, 2.02))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.2, 1.08], wspace=0.44)

    # (a) Non-overlapping windows, with a boundary at the step-4,850 switch.
    ax = fig.add_subplot(gs[0, 0])
    edges = np.arange(0, 9701, 194)
    for group in GROUPS:
        mean = 100 * shares[group][0].reshape(50, 194).mean(axis=1)
        ax.stairs(mean, edges, baseline=None, color=SCHED_COLORS[group],
                  linewidth=0.85 if group == "Shuffled" else 1.35,
                  linestyle="--" if group == "Late" else "-", zorder=3)
    ax.axvline(4850, color="#777777", lw=0.55, ls=(0, (2, 2)), zorder=1)
    ax.set_xlim(0, 9700)
    ax.set_ylim(7.2, 42.8)
    ax.set_xticks([0, 4850, 9700], ["0", "4,850", "9,700"])
    ax.set_yticks([12.5, 25, 37.5], ["12.5", "25", "37.5"])
    ax.set_xlabel("Gradient step")
    ax.set_ylabel("Labeled share (%)")
    add_panel_label(ax, "(a) Four batch schedules")
    for group, x, y in (("Early", 1850, 40), ("Late", 7500, 40),
                        ("Fixed25", 1730, 20.9), ("Shuffled", 7800, 29)):
        ax.text(x, y, group, color=SCHED_COLORS[group], ha="center", va="center",
                fontsize=7.5, weight="bold")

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
                ax.text(i + dx, v.mean() + v.std(ddof=1) + 0.12, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=6.7, color=LR_COLORS[sched])
            else:
                ax.text(i + dx, v.mean() - v.std(ddof=1) - 0.12, f"{v.mean():.2f}", ha="center", va="top", fontsize=6.7, color=LR_COLORS[sched])
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Fixed25", "Early", "Late", "Shuffled"], rotation=0)
    ax.set_yticks([79, 80, 81, 82])
    ax.set_ylim(78.12, 83.34)
    ax.set_xlim(-0.43, 3.43)
    ax.set_ylabel("LP-5k test accuracy (%)")
    ax.grid(axis="y", color="#DDDDDD", lw=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    add_panel_label(ax, "(b) Accuracy (mean ± SD)")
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
        fontsize=6.9,
    )

    # (c) Early-Late per seed and CI
    ax = fig.add_subplot(gs[0, 2])
    schedules = ("cosine", "constant")
    diffs = {s: values(rows, s, "Early") - values(rows, s, "Late") for s in schedules}
    # Use the exact same offsets for the dots and the lines joining paired seeds.
    jitter = np.array([-0.08, 0.08, 0.08, -0.08, 0.0])
    for seed, offset in enumerate(jitter):
        ax.plot([diffs[s][seed] for s in schedules], [1 + offset, offset],
                color="#B4B4B4", lw=0.55, zorder=1)
    for sched, y, side, marker in (("cosine", 1, 1, "o"), ("constant", 0, -1, "s")):
        ax.scatter(diffs[sched], y + jitter, s=15, marker=marker,
                   color=LR_COLORS[sched], zorder=3, linewidths=0.35, edgecolors="white")
        mean = diffs[sched].mean()
        lo, hi = ordering_ci(sched)
        ax.errorbar(mean, y + 0.26 * side, xerr=[[mean - lo], [hi - mean]], fmt="D",
                    ms=3.6, color="#111111", elinewidth=0.95, capsize=2.3,
                    capthick=0.8, zorder=5)
        ax.text(mean, y + 0.45 * side, f"+{mean:.2f} [{lo:.2f}, {hi:.2f}]",
                va="center", ha="center", fontsize=6.8)
    ax.axvline(0, color="#333333", lw=0.65, ls=(0, (2, 2)))
    ax.set_yticks([1.0, 0.0], ["Cosine", "Constant"])
    ax.set_ylim(-0.62, 1.62)
    ax.set_xlim(-0.12, 2.06)
    ax.set_xlabel("Early − Late (percentage points)")
    add_panel_label(ax, "(c) Ordering effect per seed")

    fig.savefig(OUT / "fig1_overview.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT / "fig1_overview.png", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def fig2(rows, shares):
    fig = plt.figure(figsize=(7.05, 1.86))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.12, 1.02], wspace=0.54)

    # (a) LR curves
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(9700)
    for sched in ("constant", "cosine"):
        lr = lr_curve(schedule=sched)
        ax.plot(x, lr, color=LR_COLORS[sched], lw=1.35)
        first = 100 * lr[:4850].sum() / lr.sum()
        ax.text(2520, 0.129 if sched == "cosine" else 0.061,
                f"{sched.title()}\n{first:.1f}%", color=LR_COLORS[sched],
                ha="center", va="center", fontsize=7.1)
    ax.axvspan(0, 4850, color="#F2F4F6", lw=0, zorder=0)
    ax.axvline(4850, color="#333333", lw=0.5, ls=(0, (2, 2)))
    ax.set_xlim(0, 9700)
    ax.set_ylim(0, 0.27)
    ax.set_xticks([0, 4850, 9700])
    ax.set_xticklabels(["0", "4,850", "9,700"])
    ax.set_yticks([0, 0.10, 0.20, 0.25])
    ax.set_xlabel("Gradient step")
    ax.set_ylabel("Learning rate")
    add_panel_label(ax, "(a) LR profiles")

    # (b) LR-weighted labeled share
    ax = fig.add_subplot(gs[0, 1])
    ypos = np.arange(len(GROUPS))[::-1]
    for sched, offset in (("cosine", 0.19), ("constant", -0.19)):
        lr = lr_curve(schedule=sched)
        vals = [100 * np.average(shares[g], axis=1, weights=lr).mean() for g in GROUPS]
        color = LR_COLORS[sched]
        ax.barh(ypos + offset, vals, height=0.35, color=color, label=sched.title(), zorder=2)
        for y, v in zip(ypos + offset, vals):
            ax.text(v - 1.1, y, f"{v:.2f}", ha="right", va="center",
                    fontsize=6.7, color="white", zorder=3)
    ax.set_yticks(ypos, GROUPS)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlim(0, 34)
    ax.set_ylim(-0.52, 4.05)
    ax.set_xlabel("LR-weighted labeled share (%)")
    add_panel_label(ax, "(b) Label exposure")
    ax.grid(axis="x", color="#DDDDDD", lw=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", frameon=False, ncol=2, handlelength=1.0,
              columnspacing=0.9, borderaxespad=0, fontsize=6.9)

    # (c) difference-in-differences by seed
    ax = fig.add_subplot(gs[0, 2])
    ddid = (values(rows, "constant", "Early") - values(rows, "constant", "Late")) - (
        values(rows, "cosine", "Early") - values(rows, "cosine", "Late")
    )
    ys = np.arange(4, -1, -1)
    for seed, y in enumerate(ys):
        ax.hlines(y, 0, ddid[seed], color="#777777", lw=0.55)
        ax.scatter(ddid[seed], y, s=15, color="#333333", zorder=3, linewidths=0)
    # Interval from the paired image/seed bootstrap in code/compare_lr.py.
    mean = ddid.mean()
    ax.errorbar(mean, -1.25, xerr=[[mean + 0.654], [0.834 - mean]], fmt="D", ms=3.3, color="#111111", capsize=2.0, elinewidth=0.9, capthick=0.7, zorder=4)
    ax.axvline(0, color="#333333", lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(list(ys) + [-1.25])
    ax.set_yticklabels(["s0", "s1", "s2", "s3", "s4", "mean"])
    ax.set_ylim(-1.85, 4.55)
    ax.set_xlim(-0.82, 1.05)
    ax.set_xlabel("Constant − cosine (points)")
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
    width = 0.39
    xpos = np.arange(4)
    for j, sched in enumerate(("cosine", "constant")):
        vals = [cdnv[sched][g] for g in GROUPS]
        offset = -width / 2 if j == 0 else width / 2
        ax.bar(xpos + offset, vals, width=width * 0.84, color=LR_COLORS[sched], edgecolor="white", linewidth=0.3, zorder=2)
        for x0, v in zip(xpos + offset, vals):
            ax.text(x0 + (-0.045 if j == 0 else 0.045), v + 0.035, f"{v:.3f}", ha="center", va="bottom", fontsize=6.25, color=LR_COLORS[sched])
    ax.set_xticks(xpos)
    ax.set_xticklabels(["Fixed25", "Early", "Late", "Shuffled"])
    ax.set_ylim(0, 2.44)
    ax.set_ylabel("Test CDNV (lower is tighter)")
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
        fontsize=6.9,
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
    ax.axvline(0, color="#333333", lw=0.65, ls=(0, (2, 2)))
    ax.set_yticks(np.arange(9, -1, -1))
    ax.set_yticklabels(CLASSES)
    ax.set_xlim(-2.0, 4.6)
    ax.set_ylim(-0.55, 10.58)
    ax.set_xlabel("Early − Late accuracy difference (points)")
    add_panel_label(ax, "(b) Accuracy difference by class")
    ax.legend(loc="upper right", frameon=False, ncol=2, handlelength=0.9, columnspacing=0.8, borderaxespad=0.20, fontsize=6.9)

    fig.savefig(OUT / "fig3_analysis.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT / "fig3_analysis.png", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def main():
    rows, preds, labels, shares = load_all()
    fig1(rows, shares)
    fig2(rows, shares)
    fig3(rows, preds, labels)
    print("wrote", *sorted(str(p) for p in OUT.glob("fig*.pdf")), sep="\n  ")


if __name__ == "__main__":
    main()
