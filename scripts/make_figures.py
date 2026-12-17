#!/usr/bin/env python
"""Draw the report figures from the tables in experiments/. Reads no images and no model outputs.

  python scripts/make_figures.py --out ../report_materials/figures

Each figure is saved as PDF (for LaTeX) and PNG (for a quick look). Widths match the NeurIPS text
width (5.5 in). Colours: one blue for "ours", a lighter blue for the earlier version, orange for the
thing a figure warns about, gray for context.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default=os.path.join(os.path.dirname(__file__), "..", "experiments"))
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
E = a.exp

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_LT, ORANGE, AQUA, GRAY = "#257de0", "#84b9f3", "#f47230", "#00b894", "#9c9c9c"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})
W = 5.5
METRICS = ["super_acc", "seen_super_acc", "unseen_super_acc", "sub_acc", "seen_sub_acc", "unseen_sub_acc"]
NAMES = ["Superclass", "Seen superclass", "Unseen superclass", "Subclass", "Seen subclass", "Unseen subclass"]
CSVCOL = ["super_acc", "super_acc_seen", "super_acc_unseen", "sub_acc", "sub_acc_seen", "sub_acc_unseen"]


def clean(ax, grid="x"):
    for s in ("top", "right", "left" if grid == "x" else "top"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(os.path.join(a.out, name + ".pdf"))
    fig.savefig(os.path.join(a.out, name + ".png"), dpi=220)
    plt.close(fig)
    print("wrote", name)


def dot(ax, x, y, color, z=3):
    ax.scatter([x], [y], s=34, color=color, edgecolor="white", linewidth=1.2, zorder=z)


lb1 = json.load(open(os.path.join(E, "v1", "leaderboard.json")))
lb2 = json.load(open(os.path.join(E, "v2_dfn", "leaderboard.json")))
lb3 = json.load(open(os.path.join(E, "v3", "leaderboard.json")))
lb4 = json.load(open(os.path.join(E, "v4", "leaderboard.json")))
base = lb2["handout_baseline_clip_b32"]

# ---------------------------------------------------------------- leaderboard: baseline -> v1 -> v2-dfn
fig, ax = plt.subplots(figsize=(W, 2.3))
ys = np.arange(len(METRICS))[::-1]
for y, m in zip(ys, METRICS):
    b, v1, v2 = base[m], lb1["leaderboard"][m], lb2["leaderboard"][m]
    ax.plot([b, v2], [y, y], color=AXIS, linewidth=1.2, zorder=1)
    dot(ax, b, y, GRAY); dot(ax, v1, y, BLUE_LT); dot(ax, v2, y, BLUE, 4)
    ax.text(102, y, f"{v2:.2f}", va="center", ha="left", fontsize=8)
ax.set_yticks(ys); ax.set_yticklabels(NAMES)
ax.set_xlim(-2, 100); ax.set_ylim(-0.6, len(METRICS) - 0.4)
ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Leaderboard accuracy (%)")
clean(ax)
for lab, c in (("CLIP B/32 baseline (handout)", GRAY), ("v1: SigLIP 2 B/16", BLUE_LT), ("v2: DFN ViT-H/14", BLUE)):
    ax.scatter([], [], s=34, color=c, edgecolor="white", linewidth=1.2, label=lab)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.17), ncol=3, handletextpad=0.2, columnspacing=1.4)
ax.text(102, len(METRICS) - 0.35, "v2", va="bottom", ha="left", fontsize=7, color=INK2)
save(fig, "leaderboard_baseline_v1_v2")

# ---------------------------------------------------------------- ablation ladder
lad = pd.read_csv(os.path.join(E, "v2", "ablation_ladder.csv"))
lad["key"] = lad["row"].str.split("_").str[0]
lad = lad.set_index("key")
path = ["A0", "A1", "A2", "A4", "A5", "A6"]
step = {"A0": "v1 as\nsubmitted", "A1": "Tiny ImageNet\noutliers", "A2": "DFN ViT-H\nencoder", "A4": "+ DINOv2\nencoder",
        "A5": "all-animal\nvocabulary", "A6": "class-balanced\nheads", "A3": "DINOv2\nalone"}
series = [("super_acc", "Superclass", BLUE), ("sub_acc_seen", "Seen subclass", ORANGE), ("sub_acc_unseen", "Unseen subclass", AQUA)]
fig, ax = plt.subplots(figsize=(W, 2.5))
xs = np.arange(len(path)); x3 = len(path) + 0.5
for col, lab, c in series:
    v = [100 * lad.loc[k, col] for k in path]
    ax.plot(xs, v, color=c, linewidth=1.6, zorder=2, label=lab)
    ax.scatter(xs, v, s=26, color=c, edgecolor="white", linewidth=1.1, zorder=3)
    ax.scatter([x3], [100 * lad.loc["A3", col]], s=26, color=c, edgecolor="white", linewidth=1.1, zorder=3)
ax.axvline(len(path) - 0.25, color=AXIS, linewidth=0.6)
ax.set_xticks(list(xs) + [x3]); ax.set_xticklabels([f"{k}\n{step[k]}" for k in path] + [f"A3\n{step['A3']}"], fontsize=6.6)
ax.set_ylim(80, 100.8); ax.set_yticks([80, 85, 90, 95, 100]); ax.set_ylabel("Validation accuracy (%)")
ax.set_xlim(-0.4, x3 + 0.5)
clean(ax, "y")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.4, columnspacing=1.4)
ax.annotate("second encoder:\nseen up, unseen down", xy=(3, 100 * lad.loc["A4", "sub_acc_unseen"]), xytext=(3.25, 81.2),
            fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.6))
save(fig, "ablation_ladder")

# ---------------------------------------------------------------- evidence trade-off (two-encoder model)
ev = pd.read_csv(os.path.join(E, "v2", "ablation_evidence.csv"))
ev["name"] = ev["method"].str.replace("evidence=", "", regex=False)
pretty = {"conf": "confidence", "dist": "DFN distance", "conf+dist": "confidence +\nDFN distance", "dist2": "DINOv2 distance",
          "conf+dist+dist2": "confidence +\nboth distances", "text": "text", "all": "all evidence",
          "conf+dist+text": "confidence + DFN distance + text"}
fig, ax = plt.subplots(figsize=(3.6, 3.0))
sx = np.linspace(72, 100, 50)
for tot in (80, 85, 90, 95):
    ax.plot(sx, (tot - 0.2125 * sx) / 0.7875, color=GRID, linewidth=0.8, zorder=1)
    yy = (tot - 0.2125 * 99.2) / 0.7875
    if 71 < yy < 99:
        ax.text(99.3, yy + 0.15, f"{tot}", fontsize=6.5, color=INK2, ha="right", va="bottom")
ax.text(99.3, 98.6, "overall subclass accuracy (%)", fontsize=6.5, color=INK2, ha="right", va="top")
off = {"conf": (-0.6, 1.0), "dist": (-0.6, -1.0), "conf+dist": (0.7, 0.3), "dist2": (-0.6, 0.0), "conf+dist+dist2": (-0.6, -0.4),
       "text": (0.6, 0.6), "all": (-0.6, 0.9)}
for _, r in ev.iterrows():
    has2 = "dist2" in r["name"] or r["name"] == "all"
    x, y = 100 * r["sub_acc_seen"], 100 * r["sub_acc_unseen"]
    ax.scatter([x], [y], s=34, color=ORANGE if has2 else BLUE, edgecolor="white", linewidth=1.2, zorder=3)
    dx, dy = off[r["name"]]
    ax.text(x + dx, y + dy, pretty[r["name"]], fontsize=6.8, ha="left" if dx > 0 else "right", va="center", linespacing=0.95)
ax.scatter([], [], s=34, color=BLUE, edgecolor="white", label="without DINOv2 distance")
ax.scatter([], [], s=34, color=ORANGE, edgecolor="white", label="with DINOv2 distance")
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.2)
ax.set_xlim(72, 100); ax.set_ylim(71, 99)
ax.set_xlabel("Seen-subclass accuracy (%)"); ax.set_ylabel("Unseen-subclass accuracy (%)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
save(fig, "evidence_tradeoff")

# ---------------------------------------------------------------- gate shift: training -> deployment
gs = pd.read_csv(os.path.join(E, "v2", "gate_shift_decisions.csv"))
order = ["conf", "dist", "conf+dist", "conf+dist+text", "dist2", "conf+dist+dist2", "all"]
gs = gs.set_index("evidence").loc[order]
fig, ax = plt.subplots(figsize=(W, 2.3))
ys = np.arange(len(order))[::-1]
for y, (k, r) in zip(ys, gs.iterrows()):
    has2 = "dist2" in k or k == "all"
    t, d = 100 * r["novel_caught_training"], 100 * r["novel_caught_deployed"]
    ax.plot([d, t], [y, y], color=AXIS, linewidth=1.2, zorder=1)
    dot(ax, t, y, GRAY); dot(ax, d, y, ORANGE if has2 else BLUE, 4)
    ax.text(d - 1.2, y, f"{d - t:+.0f}", va="center", ha="right", fontsize=7.5)
ax.set_yticks(ys); ax.set_yticklabels([pretty[k].replace("\n", " ") for k in order])
ax.set_xlim(50, 100); ax.set_xlabel("Novel subclasses caught (%)")
ax.set_ylim(-0.6, len(order) - 0.4)
clean(ax)
ax.scatter([], [], s=34, color=GRAY, edgecolor="white", label="when the gate is trained")
ax.scatter([], [], s=34, color=BLUE, edgecolor="white", label="when deployed, no DINOv2 distance")
ax.scatter([], [], s=34, color=ORANGE, edgecolor="white", label="when deployed, with DINOv2 distance")
ax.legend(loc="lower left", bbox_to_anchor=(-0.3, 1.0), ncol=3, handletextpad=0.2, columnspacing=1.2)
save(fig, "gate_shift")

# ---------------------------------------------------------------- drift shrinks as fold models approach the deployed model
dpath = os.path.join(E, "v3", "drift_vs_fold_size.csv")
if os.path.exists(dpath):
    dv = pd.read_csv(dpath)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15))
    share = [100 * (1 - 1 / n) for n in dv["inner_folds"]]
    known = list(range(len(dv)))                      # evenly spaced; the share is printed in the tick label
    ax = axes[0]
    for col, lab, c in (("novel_shift_maha", "Mahalanobis", ORANGE), ("novel_shift_knn", "kNN distance", BLUE), ("novel_shift_text", "text score", AQUA)):
        v = -100 * dv[col]
        ax.plot(known, v, color=c, linewidth=1.6, label=lab)
        ax.scatter(known, v, s=26, color=c, edgecolor="white", linewidth=1.1, zorder=3)
    ax.set_title("How far novel images drift toward \"seen\"", fontsize=7.5)
    ax.set_ylabel("Drift (% of novel-seen gap)"); ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper right", handlelength=1.3)
    ax = axes[1]
    e = "conf+dist+text"
    ax.plot(known, 100 * dv[f"caught_trained[{e}]"], color=GRAY, linewidth=1.6, label="when the gate is trained")
    ax.scatter(known, 100 * dv[f"caught_trained[{e}]"], s=26, color=GRAY, edgecolor="white", linewidth=1.1, zorder=3)
    ax.plot(known, 100 * dv[f"caught_deployed[{e}]"], color=BLUE, linewidth=1.6, label="when deployed")
    ax.scatter(known, 100 * dv[f"caught_deployed[{e}]"], s=26, color=BLUE, edgecolor="white", linewidth=1.1, zorder=3)
    ax.set_title("Novel subclasses caught", fontsize=7.5)
    ax.set_ylabel("Caught (%)"); ax.set_ylim(80, 100); ax.set_yticks([80, 85, 90, 95, 100])
    ax.legend(loc="lower right", handlelength=1.3)
    for ax in axes:
        ax.set_xticks(known); ax.set_xticklabels([f"{n} folds\n{k:.0f}%" for k, n in zip(share, dv["inner_folds"])], fontsize=6.8)
        ax.set_xlim(-0.3, len(dv) - 0.7)
        clean(ax, "y")
    fig.supxlabel("Folds used to train the gates, and the share of subclasses each fold model knows", fontsize=8, color=INK2, y=-0.09)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "drift_vs_fold_size")

# ---------------------------------------------------------------- steps from v2 to v3, one dot per seed
spath = os.path.join(E, "v3", "seeds.csv")
if os.path.exists(spath):
    sd = pd.read_csv(spath)
    rows = [  # label, start of the method name in seeds.csv, colour
        ("v2 with two encoders\n(3 folds, all scores)", "v2 two encoders", ORANGE),
        ("v2 as submitted\n(3 folds)", "v2 as submitted", BLUE_LT),
        ("without Mahalanobis\n(in both kinds of gate)", "drop Mahalanobis", BLUE_LT),
        ("and gates trained\non 10 folds", "10 folds", BLUE_LT),
        ("DINOv2 added to the heads\n= v3", "v3: ", BLUE),
        ("v4: 10 folds, superclass\ngate kept as in v2", "v4: ", AQUA),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    ys = np.arange(len(rows))[::-1]
    for ax, col, title in ((axes[0], "sub_acc", "Subclass accuracy (%)"), (axes[1], "super_acc", "Superclass accuracy (%)")):
        allv = []
        for y, (lab, key, c) in zip(ys, rows):
            v = 100 * sd.loc[sd["method"].str.startswith(key), col].to_numpy()
            allv.extend(v)
            ax.scatter(v, np.full(len(v), y), s=13, color=c, alpha=0.45, linewidth=0, zorder=2)
            ax.scatter([v.mean()], [y], s=46, color=c, edgecolor="white", linewidth=1.3, zorder=3)
            ax.annotate(f"{v.mean():.1f}", (v.mean(), y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color=INK)
        lo, hi = min(allv), max(allv)
        pad = 0.12 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(title, fontsize=7.5)
        ax.set_ylim(-0.6, len(rows) - 0.3)
        clean(ax, "x")
    axes[0].set_yticks(ys); axes[0].set_yticklabels([r[0] for r in rows], fontsize=7.2, color=INK)
    fig.supxlabel(f"Validation, {sd['seed'].nunique()} seeds: small dots are seeds, large dots and numbers are means", fontsize=7.5, color=INK2, y=-0.06)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "v2_to_v3_steps")

# ---------------------------------------------------------------- validation vs leaderboard, all four submissions
fig, axes = plt.subplots(2, 2, figsize=(W, 4.0), sharey=True, sharex=True)
panels = ((lb1, "v1 (validated with CIFAR-100 outliers)"), (lb2, "v2 (validated with Tiny ImageNet outliers)"),
          (lb3, "v3"), (lb4, "v4"))
for ax, (lb, title) in zip(axes.flat, panels):
    ys = np.arange(len(METRICS))[::-1]
    for y, m in zip(ys, METRICS):
        v, t = lb["local_validation_at_submission"][m], lb["leaderboard"][m]
        ax.plot([v, t], [y, y], color=AXIS, linewidth=1.2, zorder=1)
        dot(ax, v, y, GRAY); dot(ax, t, y, BLUE, 4)
        ax.text(max(v, t) + 0.8, y, f"{t - v:+.1f}", va="center", ha="left", fontsize=7.5)
    ax.set_title(title, fontsize=7.5)
    ax.set_xlim(75, 104); ax.set_xticks([75, 80, 85, 90, 95, 100]); ax.set_ylim(-0.6, len(METRICS) - 0.4)
    clean(ax)
for ax in axes[1]:
    ax.set_xlabel("Accuracy (%)")
for ax in axes[:, 0]:
    ax.set_yticks(ys); ax.set_yticklabels(NAMES)
axes[0, 0].scatter([], [], s=34, color=GRAY, edgecolor="white", label="validation (seed 0)")
axes[0, 0].scatter([], [], s=34, color=BLUE, edgecolor="white", label="leaderboard")
axes[0, 0].legend(loc="lower left", bbox_to_anchor=(-0.55, 1.1), ncol=2, handletextpad=0.2, columnspacing=1.2)
fig.subplots_adjust(wspace=0.12, hspace=0.35)
save(fig, "validation_vs_leaderboard")

# ---------------------------------------------------------------- error counts on the test set
N = 11180
n_far = round(0.2832 * N); n_ss = N - n_far; n_seen = round(0.2127 * N); n_nov = N - n_seen
kinds = [("Novel superclass called bird/dog/reptile", "unseen_super_acc", n_far),
         ("Seen superclass wrong", "seen_super_acc", n_ss),
         ("Seen subclass wrong", "seen_sub_acc", n_seen),
         ("Novel subclass wrong", "unseen_sub_acc", n_nov)]
fig, ax = plt.subplots(figsize=(W, 2.0))
ys = np.arange(len(kinds))[::-1].astype(float)
h = 0.3
for y, (lab, m, n) in zip(ys, kinds):
    e1 = (1 - lb1["leaderboard"][m] / 100) * n; e2 = (1 - lb2["leaderboard"][m] / 100) * n
    ax.barh(y + h / 2 + 0.02, e1, height=h, color=BLUE_LT); ax.barh(y - h / 2 - 0.02, e2, height=h, color=BLUE)
    ax.text(e1 + 8, y + h / 2 + 0.02, f"{e1:.0f}", va="center", fontsize=7.5)
    ax.text(e2 + 8, y - h / 2 - 0.02, f"{e2:.0f}", va="center", fontsize=7.5)
ax.set_yticks(ys); ax.set_yticklabels([k[0] for k in kinds])
ax.set_xlim(0, 600); ax.set_xlabel(f"Misclassified test images (of {N:,}), computed from the leaderboard accuracies")
clean(ax)
ax.barh([np.nan], [0], color=BLUE_LT, label="v1"); ax.barh([np.nan], [0], color=BLUE, label="v2")
ax.legend(loc="lower right", handlelength=1.0)
save(fig, "test_errors_v1_v2")

# ---------------------------------------------------------------- error counts on the test set, v2 / v3 / v4
fig, ax = plt.subplots(figsize=(W, 2.3))
ys = np.arange(len(kinds))[::-1].astype(float)
h = 0.24
for y, (lab, m, n) in zip(ys, kinds):
    for j, (lb, c) in enumerate(((lb2, BLUE), (lb3, ORANGE), (lb4, AQUA))):
        e = (1 - lb["leaderboard"][m] / 100) * n
        yy = y + h - j * h
        ax.barh(yy, e, height=h * 0.9, color=c)
        ax.text(e + 6, yy, f"{e:.0f}", va="center", fontsize=7)
ax.set_yticks(ys); ax.set_yticklabels([k[0] for k in kinds])
ax.set_xlim(0, 470); ax.set_xlabel(f"Misclassified test images (of {N:,}), computed from the leaderboard accuracies")
clean(ax)
for lab, c in (("v2", BLUE), ("v3", ORANGE), ("v4", AQUA)):
    ax.barh([np.nan], [0], color=c, label=lab)
ax.legend(loc="upper right", handlelength=1.0)
save(fig, "test_errors_v2_v3_v4")

# ---------------------------------------------------------------- test mixture
fig, ax = plt.subplots(figsize=(W, 0.95))
parts = [("Seen subclass", 21.3, BLUE), ("Novel subclass of a seen superclass", 50.5, ORANGE), ("Novel superclass", 28.3, AQUA)]
left = 0
for lab, v, c in parts:
    ax.add_patch(FancyBboxPatch((left + 0.2, 0.1), v - 0.4, 0.8, boxstyle="round,pad=0,rounding_size=0.6", color=c, linewidth=0, mutation_aspect=0.05))
    ax.text(left + 1.4, 0.5, f"{v:.1f}%", color="white", va="center", ha="left", fontsize=8, fontweight="bold")
    ax.scatter([], [], marker="s", s=30, color=c, label=lab)
    left += v
ax.set_xlim(0, 100.1); ax.set_ylim(0, 1); ax.axis("off")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=3, handletextpad=0.2, columnspacing=1.5)
save(fig, "test_mixture")

# ---------------------------------------------------------------- model overview (draft)
# Coordinates are in a 880 x 430 box; one unit is 0.45 pt wide at the 5.5 in text width.
fig, ax = plt.subplots(figsize=(W, 3.4))
ax.set_xlim(0, 880); ax.set_ylim(430, 0); ax.axis("off")
NOV_FILL, NOV_EDGE = "#dcebfd", BLUE
FS = 5.8


def box(x, y, w, h, lines, novel=False, strong=False):
    fc, ec, tc = ("white", INK, INK)
    if novel:
        fc, ec = NOV_FILL, NOV_EDGE
    if strong:
        fc, ec, tc = BLUE, BLUE, "white"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", facecolor=fc, edgecolor=ec, linewidth=0.8))
    n = len(lines)
    for i, (t, bold) in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (i - (n - 1) / 2) * 17, t, ha="center", va="center", fontsize=FS,
                fontweight="bold" if bold else "normal", color=tc)


def seg(pts, novel=False, arrow=True):
    c = NOV_EDGE if novel else INK
    xs_, ys_ = zip(*pts)
    ax.plot(xs_, ys_, color=c, linewidth=0.8, solid_capstyle="butt")
    if arrow:
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=c, linewidth=0.8, mutation_scale=7, shrinkA=0, shrinkB=0))


XA, WA, XT, XB, WB, XM, XC, WC, XBUS, XD, WD = 6, 190, 214, 236, 160, 414, 440, 196, 656, 680, 194
H = 40                                             # leaf height
tops = {"novel": 30, "bird": (88, 134), "dog": (196, 242), "reptile": (304, 350)}
for x, t in ((XA + WA / 2, "INPUT AND ENCODER"), (XB + WB / 2, "SUPERCLASS OUTPUT (4-WAY)"), (XC + WC / 2, "SUBCLASS LEAVES"),
             (XD + WD / 2, "SUBCLASS OUTPUT (87 + 1)")):
    ax.text(x, 10, t, ha="center", va="center", fontsize=5.2, color=INK2)
box(XA, 96, WA, 44, [("64x64 image", True), ("upsampled, mirrored", False)])
seg([(XA + WA / 2, 140), (XA + WA / 2, 186)])
box(XA, 186, WA, 66, [("Frozen DFN ViT-H/14", True), (r"linear heads $p$, $q$", False), (r"novelty gates $g_0$, $g_s$", False)])
mid = {"novel": tops["novel"] + H / 2}
for nm in ("bird", "dog", "reptile"):
    mid[nm] = (tops[nm][0] + tops[nm][1] + H) / 2
seg([(XA + WA, 219), (XT, 219)], arrow=False)
seg([(XT, mid["novel"]), (XT, mid["reptile"])], arrow=False)
seg([(XT, mid["novel"]), (XB, mid["novel"])], novel=True)
box(XB, mid["novel"] - H / 2, WB, H, [("novel", True), (r"$g_0$", False)], novel=True)
seg([(XB + WB, mid["novel"]), (XC, mid["novel"])], novel=True)
box(XC, tops["novel"], WC, H, [("novel superclass", True), (r"$\times\,1$", False)], novel=True)
for nm in ("bird", "dog", "reptile"):
    ya, yb = tops[nm][0] + H / 2, tops[nm][1] + H / 2
    seg([(XT, mid[nm]), (XB, mid[nm])])
    box(XB, mid[nm] - H / 2, WB, H, [(nm, True), (rf"$(1-g_0)\,p(\mathrm{{{nm}}})$", False)])
    seg([(XB + WB, mid[nm]), (XM, mid[nm])], arrow=False)
    seg([(XM, ya), (XM, yb)], arrow=False)
    seg([(XM, ya), (XC, ya)], novel=True)
    seg([(XM, yb), (XC, yb)])
    box(XC, tops[nm][0], WC, H, [(f"novel {nm}", True), (rf"$\times\,g_{{\mathrm{{{nm}}}}}$", False)], novel=True)
    box(XC, tops[nm][1], WC, H, [(rf"{nm} subclass $k$", True), (rf"$\times\,(1-g_{{\mathrm{{{nm}}}}})\,q(k)$", False)])
ys_nov = [tops["novel"] + H / 2] + [tops[nm][0] + H / 2 for nm in ("bird", "dog", "reptile")]
for y in ys_nov:
    seg([(XC + WC, y), (XBUS, y)], novel=True, arrow=False)
seg([(XBUS, ys_nov[0]), (XBUS, ys_nov[-1])], novel=True, arrow=False)
yo = (ys_nov[0] + ys_nov[-1]) / 2
seg([(XBUS, yo), (XD, yo)], novel=True)
box(XD, yo - 24, WD, 48, [("P(subclass = novel)", True), ("sum of the shaded leaves", False)], strong=True)
save(fig, "model_overview_draft")
