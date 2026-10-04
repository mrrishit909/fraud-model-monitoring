"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_performance.png, 02_monitors.png, 03_alarms.png, 04_retraining.png, 05_labels.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
BREAK, VAL, DEPLOY, LAST = 43, (30, 34), 35, 49
TICKS = [30, 35, 40, 45, 49]
PERF = pd.read_csv(R / "performance.csv"); MON = pd.read_csv(R / "monitors.csv"); FD = pd.read_csv(R / "feature_drift.csv"); AL = pd.read_csv(R / "alarms.csv", keep_default_na=False)
RT = pd.read_csv(R / "retraining.csv"); ST = pd.read_csv(R / "steps.csv")
RF, LR = "random forest", "logistic regression"
COL = {RF: BLUE, LR: ORANGE}


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def marks(ax, label=True, val=True):
    """the break, and the steps the monitors were calibrated on"""
    ax.axvline(BREAK - 0.5, color=DIM, linestyle=":", linewidth=1.2)
    if val:
        ax.axvspan(VAL[0] - 0.5, VAL[1] + 0.5, color="#1a1a1a", linewidth=0)
    if label:
        top = ax.get_ylim()[1]; ax.text(BREAK - 0.3, top, " break", color=DIM, fontsize=9, va="top")


def perf(ax, metric="f1", models=(RF, LR), lw=2.0):
    for m in models:
        d = PERF[PERF["model"] == m]; ax.plot(d["step"], d[metric], color=COL[m], linewidth=lw, marker="o", markersize=4, label=m.capitalize())
    ax.set_xlim(VAL[0] - 0.5, LAST + 0.5); ax.set_xticks(TICKS); ax.set_xlabel("time step (about two weeks each)")


def performance(ax):
    ax.set_ylim(0, 1.05); perf(ax); marks(ax); ax.set_ylabel("F1 on the step's labelled transactions")
    ax.text(32, 0.02, "validation\nsteps", color=DIM, fontsize=8.5, ha="center"); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower left", bbox_to_anchor=(0.33, 0.0)); ax.set_title("A fraud model's F1, step by step")


def monitors(axes):
    ax = axes[0]
    for m in (RF, LR):
        d = MON[MON["model"] == m]; ax.plot(d["step"], d["score_psi"], color=COL[m], linewidth=2.0, marker="o", markersize=4, label=m.capitalize())
    ax.axhline(0.25, color=GREEN, linestyle="--", linewidth=1.2); ax.set_ylim(0, 1.0); ax.set_xlim(VAL[0] - 0.5, LAST + 0.5); ax.set_xticks(TICKS); ax.set_xlabel("time step"); ax.set_ylabel("population stability index of the score"); marks(ax)
    ax.text(35.2, 0.26, "0.25: the usual alarm", color=GREEN, fontsize=8.5, ha="left", va="bottom"); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.93)); ax.set_title("Is the score distribution moving?", fontsize=12)
    ax = axes[1]; ax.plot(FD["step"], FD["features_over_025"], color=GRAY, linewidth=2.0, marker="o", markersize=4); ax.set_xlim(VAL[0] - 0.5, LAST + 0.5); ax.set_xticks(TICKS); ax.set_ylim(0, None); ax.set_xlabel("time step"); ax.set_ylabel("features with an index above 0.25")
    vmax = FD[(FD["step"] >= VAL[0]) & (FD["step"] <= VAL[1])]["features_over_025"].max(); ax.axhline(vmax, color=GREEN, linestyle="--", linewidth=1.2); marks(ax)
    ax.text(LAST + 0.3, vmax + 0.6, "validation max", color=GREEN, fontsize=8.5, ha="right", va="bottom"); ax.set_title("How many of the 165 inputs are moving?", fontsize=12)


def alarms(ax):
    steps = list(range(DEPLOY, LAST + 1)); names = {"random forest: score PSI above 0.25": "Forest: score index > 0.25", "random forest: flag rate outside the validation range": "Forest: flag rate out of range", "random forest: F1 below half the validation mean": "Forest: F1 under half (needs labels)",
                                                          "logistic regression: score PSI above 0.25": "Logistic: score index > 0.25", "logistic regression: flag rate outside the validation range": "Logistic: flag rate out of range", "logistic regression: F1 below half the validation mean": "Logistic: F1 under half (needs labels)",
                                                          "more drifting features than any validation step": "Input drift: more features than ever"}
    for y, (_, r) in enumerate(AL.iterrows()):
        fired = {int(t) for col in ("steps_before", "steps_from_break") for t in str(r[col]).split() if t}
        for t in steps:
            hit = t in fired; ax.scatter(t, y, s=150, marker="s", color=(ORANGE if hit and t < BREAK else GREEN if hit else "#1d1d1d"), zorder=3, linewidths=0)
    ax.axvline(BREAK - 0.5, color=DIM, linestyle=":", linewidth=1.2); ax.set_yticks(range(len(AL))); ax.set_yticklabels([names[r] for r in AL["rule"]], fontsize=9.5); ax.invert_yaxis(); ax.set_xticks(steps); ax.set_xlim(DEPLOY - 0.7, LAST + 0.7); ax.set_ylim(len(AL) - 0.5, -0.7)
    ax.set_xlabel("time step"); ax.grid(visible=False); ax.text(BREAK - 0.3, -0.6, " break", color=DIM, fontsize=9, va="center")
    ax.scatter([], [], s=70, marker="s", color=ORANGE, label="alarm before the break (false)"); ax.scatter([], [], s=70, marker="s", color=GREEN, label="alarm from the break on"); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2)
    ax.set_title("Which alarm rang when", loc="left")


POL = [("never", "never retrained", GRAY), ("every step, all labelled so far", "all labels so far", GREEN), ("every step, labels two steps late", "labels two steps late", BLUE), ("every step, last ten steps only", "last ten steps only", ORANGE)]


def retraining(axes):
    ax = axes[0]
    for k, lab, c in POL:
        d = RT[RT["policy"] == k]; ax.plot(d["step"], d["f1"], color=c, linewidth=2.0, marker="o", markersize=4, label=lab)
    ax.set_ylim(0, 1.05); ax.set_xlim(DEPLOY - 0.5, LAST + 0.5); ax.set_xticks([35, 40, 43, 45, 49]); ax.axvline(BREAK - 0.5, color=DIM, linestyle=":", linewidth=1.2); ax.set_xlabel("time step"); ax.set_ylabel("F1"); ax.set_title("F1 of the forest by retraining policy", fontsize=12)
    ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    ax = axes[1]; x = np.arange(len(POL)); v = [RT[(RT["policy"] == k) & (RT["step"] >= BREAK)]["f1"].mean() for k, _, _ in POL]
    ax.bar(x, v, color=[c for _, _, c in POL], width=0.65)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 0.006, f"{vi:.2f}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["never", "all\nlabels", "two steps\nlate", "last\nten"], fontsize=9.5); ax.set_ylim(0, 0.3); ax.set_ylabel("mean F1, steps 43 to 49"); ax.grid(axis="x", visible=False); ax.set_title("What retraining bought, on average", fontsize=12)


def labels(axes):
    ax = axes[0]; ax.bar(ST["step"], 100 * ST["labelled_share"], color=BLUE, width=0.75); ax.set_ylim(0, 50); ax.set_xticks([1, 10, 20, 30, 40, 49]); ax.set_xlabel("time step"); ax.set_ylabel("% of transactions with a label"); ax.axvline(BREAK - 0.5, color=DIM, linestyle=":", linewidth=1.2); ax.grid(axis="x", visible=False)
    ax.set_title("Most transactions have no label", fontsize=12)
    ax = axes[1]; d = ST[ST["step"] >= DEPLOY]; ax.bar(d["step"], d["illicit"], color=[ORANGE if t >= BREAK else BLUE for t in d["step"]], width=0.75)
    for t, v in zip(d["step"], d["illicit"]):
        ax.text(t, v + 4, str(int(v)), ha="center", fontsize=8, color=INK)
    ax.set_xlim(DEPLOY - 0.7, LAST + 0.7); ax.set_xticks([35, 40, 43, 45, 49]); ax.set_xlabel("time step"); ax.set_ylabel("labelled illicit"); ax.set_ylim(0, None); ax.axvline(BREAK - 0.5, color=DIM, linestyle=":", linewidth=1.2); ax.grid(axis="x", visible=False)
    ax.set_title("Labelled illicit transactions in each step", fontsize=12)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14, 8)); g = fig.add_gridspec(1, 2, width_ratios=[1.3, 1]); a = fig.add_subplot(g[0]); b = fig.add_subplot(g[1])
    performance(a); a.set_title("F1 of the two models, step by step", fontsize=14)
    d = MON[MON["model"] == RF]; b.plot(d["step"], d["score_psi"], color=BLUE, linewidth=2.2, marker="o", markersize=4); b.axhline(0.25, color=GREEN, linestyle="--", linewidth=1.2); b.set_ylim(0, 0.5); b.set_xlim(VAL[0] - 0.5, LAST + 0.5); b.set_xticks(TICKS); marks(b); b.set_xlabel("time step"); b.set_ylabel("population stability index of the score")
    b.text(LAST + 0.3, 0.26, "0.25: the usual alarm", color=GREEN, fontsize=9, ha="right", va="bottom"); b.set_title("The forest's score monitor", fontsize=14)
    fig.suptitle("A random forest's F1 on fraud fell from 0.88 to 0.04, and its score monitor never rang", x=0.01, ha="left", fontsize=20, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.8)); performance(ax); save(fig, "01_performance.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); monitors(axes); save(fig, "02_monitors.png")
    fig, ax = plt.subplots(figsize=(10, 4.4)); alarms(ax); save(fig, "03_alarms.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.35, 1]}); retraining(axes); save(fig, "04_retraining.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6)); labels(axes); save(fig, "05_labels.png")


if __name__ == "__main__":
    main()
