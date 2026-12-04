"""Figures for the reports. Colours: AI = slot 1 blue, LBPH = slot 2 orange;
outcome stacks use the reserved status colours, always with a legend."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AI_C, LB_C = "#257de0", "#f47230"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
STATUS = {"correct_accept": ("#0aac23", "Checked in automatically (correct)"),
          "review": ("#fbb315", "Sent to professor review"),
          "false_reject": ("#f18a59", "Rejected (false reject)"),
          "no_face": ("#b5b5b5", "No usable face detected"),
          "wrong_person_accept": ("#dc3c3d", "Accepted as WRONG person")}
STRANGER = {"correct_reject": ("#0aac23", "Rejected (correct)"),
            "stranger_review": ("#fbb315", "Sent to professor review"),
            "no_face": ("#b5b5b5", "No usable face detected"),
            "stranger_accept": ("#dc3c3d", "Accepted as a student (false accept)")}


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=13, color=TXT, fontweight="bold", pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TXT2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def scores_fig(out: Path):
    cal = json.load(open(out / "calibration_scores.json"))
    th = json.load(open(out / "thresholds.json"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=160)
    for ax, (key, title, acc, rev, rng) in zip(axes, [
            ("ai", "AI: cosine similarity (higher = same person)", th["ai_accept"], th["ai_review"], None),
            ("lbph", "Baseline LBPH: distance (lower = same person)", th["lbph_accept"], th["lbph_review"], None)]):
        g, i = np.array(cal[f"{key}_genuine"]), np.array(cal[f"{key}_impostor"])
        lo, hi = min(g.min(), i.min()), max(g.max(), i.max())
        bins = np.linspace(lo, hi, 30)
        ax.hist(i, bins=bins, color="#9c9c9c", alpha=0.75, label=f"Different person (n={len(i)})",
                edgecolor="white", linewidth=1)
        ax.hist(g, bins=bins, color=AI_C if key == "ai" else LB_C, alpha=0.85,
                label=f"Same person (n={len(g)})", edgecolor="white", linewidth=1)
        ax.axvline(acc, color=TXT, lw=2)
        ax.axvline(rev, color=TXT, lw=2, ls="--")
        ax.text(acc, ax.get_ylim()[1] * 0.55, " accept", color=TXT, fontsize=9, va="top")
        ax.text(rev, ax.get_ylim()[1] * 0.45, " review", color=TXT, fontsize=9, va="top")
        style(ax, title)
        ax.legend(frameon=False, fontsize=9, loc="best")
    fig.text(0.01, 0.01, "Calibration data: enrollment session only. Solid = accept threshold, dashed = review threshold.",
             color=TXT2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "figures" / "score_distributions.png")
    plt.close(fig)


def outcome_fig(out: Path):
    rows = list(csv.DictReader(open(out / "predictions.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), dpi=160)
    for ax, (enrolled, cats, title) in zip(axes, [
            ("True", STATUS, "Enrolled students' test photos"),
            ("False", STRANGER, "Strangers (never enrolled)")]):
        y = 0
        for meth in ("AI", "LBPH"):
            mr = [r for r in rows if r["method"] == meth and r["enrolled"] == enrolled]
            n = len(mr) or 1
            left = 0.0
            for k, (c, lab) in cats.items():
                v = sum(r["outcome"] == k for r in mr) / n * 100
                if v > 0:
                    ax.barh(y, v, left=left, color=c, height=0.55, edgecolor="white", linewidth=2,
                            label=lab if meth == "AI" else None)
                    if v >= 7:
                        ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=9, color=TXT)
                    left += v
            y += 1
        ax.set_yticks([0, 1], ["AI", "LBPH"])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of attempts", color=TXT2)
        style(ax, title)
        ax.xaxis.grid(True, color=GRID); ax.yaxis.grid(False)
        h, l = ax.get_legend_handles_labels()
        # legend entries in category order, including ones only LBPH had
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in cats.values()],
                  labels=[lab for _, lab in cats.values()], frameon=False, fontsize=8,
                  loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "figures" / "outcomes.png", bbox_inches="tight")
    plt.close(fig)


def grouped_bars(out: Path, data: dict, cats: list[str], labels: list[str], title: str, fname: str, key="rank1"):
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=160)
    x = np.arange(len(cats))
    w = 0.36
    for off, meth, c in ((-w / 2 - 0.01, "AI", AI_C), (w / 2 + 0.01, "LBPH", LB_C)):
        vals = [data[meth].get(k, {}).get(key, np.nan) * 100 for k in cats]
        ax.bar(x + off, vals, width=w, color=c, label=meth)
        for xi, v in zip(x + off, vals):
            if not np.isnan(v):
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=TXT2)
    ns = [data["AI"].get(k, {}).get("n", 0) for k in cats]
    ax.set_xticks(x, [f"{lab}\n(n={n})" for lab, n in zip(labels, ns)])
    ax.set_ylim(0, 110)
    ax.set_ylabel("% correct identity (rank-1)", color=TXT2)
    style(ax, title)
    ax.legend(frameon=False, fontsize=10, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "figures" / fname)
    plt.close(fig)


def main(out: Path | str):
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    m = json.load(open(out / "metrics.json"))
    scores_fig(out)
    outcome_fig(out)
    conds = [c for c in ["normal", "dim", "angle", "acc", "far", "other"] if c in m["AI"]["by_condition"]]
    names = {"normal": "Normal", "dim": "Dim light", "angle": "~30° angle", "acc": "Glasses/hat",
             "far": "~2 m away", "other": "Other"}
    grouped_bars(out, {k: m[k]["by_condition"] for k in ("AI", "LBPH")}, conds, [names[c] for c in conds],
                 "Accuracy by photo condition (test session)", "by_condition.png")
    kinds = [k for k in ["clean", "dark", "blur", "noise", "mask"] if k in m["robustness"]["AI"]]
    knames = {"clean": "Original", "dark": "Darkened", "blur": "Blurred", "noise": "Noisy", "mask": "Lower face covered"}
    grouped_bars(out, m["robustness"], kinds, [knames[k] for k in kinds],
                 "Robustness: same 'normal' photos with synthetic corruption", "robustness.png")
    print("figures written to", out / "figures")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results")
