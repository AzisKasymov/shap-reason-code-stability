"""Figures for Chapter 4 (static PDF for LaTeX)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

OUT = "output/Figures_slides"
os.makedirs(OUT, exist_ok=True)
C = {"lr": "#257de0", "lgb": "#f47230"}          # categorical slots 1 and 2
NAME = {"lr": "Logistic regression", "lgb": "LightGBM"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "Palatino", "DejaVu Serif"],
                     "font.size": 12.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight"})
R = "results"
have = lambda t: os.path.exists(f"{R}/stab_{t}.json")


def nice(f):
    return f.replace("_", " ")


# ---------- Fig A: distribution of per-applicant reason-code stability
def fig_jaccard():
    tags = [t for t in ("homecredit_full", "german_full") if have(t)]
    fig, axes = plt.subplots(1, len(tags), figsize=(7.4, 3.3), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tags):
        z = np.load(f"{R}/stab_{t}.npz")
        bins = np.linspace(0, 1, 26)
        for m in ("lr", "lgb"):
            v = z[f"{m}_jl"]
            ax.hist(v, bins=bins, histtype="step", linewidth=2, color=C[m], label=f"{NAME[m]} (mean {v.mean():.2f})")
        ax.set_title("Home Credit" if t.startswith("home") else "South German Credit", fontsize=12, color=INK)
        ax.set_xlabel("Reason-code stability $S_i$")
        ax.set_ylabel("Applicants")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.45)
        ax.legend(fontsize=9.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_jaccard_hist.pdf")


# ---------- Fig B: global rank variability (top features of each model)
def fig_ranks(tag, k=10, fname="fig_rank_ranges_hc.pdf"):
    s = json.load(open(f"{R}/stab_{tag}.json"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0), sharex=True)
    for ax, m in zip(axes, ("lr", "lgb")):
        tab = s["models"][m]["global_table"][:k]
        ys = np.arange(len(tab))[::-1]
        for y, r in zip(ys, tab):
            ax.plot([r["rank_min"], r["rank_max"]], [y, y], color=C[m], linewidth=2, solid_capstyle="round")
            ax.plot(r["rank_median"], y, "o", color=C[m], markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["feature"] for r in tab], fontsize=10)
        ax.set_title(NAME[m], fontsize=12, color=INK)
        ax.set_xlabel("Rank across re-fits (log scale)")
        ax.grid(axis="y", visible=False)
    for ax in axes:
        ax.set_xscale("log")
        ticks = [t for t in (1, 3, 10, 30, 100) if t <= ax.get_xlim()[1] * 1.05]
        ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}")


# ---------- Fig C: accuracy vs reason-code stability across conditions
def fig_tradeoff():
    conds = [("homecredit_5000", "HC 5k"), ("homecredit_20000", "HC 20k"), ("homecredit_full", "HC 246k"),
             ("german_full", "SGC 800")]
    conds = [c for c in conds if have(c[0])]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for m in ("lr", "lgb"):
        for i, (t, lab) in enumerate(conds):
            s = json.load(open(f"{R}/stab_{t}.json"))["models"][m]
            mk = "s" if t.startswith("german") else "o"
            ax.errorbar(s["test_auc_mean"], s["local_top3_jaccard_mean"], xerr=s["test_auc_sd"], fmt=mk,
                        color=C[m], markersize=7, markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.2,
                        label=NAME[m] if i == 0 else None)
            ax.annotate(lab, (s["test_auc_mean"], s["local_top3_jaccard_mean"]), textcoords="offset points",
                        xytext=(6, 4), fontsize=10, color=INK2)
    ax.set_xlabel("Test ROC-AUC (mean $\\pm$ SD over re-fits)")
    ax.set_ylabel("Reason-code stability (mean $S_i$)")
    ax.legend(fontsize=10.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_tradeoff.pdf")


# ---------- Fig D: effect of training size (two panels, same x axis)
def fig_size():
    conds = [(5000, "homecredit_5000"), (20000, "homecredit_20000"), (246008, "homecredit_full")]
    conds = [c for c in conds if have(c[1])]
    if len(conds) < 2:
        return
    ns = [c[0] for c in conds]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.2))
    metr = [("local_top3_jaccard_mean", "Reason-code stab."),
            ("global_spearman_mean", "Global rank corr."),
            ("decision_pairwise_flip_rate", "Decision flip rate")]
    for ax, (k, lab) in zip(axes, metr):
        for m in ("lr", "lgb"):
            v = [json.load(open(f"{R}/stab_{t}.json"))["models"][m][k] for _, t in conds]
            ax.plot(ns, v, "-o", color=C[m], linewidth=2, markersize=6, markeredgecolor="white",
                    markeredgewidth=1.5, label=NAME[m])
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels(["5k", "20k", "246k"][:len(ns)])
        ax.minorticks_off()
        ax.set_title(lab, fontsize=11.5, color=INK)
        ax.set_xlabel("Training size")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=11, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_size.pdf")


# ---------- Fig E: calibration of reference models
def fig_calib():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, (ds, title, nb) in zip(axes, (("homecredit", "Home Credit", 10), ("german", "South German Credit", 5))):
        f = f"{R}/{ds}_testpred.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f)
        mx = 0
        for m in ("lr", "lgb"):
            fy, fx = calibration_curve(z["y"], z[m], n_bins=nb, strategy="quantile")
            ax.plot(fx, fy, "-o", color=C[m], linewidth=2, markersize=5, markeredgecolor="white",
                    markeredgewidth=1.2, label=NAME[m])
            mx = max(mx, fx.max(), fy.max())
        ax.plot([0, mx], [0, mx], "--", color=INK2, linewidth=1, label="Perfect calibration")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xlabel("Mean predicted PD")
        ax.set_ylabel("Observed default rate")
    axes[0].legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_calibration.pdf")


if __name__ == "__main__":
    import sys
    fig_jaccard(); fig_tradeoff(); fig_size(); fig_calib()
    if have("homecredit_full"):
        fig_ranks("homecredit_full", 10, "fig_rank_ranges_hc.pdf")
    if have("german_full"):
        fig_ranks("german_full", 8, "fig_rank_ranges_sgc.pdf")
    print(sorted(os.listdir(OUT)))
