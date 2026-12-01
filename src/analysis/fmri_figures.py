"""
Figures and a coefficient breakdown for the resting-state fMRI results.

Writes aggregate outputs only (group averages, network-level numbers, region
names - no subject IDs) to results/figures/fmri/:

  1. model_comparison.png   AUC + 95% CI for the four fMRI models
  2. network_connectivity.png  7x7 network connectivity: controls, patients,
                             and the patient-control difference (FDR-marked)
  3. motion_by_group.png    mean framewise displacement per group, 0.5 mm cutoff
  4. lr_coefficients.png    where the all-edges logistic regression puts its
                             weight, summarized per network pair
     lr_top_edges.csv       the 15 largest-weight edges with sign stability

The coefficient breakdown refits logistic regression on exactly the 15 outer
training sets evaluation.py used (data/private/fmri_bnt/evaluation_splits.csv),
re-tuning C with the same grid and inner CV, and averages the coefficients. It
describes the evaluated model rather than a new one fitted on everyone.

Run from the repo root after the fMRI evaluations:
    python -m src.analysis.fmri_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import false_discovery_control, ttest_ind
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing.people import load_demographic_info

ID = "Anonymized ID"
OUT = Path("results/figures/fmri")
FEATURES = Path("data/features")
MAX_FD = 0.5

NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
PRETTY = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention",
          "SalVentAttn": "Salience / ventral attn", "Limbic": "Limbic",
          "Cont": "Control", "Default": "Default mode"}

# Reference palette (dataviz skill, light mode).
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2: controls, patients
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0f4a96", "#519ced", "#efefef", "#f08a8a", "#b8292a"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.edgecolor": AXIS, "axes.titlesize": 11,
    "axes.titleweight": "semibold", "figure.dpi": 150, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def labelled_scans() -> pd.DataFrame:
    """One row per processed scan: label, mean FD, and whether it passes QC."""
    motion = pd.read_csv(FEATURES / "motion.csv")
    labels = load_demographic_info(Path("data"))["label"]
    motion["label"] = motion[ID].map(labels)
    motion = motion.dropna(subset=["label"]).astype({"label": int})
    motion["qc_pass"] = motion["mean_fd_mm"] <= MAX_FD
    return motion


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


# --------------------------------------------------------------------------
# 1. Model comparison
# --------------------------------------------------------------------------
def figure_model_comparison() -> None:
    rows = []
    for config, comparison, model, name in [
        ("fmri_bnt", "fmri_lr_vs_bnt", "lr_fmri_edges", "Logistic regression\n19,900 edges"),
        ("fmri_baseline", "fmri_lr_vs_xgb", "lr_fmri", "Logistic regression\n28 network features"),
        ("fmri_baseline", "fmri_lr_vs_xgb", "xgb_fmri", "XGBoost\n28 network features"),
        ("fmri_bnt", "fmri_lr_vs_bnt", "bnt_fmri", "Brain Network Transformer\n19,900 edges"),
    ]:
        summary = json.loads(Path(f"results/{config}/evaluation_summary.json").read_text())
        result = summary["comparisons"][comparison]["models"][model]
        low, high = result["bootstrap_ci"]["roc_auc"]
        rows.append((name, result["metrics"]["roc_auc"], low, high))
    cognition = json.loads(Path("results/cognition_baseline/evaluation_summary.json").read_text())
    cog_auc = next(iter(cognition["comparisons"].values()))["models"]["lr_cognition"]["metrics"]["roc_auc"]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(rows))[::-1]
    for yi, (name, auc, low, high) in zip(y, rows):
        best = auc == max(r[1] for r in rows)
        color = BLUE if best else "#84b9f3"
        ax.plot([low, high], [yi, yi], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(auc, yi, s=70, color=color, edgecolor="white", linewidth=2, zorder=3)
        ax.text(high + 0.012, yi, f"{auc:.3f}", va="center", color=INK, fontsize=10,
                fontweight="semibold" if best else "normal")
    ax.axvline(0.5, color=AXIS, lw=1, zorder=1)
    ax.text(0.5, y[0] + 0.6, "chance", ha="center", color=INK_2, fontsize=8.5)
    ax.axvline(cog_auc, color=INK_2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(cog_auc - 0.005, y[0] + 0.6, f"cognition only, LR ({cog_auc:.3f}, 235 people)",
            ha="right", color=INK_2, fontsize=8.5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.95)
    ax.set_xlabel("ROC-AUC (95% person-bootstrap CI)")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_title("Resting-state fMRI alone: patients vs controls (187 people)", loc="left")
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "model_comparison.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Network connectivity by group
# --------------------------------------------------------------------------
def network_matrix(values: pd.Series) -> np.ndarray:
    matrix = np.full((len(NETWORKS), len(NETWORKS)), np.nan)
    for i, a in enumerate(NETWORKS):
        for j, b in enumerate(NETWORKS[i:], start=i):
            matrix[i, j] = matrix[j, i] = values[f"net_{a}__{b}"]
    return matrix


def figure_network_connectivity(scans: pd.DataFrame) -> pd.DataFrame:
    nets = pd.read_csv(FEATURES / "connectivity/connectivity_networks.csv").drop(columns="study")
    data = nets.merge(scans[scans["qc_pass"]][[ID, "label"]], on=ID)
    columns = [c for c in nets.columns if c.startswith("net_")]
    controls, patients = data[data["label"] == 0], data[data["label"] == 1]

    test = ttest_ind(patients[columns], controls[columns], equal_var=False)
    q = false_discovery_control(test.pvalue)
    stats = pd.DataFrame({"pair": columns, "controls_mean_z": controls[columns].mean().values,
                          "patients_mean_z": patients[columns].mean().values,
                          "difference": (patients[columns].mean() - controls[columns].mean()).values,
                          "t": test.statistic, "p": test.pvalue, "q_fdr": q})

    group = [network_matrix(controls[columns].mean()), network_matrix(patients[columns].mean())]
    diff = network_matrix(stats.set_index("pair")["difference"])
    qmat = network_matrix(stats.set_index("pair")["q_fdr"])
    vmax = np.nanmax(np.abs(group))
    dmax = np.nanmax(np.abs(diff))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw={"wspace": 0.45})
    titles = [f"Controls (n={len(controls)})", f"Patients (n={len(patients)})",
              "Patients − controls"]
    for ax, matrix, title, limit in zip(axes, [*group, diff], titles, [vmax, vmax, dmax]):
        image = ax.imshow(matrix, cmap=DIVERGING, vmin=-limit, vmax=limit)
        for i in range(len(NETWORKS)):
            for j in range(len(NETWORKS)):
                value = matrix[i, j]
                mark = "*" if ax is axes[2] and qmat[i, j] < 0.05 else ""
                ink = "white" if abs(value) > 0.6 * limit else INK
                ax.text(j, i, f"{value:.2f}{mark}", ha="center", va="center", fontsize=7.5, color=ink)
        ax.set_xticks(range(len(NETWORKS)), NETWORKS, rotation=45, ha="right")
        ax.set_yticks(range(len(NETWORKS)), NETWORKS if ax is axes[0] else [])
        ax.set_title(title, loc="left")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8)
    fig.text(0.125, -0.04, "Mean Fisher-z connectivity within and between the 7 Yeo networks "
             "(Schaefer-200). * = patient-control difference with FDR q < 0.05 (Welch t-test, "
             "28 network pairs).", color=INK_2, fontsize=8.5)
    fig.savefig(OUT / "network_connectivity.png")
    plt.close(fig)
    return stats


# --------------------------------------------------------------------------
# 3. Motion by group
# --------------------------------------------------------------------------
def figure_motion(scans: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for x, (label, name, color) in enumerate([(0, "Controls", BLUE), (1, "Patients", ORANGE)]):
        fd = scans.loc[scans["label"] == label, "mean_fd_mm"].to_numpy()
        excluded = int((fd > MAX_FD).sum())
        jitter = rng.uniform(-0.17, 0.17, len(fd))
        ax.scatter(x + jitter, fd, s=14, color=color, alpha=0.55, edgecolor="white",
                   linewidth=0.6, zorder=2)
        q1, median, q3 = np.percentile(fd, [25, 50, 75])
        ax.plot([x - 0.28, x + 0.28], [median, median], color=INK, lw=2, zorder=3,
                solid_capstyle="round")
        ax.plot([x, x], [q1, q3], color=INK, lw=2, zorder=3, solid_capstyle="round")
        ax.text(x + 0.33, median, f"median {median:.2f} mm", va="center", fontsize=8.5, color=INK)
        ax.text(x, -0.13, f"{name}\n{excluded} of {len(fd)} excluded ({excluded / len(fd):.0%})",
                ha="center", va="top", color=INK, fontsize=9, transform=ax.get_xaxis_transform())
    ax.axhline(MAX_FD, color="#dc3c3d", lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(0.5, MAX_FD * 1.03, "0.5 mm exclusion cutoff", va="bottom", ha="center",
            fontsize=8.5, color=INK_2)
    ax.set_xticks([])
    ax.set_xlim(-0.55, 1.55)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    ax.set_ylabel("Mean framewise displacement (mm, log scale)")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_title("Head motion during the resting scan (236 people)", loc="left")
    _style(ax)
    ax.spines["bottom"].set_visible(False)
    fig.savefig(OUT / "motion_by_group.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. Logistic-regression coefficient breakdown
# --------------------------------------------------------------------------
CACHE = Path("data/private/fmri_figures/lr_fold_coefficients.npz")  # git-ignored


def fold_coefficients() -> tuple[pd.DataFrame, list[float]]:
    """Refit LR on each of the evaluation's 15 outer training sets; return coefficients.

    Cached under data/private (subject-derived weights stay out of results/).
    """
    if CACHE.is_file():
        cached = np.load(CACHE, allow_pickle=False)
        print(f"Using cached coefficients: {CACHE}")
        return pd.DataFrame(cached["coef"], columns=cached["edges"]), cached["c"].tolist()

    edges = pd.read_csv(FEATURES / "connectivity/connectivity.csv").drop(columns="study")
    people = pd.read_csv(FEATURES / "people.csv")
    edges[ID] = edges[ID].map(dict(zip(people[ID], people["primary_id"]))).fillna(edges[ID])
    edges = edges.drop_duplicates(ID).set_index(ID)
    labels = load_demographic_info(Path("data"))["label"]

    splits = pd.read_csv("data/private/fmri_bnt/evaluation_splits.csv")
    splits = splits[splits[ID].isin(edges.index)]
    coefficients, chosen_c = [], []
    groups = list(splits.groupby(["seed", "fold"]))
    for k, ((seed, fold), _) in enumerate(groups, start=1):
        in_seed = splits[splits["seed"] == seed]
        train = in_seed.loc[in_seed["fold"] != fold, ID]
        X, y = edges.loc[train], labels.loc[train].astype(int)
        search = RandomizedSearchCV(
            Pipeline([("impute", SimpleImputer(keep_empty_features=True)),
                      ("scale", StandardScaler()),
                      ("model", LogisticRegression(max_iter=3000, random_state=0))]),
            {"model__C": list(np.logspace(-3, 3, 30))}, n_iter=30, scoring="roc_auc",
            cv=StratifiedKFold(5, shuffle=True, random_state=int(seed)),
            random_state=int(seed), n_jobs=-1)
        search.fit(X, y)
        coefficients.append(search.best_estimator_.named_steps["model"].coef_[0])
        chosen_c.append(float(search.best_params_["model__C"]))
        print(f"fold {k}/{len(groups)} (seed {seed}, fold {fold}): C={chosen_c[-1]:.3g}", flush=True)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, coef=np.vstack(coefficients), c=np.array(chosen_c),
             edges=np.array(edges.columns, dtype=str))
    return pd.DataFrame(coefficients, columns=edges.columns), chosen_c


def figure_coefficients() -> pd.DataFrame:
    coefficients, chosen_c = fold_coefficients()
    # Tuned C differs a lot between folds (0.001 vs ~1-2), which changes coefficient
    # scale by orders of magnitude. Scale each fold's vector to unit length so every
    # fold counts equally in the average (signs and within-fold ratios unchanged).
    coefficients = coefficients.div(np.linalg.norm(coefficients.to_numpy(), axis=1), axis=0)
    mean = coefficients.mean()
    stability = (np.sign(coefficients) == np.sign(mean)).mean()

    def networks(edge: str) -> tuple[str, str]:
        a, b = edge.removeprefix("fc_").split("__")
        pair = sorted([a.split("_")[1], b.split("_")[1]], key=NETWORKS.index)
        return pair[0], pair[1]

    pairs = pd.DataFrame({"edge": mean.index, "coef": mean.values, "stability": stability.values})
    pairs[["net_a", "net_b"]] = [networks(e) for e in pairs["edge"]]
    by_pair = pairs.groupby(["net_a", "net_b"]).agg(
        n_edges=("coef", "size"), sum_coef=("coef", "sum"),
        mean_abs_coef=("coef", lambda c: c.abs().mean()),
        share_positive=("coef", lambda c: (c > 0).mean())).reset_index()
    by_pair["share_of_total_weight"] = (
        by_pair["mean_abs_coef"] * by_pair["n_edges"]
        / (by_pair["mean_abs_coef"] * by_pair["n_edges"]).sum())

    signed = np.full((7, 7), np.nan)
    for _, row in by_pair.iterrows():
        i, j = NETWORKS.index(row["net_a"]), NETWORKS.index(row["net_b"])
        signed[i, j] = signed[j, i] = row["sum_coef"]
    limit = np.nanmax(np.abs(signed))

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    image = ax.imshow(signed, cmap=DIVERGING, vmin=-limit, vmax=limit)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{signed[i, j]:+.3f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(signed[i, j]) > 0.6 * limit else INK)
    ax.set_xticks(range(7), NETWORKS, rotation=45, ha="right")
    ax.set_yticks(range(7), NETWORKS)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label("Summed coefficient (red: stronger connectivity → patient)", color=INK_2, fontsize=8.5)
    ax.set_title("Where the all-edges logistic regression puts its weight", loc="left")
    fig.text(0.02, -0.10, "Coefficients on standardized edges from the evaluation's 15 training "
             f"sets (C per fold: {min(chosen_c):.3g} to {max(chosen_c):.3g}), each fold scaled\n"
             "to unit length, then averaged and summed over the edges in each network pair "
             "(pairs with more edges sum larger).\nIndividual L2 coefficients on correlated "
             "edges are not stable; read network-level patterns, not single edges.",
             color=INK_2, fontsize=8)
    fig.savefig(OUT / "lr_coefficients.png")
    plt.close(fig)

    top = pairs.reindex(pairs["coef"].abs().sort_values(ascending=False).index).head(15)
    top["edge"] = top["edge"].str.removeprefix("fc_").str.replace("__", " <-> ")
    top[["edge", "net_a", "net_b", "coef", "stability"]].to_csv(OUT / "lr_top_edges.csv", index=False)
    by_pair.sort_values("share_of_total_weight", ascending=False).to_csv(
        OUT / "lr_network_pairs.csv", index=False)
    print(f"C chosen per fold: {sorted(chosen_c)}")
    return by_pair


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--only", choices=["all", "figures", "coefficients"], default="all",
                        help="figures = plots 1-3 (seconds); coefficients = LR breakdown (minutes)")
    only = parser.parse_args().only
    OUT.mkdir(parents=True, exist_ok=True)

    if only in ("all", "figures"):
        scans = labelled_scans()
        figure_model_comparison()
        stats = figure_network_connectivity(scans)
        stats.to_csv(OUT / "network_group_differences.csv", index=False)
        figure_motion(scans)
        print("Network pairs, patients - controls (FDR q < 0.10):")
        print(stats[stats["q_fdr"] < 0.10].sort_values("q_fdr").round(4).to_string(index=False))

    if only in ("all", "coefficients"):
        by_pair = figure_coefficients()
        print("\nLR weight by network pair (top 8 by share of total |weight|):")
        print(by_pair.sort_values("share_of_total_weight", ascending=False).head(8)
              .round(4).to_string(index=False))
    print(f"\nWrote figures and tables to {OUT}/")


if __name__ == "__main__":
    main()
