"""Figures for structural MRI integration across cognition and multimodal fusion evaluations.

Summarizes held-out nested cross-validation, bidirectional cross-study
transfer, early-illness subgroup detection, confound correlations, and
shuffled-label sanity diagnostics derived from three evaluation summary JSONs:
- results/fusion_cognition_fmri/evaluation_summary.json (n=173; lr_cognition vs. late_fusion_cognition_fmri)
- results/cognition_structure/evaluation_summary.json (n=230; lr_cognition vs. lr_cognition_smri)
- results/fusion_all/evaluation_summary.json (n=171; lr_cognition vs. late_fusion_all)

Writes PNG figures and CSV aggregate summaries to results/figures/smri/.
Interpret all findings as descriptive and associative rather than causal.

Run from the repo root after the evaluations complete:
    python -m src.analysis.smri_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUMMARY_FUSION_FMRI = Path("results/fusion_cognition_fmri/evaluation_summary.json")
SUMMARY_COGNITION_SMRI = Path("results/cognition_structure/evaluation_summary.json")
SUMMARY_FUSION_ALL = Path("results/fusion_all/evaluation_summary.json")

OUT = Path("results/figures/smri")
CSV_OUT = Path("results/figures/smri/tables")

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREEN, PURPLE, TEAL = "#257de0", "#f47230", "#4d9a63", "#7c5dfa", "#16989b"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def _load_summaries() -> dict[str, dict]:
    paths = {
        "fusion_cognition_fmri": SUMMARY_FUSION_FMRI,
        "cognition_structure": SUMMARY_COGNITION_SMRI,
        "fusion_all": SUMMARY_FUSION_ALL,
    }
    loaded: dict[str, dict] = {}
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation summary file: {path}")
        loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _comp_entry(summary: dict) -> tuple[str, dict]:
    comp_name, comp_data = next(iter(summary["comparisons"].items()))
    return comp_name, comp_data


def _model_keys(comp_data: dict) -> tuple[str, str]:
    keys = list(comp_data["models"].keys())
    cog_key = "lr_cognition" if "lr_cognition" in keys else keys[0]
    other_key = [k for k in keys if k != cog_key][0]
    return cog_key, other_key


def _pretty_model(name: str) -> str:
    mapping = {
        "lr_cognition": "Cognition (LR)",
        "lr_cognition_smri": "Cognition + T1 (LR)",
        "late_fusion_cognition_fmri": "Cognition + fMRI (late fusion)",
        "late_fusion_all": "Cognition + T1 + fMRI (late fusion)",
    }
    return mapping.get(name, name)


def _figure01_model_color(name: str) -> str:
    name = str(name).lower()
    if "cognition" not in name and "smri" not in name and "structure" not in name and "fmri" not in name:
        return INK_2
    if "fusion" in name or ("cognition" in name and ("smri" in name or "t1" in name or "fmri" in name)):
        return PURPLE
    if "fmri" in name:
        return ORANGE
    if "smri" in name or "t1" in name or "structure" in name:
        return TEAL
    if "cognition" in name:
        return BLUE
    return INK_2


def _pretty_source(source: str) -> str:
    mapping = {
        "cognition_structure": "cognition_structure (n=230)",
        "fusion_cognition_fmri": "fusion_cognition_fmri (n=173)",
        "fusion_all": "fusion_all (n=171)",
    }
    return mapping.get(source, source)


def _build_master_tables(summaries: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    heldout_rows = []
    transfer_rows = []
    early_rows = []

    for src, s in summaries.items():
        comp_name, comp = _comp_entry(s)
        cog_k, smri_k = _model_keys(comp)
        n_cohort = comp["cohort"]["n"]
        excl = comp["qc_exclusions"]["not_in_cohort_by_label"]
        paired = comp["paired"]

        for role, mkey in [("baseline_cognition", cog_k), ("smri_enriched", smri_k)]:
            m = comp["models"][mkey]
            auc_lo, auc_hi = m["bootstrap_ci"]["roc_auc"]
            ba_lo, ba_hi = m["bootstrap_ci"]["balanced_accuracy"]
            f1_lo, f1_hi = m["bootstrap_ci"]["f1"]
            heldout_rows.append({
                "source": src,
                "comparison": comp_name,
                "role": role,
                "model": mkey,
                "model_label": _pretty_model(mkey),
                "cohort_n": n_cohort,
                "excl_controls": excl.get("0", np.nan),
                "excl_patients": excl.get("1", np.nan),
                "roc_auc": m["metrics"]["roc_auc"],
                "roc_auc_ci_low": auc_lo,
                "roc_auc_ci_high": auc_hi,
                "roc_auc_ci_width": auc_hi - auc_lo,
                "balanced_accuracy": m["metrics"]["balanced_accuracy"],
                "bal_acc_ci_low": ba_lo,
                "bal_acc_ci_high": ba_hi,
                "bal_acc_ci_width": ba_hi - ba_lo,
                "f1": m["metrics"]["f1"],
                "f1_ci_low": f1_lo,
                "f1_ci_high": f1_hi,
                "f1_ci_width": f1_hi - f1_lo,
                "paired_delta_auc": paired["delta_auc"],
                "paired_p_value": paired["p_value"],
            })

        cs_comp = s["cross_study"][comp_name]
        for mkey, dirs in cs_comp.items():
            role = "baseline_cognition" if mkey == cog_k else "smri_enriched"
            for direction, d in dirs.items():
                c_lo, c_hi = d["bootstrap_ci"]["roc_auc"]
                b_lo, b_hi = d["bootstrap_ci"]["balanced_accuracy"]
                f_lo, f_hi = d["bootstrap_ci"]["f1"]
                transfer_rows.append({
                    "source": src,
                    "comparison": comp_name,
                    "role": role,
                    "model": mkey,
                    "model_label": _pretty_model(mkey),
                    "direction": direction,
                    "n_train": d["n_train"],
                    "n_test": d["n_test"],
                    "inner_folds": d["tuning_budget"]["inner_folds"],
                    "n_trials": d["tuning_budget"]["n_trials"],
                    "roc_auc": d["metrics"]["roc_auc"],
                    "roc_auc_ci_low": c_lo,
                    "roc_auc_ci_high": c_hi,
                    "roc_auc_ci_width": c_hi - c_lo,
                    "balanced_accuracy": d["metrics"]["balanced_accuracy"],
                    "bal_acc_ci_low": b_lo,
                    "bal_acc_ci_high": b_hi,
                    "f1": d["metrics"]["f1"],
                    "f1_ci_low": f_lo,
                    "f1_ci_high": f_hi,
                })

        for ek, ed in s["early"].items():
            mkey = ed["model"]
            role = "baseline_cognition" if mkey == cog_k else "smri_enriched"
            mc = ed["metrics_against_stated_controls"]
            early_rows.append({
                "source": src,
                "early_key": ek,
                "role": role,
                "model": mkey,
                "model_label": _pretty_model(mkey),
                "n_early_patients": ed["n_early_patients"],
                "n_controls": ed["n_controls"],
                "early_sensitivity": ed["early_sensitivity"],
                "early_mean_probability": ed["early_mean_probability"],
                "roc_auc": mc["roc_auc"],
                "balanced_accuracy": mc["balanced_accuracy"],
                "f1": mc["f1"],
            })

    return (
        pd.DataFrame(heldout_rows),
        pd.DataFrame(transfer_rows),
        pd.DataFrame(early_rows),
    )


def fig01_smri_heldout_auc_forest(df_h: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    order = [
        ("cognition_structure", "smri_enriched"),
        ("cognition_structure", "baseline_cognition"),
        ("fusion_all", "smri_enriched"),
        ("fusion_all", "baseline_cognition"),
        ("fusion_cognition_fmri", "smri_enriched"),
        ("fusion_cognition_fmri", "baseline_cognition"),
    ]
    y = np.arange(len(order))[::-1]
    for yi, (src, role) in zip(y, order):
        row = df_h[(df_h["source"] == src) & (df_h["role"] == role)].iloc[0]
        is_smri = role == "smri_enriched"
        color = _figure01_model_color(row["model"])
        ax.plot([row["roc_auc_ci_low"], row["roc_auc_ci_high"]], [yi, yi],
                color=color, lw=2.2, solid_capstyle="round")
        ax.scatter(row["roc_auc"], yi, s=75, color=color, edgecolor="white",
                   linewidth=1.8, zorder=3)
        ax.text(row["roc_auc_ci_high"] + 0.006, yi,
                f"{row['roc_auc']:.3f} [{row['roc_auc_ci_low']:.2f}, {row['roc_auc_ci_high']:.2f}]",
                va="center", fontsize=8.5, fontweight="bold" if is_smri else "normal")
    labels = [
        f"{_pretty_model(df_h[(df_h['source']==s)&(df_h['role']==r)].iloc[0]['model'])}\n({_pretty_source(s)})"
        for s, r in order
    ]
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.axvline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_xlim(0.75, 1.03)
    ax.set_xlabel("Held-out ROC-AUC (95% bootstrap CI)")
    ax.set_title("01. Held-out ROC-AUC: sMRI-integrated vs. cognition-only baselines", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig01_smri_heldout_auc_forest.png")
    plt.close(fig)


def fig02_smri_paired_delta_auc(df_h: pd.DataFrame) -> None:
    sub = df_h[df_h["role"] == "smri_enriched"].sort_values("paired_delta_auc")
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    y = np.arange(len(sub))
    colors = [GREEN if d > 0 else ORANGE for d in sub["paired_delta_auc"]]
    ax.barh(y, sub["paired_delta_auc"], color=colors, height=0.52)
    ax.axvline(0, color=INK, lw=1)
    for yi, (_, row) in zip(y, sub.iterrows()):
        d = row["paired_delta_auc"]
        p = row["paired_p_value"]
        ax.text(d + 0.0008, yi, f"+{d:.4f} (p={p:.3f})", va="center", fontsize=9)
    ax.set_yticks(y, [_pretty_source(s) for s in sub["source"]])
    ax.set_xlim(-0.002, 0.036)
    ax.set_xlabel("Paired Delta ROC-AUC (sMRI-integrated minus LR cognition)")
    ax.set_title("02. Paired discrimination gain from adding structural MRI", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig02_smri_paired_delta_auc.png")
    plt.close(fig)


def fig03_smri_multi_metric_dumbbell(df_h: pd.DataFrame) -> None:
    order = [
        ("cognition_structure", "smri_enriched"),
        ("cognition_structure", "baseline_cognition"),
        ("fusion_all", "smri_enriched"),
        ("fusion_all", "baseline_cognition"),
        ("fusion_cognition_fmri", "smri_enriched"),
        ("fusion_cognition_fmri", "baseline_cognition"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    y = np.arange(len(order))[::-1]
    for yi, (src, role) in zip(y, order):
        row = df_h[(df_h["source"] == src) & (df_h["role"] == role)].iloc[0]
        vals = [row["roc_auc"], row["balanced_accuracy"], row["f1"]]
        ax.plot([min(vals), max(vals)], [yi, yi], color=AXIS, lw=1.6, zorder=1)
        ax.scatter(row["roc_auc"], yi, color=BLUE, s=65, zorder=3,
                   label="ROC-AUC" if yi == y[0] else "")
        ax.scatter(row["balanced_accuracy"], yi, color=GREEN, s=65, zorder=3,
                   label="Balanced Acc" if yi == y[0] else "")
        ax.scatter(row["f1"], yi, color=ORANGE, s=65, zorder=3,
                   label="F1" if yi == y[0] else "")
    labels = [
        f"{df_h[(df_h['source']==s)&(df_h['role']==r)].iloc[0]['model']} ({s.split('_')[0] if s!='cognition_structure' else 'smri'})"
        for s, r in order
    ]
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlim(0.72, 0.98)
    ax.set_xlabel("Held-out score")
    ax.set_title("03. Held-out multi-metric profile: ROC-AUC, balanced accuracy, and F1", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig03_smri_multi_metric_dumbbell.png")
    plt.close(fig)


def fig04_smri_ci_widths(df_h: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(df_h))
    w = 0.25
    ax.bar(x - w, df_h["roc_auc_ci_width"], width=w, color=BLUE, label="ROC-AUC CI span")
    ax.bar(x, df_h["bal_acc_ci_width"], width=w, color=GREEN, label="Bal. Acc CI span")
    ax.bar(x + w, df_h["f1_ci_width"], width=w, color=ORANGE, label="F1 CI span")
    short_labels = []
    for _, r in df_h.iterrows():
        m_short = r["model"].replace("late_fusion_", "lf_\n").replace("_cognition", "_cog")
        short_labels.append(f"{m_short}\n(n={r['cohort_n']})")
    ax.set_xticks(x, short_labels, fontsize=8)
    ax.set_ylabel("95% bootstrap CI width (high - low)")
    ax.set_ylim(0, 0.22)
    ax.set_title("04. Estimation uncertainty across cohorts and thresholded/rank metrics", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "fig04_smri_ci_widths.png")
    plt.close(fig)


def fig05_smri_cross_study_slopegraph(df_t: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True,
                             gridspec_kw={"wspace": 0.22})
    sources = ["cognition_structure", "fusion_cognition_fmri", "fusion_all"]
    for ax, src in zip(axes, sources):
        sub = df_t[df_t["source"] == src]
        for mkey, color, ls in [
            (sub[sub["role"] == "smri_enriched"]["model"].iloc[0], BLUE, "-"),
            (sub[sub["role"] == "baseline_cognition"]["model"].iloc[0], ORANGE, "--"),
        ]:
            m_sub = sub[sub["model"] == mkey].set_index("direction")
            y0 = m_sub.loc["COBRE_to_BrainGluSchi", "roc_auc"]
            y1 = m_sub.loc["BrainGluSchi_to_COBRE", "roc_auc"]
            ax.plot([0, 1], [y0, y1], marker="o", color=color, ls=ls, lw=2.2,
                    label=f"{mkey} ({y0:.2f}->{y1:.2f})")
            ax.text(-0.04, y0, f"{y0:.3f}", ha="right", va="center", fontsize=8, color=color)
            ax.text(1.04, y1, f"{y1:.3f}", ha="left", va="center", fontsize=8, color=color)
        ax.set_xticks([0, 1], ["COBRE -> BGS", "BGS -> COBRE"], fontsize=8.5)
        ax.set_xlim(-0.28, 1.28)
        ax.set_ylim(0.64, 0.98)
        ax.axhline(0.5, color=AXIS, lw=1, ls=":")
        ax.set_title(_pretty_source(src), loc="left", fontsize=9.5)
        ax.legend(frameon=False, fontsize=7.5, loc="lower left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        _style(ax)
    axes[0].set_ylabel("Cross-study ROC-AUC")
    fig.suptitle("05. Bidirectional cross-study transfer directionality across evaluations",
                 x=0.02, y=1.02, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(OUT / "fig05_smri_cross_study_slopegraph.png")
    plt.close(fig)


def fig06_smri_cross_study_ci_forest(df_t: pd.DataFrame) -> None:
    sub = df_t.sort_values(["direction", "roc_auc"], ascending=[True, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    y = np.arange(len(sub))
    for yi, (_, r) in zip(y, sub.iterrows()):
        is_smri = r["role"] == "smri_enriched"
        color = BLUE if is_smri else ORANGE
        ax.plot([r["roc_auc_ci_low"], r["roc_auc_ci_high"]], [yi, yi], color=color, lw=2)
        ax.scatter(r["roc_auc"], yi, color=color, s=60, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(r["roc_auc_ci_high"] + 0.006, yi,
                f"{r['roc_auc']:.3f} (n_test={r['n_test']})", va="center", fontsize=8)
    labels = [f"{r['model']} | {r['direction'].replace('_to_', '->')}" for _, r in sub.iterrows()]
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_xlim(0.52, 1.06)
    ax.set_xlabel("Cross-study ROC-AUC (95% bootstrap CI)")
    ax.set_title("06. Cross-study transfer intervals and test sample sizes", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig06_smri_cross_study_ci_forest.png")
    plt.close(fig)


def fig07_smri_heldout_vs_cross_gap(df_h: pd.DataFrame, df_t: pd.DataFrame) -> None:
    mean_cs = (
        df_t.groupby(["source", "role", "model"], as_index=False)
        .agg(mean_cs_auc=("roc_auc", "mean"),
             mean_cs_ba=("balanced_accuracy", "mean"),
             mean_cs_f1=("f1", "mean"))
    )
    merged = df_h.merge(mean_cs, on=["source", "role", "model"])
    merged["auc_drop"] = merged["roc_auc"] - merged["mean_cs_auc"]

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(merged))[::-1]
    for yi, (_, r) in zip(y, merged.iterrows()):
        ax.plot([r["mean_cs_auc"], r["roc_auc"]], [yi, yi], color=INK_2, lw=1.6, zorder=1)
        ax.scatter(r["roc_auc"], yi, color=BLUE, s=65, zorder=3,
                   label="Held-out AUC" if yi == y[0] else "")
        ax.scatter(r["mean_cs_auc"], yi, color=ORANGE, s=65, zorder=3,
                   label="Mean Cross-Study AUC" if yi == y[0] else "")
        ax.text(max(r["roc_auc"], r["mean_cs_auc"]) + 0.006, yi,
                f"gap={r['auc_drop']:+.3f}", va="center", fontsize=8)
    labels = [f"{r['model']} ({r['source'].split('_')[0] if r['source']!='cognition_structure' else 'smri'})"
              for _, r in merged.iterrows()]
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlim(0.72, 1.01)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("07. Held-out ROC-AUC vs. mean bidirectional cross-study transfer", loc="left")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.10))
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig07_smri_heldout_vs_cross_gap.png")
    plt.close(fig)


def fig08_smri_cross_study_f1_vs_auc(df_t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot([0.5, 1.0], [0.5, 1.0], color=AXIS, lw=1, ls=":", label="y = x reference")
    markers = {"COBRE_to_BrainGluSchi": "o", "BrainGluSchi_to_COBRE": "^"}
    palette = {
        "cognition_structure": BLUE,
        "fusion_cognition_fmri": GREEN,
        "fusion_all": PURPLE,
    }
    for _, r in df_t.iterrows():
        c = palette[r["source"]]
        mk = markers[r["direction"]]
        ax.scatter(r["roc_auc"], r["f1"], color=c, marker=mk, s=75,
                   edgecolor="white", linewidth=1.0, zorder=3)
    offsets = {
        ("cognition_structure", "lr_cognition_smri", "COBRE_to_BrainGluSchi"): (-0.01, 0.015, "right"),
        ("cognition_structure", "lr_cognition", "COBRE_to_BrainGluSchi"): (-0.01, -0.025, "right"),
        ("cognition_structure", "lr_cognition_smri", "BrainGluSchi_to_COBRE"): (0.008, 0.005, "left"),
        ("cognition_structure", "lr_cognition", "BrainGluSchi_to_COBRE"): (0.008, -0.015, "left"),
        ("fusion_cognition_fmri", "late_fusion_cognition_fmri", "COBRE_to_BrainGluSchi"): (0.008, 0.012, "left"),
        ("fusion_cognition_fmri", "late_fusion_cognition_fmri", "BrainGluSchi_to_COBRE"): (0.008, -0.018, "left"),
        ("fusion_cognition_fmri", "lr_cognition", "COBRE_to_BrainGluSchi"): (-0.01, -0.025, "right"),
        ("fusion_cognition_fmri", "lr_cognition", "BrainGluSchi_to_COBRE"): (-0.01, 0.012, "right"),
        ("fusion_all", "late_fusion_all", "COBRE_to_BrainGluSchi"): (0.008, 0.012, "left"),
        ("fusion_all", "late_fusion_all", "BrainGluSchi_to_COBRE"): (0.008, -0.005, "left"),
        ("fusion_all", "lr_cognition", "COBRE_to_BrainGluSchi"): (-0.01, 0.012, "right"),
        ("fusion_all", "lr_cognition", "BrainGluSchi_to_COBRE"): (0.008, -0.022, "left"),
    }
    for _, r in df_t.iterrows():
        key = (r["source"], r["model"], r["direction"])
        dx, dy, ha = offsets.get(key, (0.008, 0.0, "left"))
        short_m = r["model"].replace("late_fusion_", "lf_").replace("_cognition", "_cog")
        short_d = "C->B" if "COBRE_to" in r["direction"] else "B->C"
        c = palette[r["source"]]
        ax.annotate(
            f"{short_m} ({short_d})",
            xy=(r["roc_auc"], r["f1"]),
            xytext=(r["roc_auc"] + dx, r["f1"] + dy),
            textcoords="data",
            fontsize=7.5,
            ha=ha,
            va="center",
            color=INK,
            arrowprops=dict(
                arrowstyle="-", color=c, lw=0.75, shrinkA=2, shrinkB=4
            ),
        )
    ax.set_xlim(0.64, 0.98)
    ax.set_ylim(0.50, 0.86)
    ax.set_xlabel("Cross-study ROC-AUC")
    ax.set_ylabel("Cross-study thresholded F1")
    ax.set_title("08. Cross-study ranking discrimination (ROC-AUC) vs. thresholded F1", loc="left")
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "fig08_smri_cross_study_f1_vs_auc.png")
    plt.close(fig)


def fig09_smri_tuning_budget_vs_transfer(df_t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for trials, color, label in [
        (2, ORANGE, "inner_folds=3, n_trials=2"),
        (30, BLUE, "inner_folds=5, n_trials=30"),
    ]:
        sub = df_t[df_t["n_trials"] == trials]
        jitter = np.linspace(-0.35, 0.35, len(sub))
        ax.scatter(sub["n_trials"] + jitter, sub["roc_auc"], color=color, s=75,
                   edgecolor="white", linewidth=1.2, label=label, zorder=3)
    low_pt = df_t[(df_t["model"] == "late_fusion_all") & (df_t["direction"] == "BrainGluSchi_to_COBRE")].iloc[0]
    ax.annotate(f"late_fusion_all (B->C): {low_pt['roc_auc']:.3f}",
                xy=(low_pt["n_trials"], low_pt["roc_auc"]),
                xytext=(8, 0.70),
                arrowprops=dict(arrowstyle="->", color=INK_2, lw=1),
                fontsize=8.5, color=INK)
    ax.set_xticks([2, 30], ["2 trials\n(3-fold inner)", "30 trials\n(5-fold inner)"])
    ax.set_xlim(-2, 35)
    ax.set_ylim(0.64, 0.96)
    ax.set_ylabel("Cross-study ROC-AUC")
    ax.set_title("09. Inner hyperparameter tuning budget vs. cross-study transfer ROC-AUC", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "fig09_smri_tuning_budget_vs_transfer.png")
    plt.close(fig)


def fig10_smri_early_vs_heldout_auc(df_h: pd.DataFrame, df_e: pd.DataFrame) -> None:
    merged = df_e.merge(
        df_h[["source", "role", "model", "roc_auc"]],
        on=["source", "role", "model"],
        suffixes=("_early", "_heldout"),
    )
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(merged))[::-1]
    for yi, (_, r) in zip(y, merged.iterrows()):
        ax.plot([r["roc_auc_early"], r["roc_auc_heldout"]], [yi, yi], color=INK_2, lw=1.6)
        ax.scatter(r["roc_auc_heldout"], yi, color=BLUE, s=65, zorder=3,
                   label="Full cohort held-out AUC" if yi == y[0] else "")
        ax.scatter(r["roc_auc_early"], yi, color=ORANGE, s=65, zorder=3,
                   label="Early Sz vs Ctrl AUC" if yi == y[0] else "")
        ax.text(max(r["roc_auc_early"], r["roc_auc_heldout"]) + 0.005, yi,
                f"early={r['roc_auc_early']:.3f} (n={r['n_early_patients']})",
                va="center", fontsize=8)
    labels = [f"{r['model']} ({r['source'].split('_')[0] if r['source']!='cognition_structure' else 'smri'})"
              for _, r in merged.iterrows()]
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlim(0.80, 1.01)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("10. Early-illness subgroup ROC-AUC vs. overall cohort held-out ROC-AUC", loc="left")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig10_smri_early_vs_heldout_auc.png")
    plt.close(fig)


def fig11_smri_early_sensitivity_vs_prob(df_e: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(df_e))[::-1]
    for yi, (_, r) in zip(y, df_e.iterrows()):
        ax.plot([r["early_mean_probability"], r["early_sensitivity"]], [yi, yi],
                color=AXIS, lw=1.6)
        ax.scatter(r["early_sensitivity"], yi, color=ORANGE, s=70, zorder=3,
                   label="Early sensitivity" if yi == y[0] else "")
        ax.scatter(r["early_mean_probability"], yi, color=BLUE, s=70, zorder=3,
                   label="Early mean prob" if yi == y[0] else "")
        ax.text(max(r["early_sensitivity"], r["early_mean_probability"]) + 0.008, yi,
                f"sens={r['early_sensitivity']:.2f}, p={r['early_mean_probability']:.2f}",
                va="center", fontsize=8)
    labels = [f"{r['model']} ({r['source'].split('_')[0] if r['source']!='cognition_structure' else 'smri'})"
              for _, r in df_e.iterrows()]
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlim(0.55, 0.94)
    ax.set_xlabel("Rate / mean predicted probability on Early Sz patients")
    ax.set_title("11. Early-illness sensitivity and mean predicted probability", loc="left")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig11_smri_early_sensitivity_vs_prob.png")
    plt.close(fig)


def fig12_smri_early_bal_acc_f1(df_e: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(df_e))[::-1]
    h = 0.34
    ax.barh(y + h/2, df_e["balanced_accuracy"], height=h, color=GREEN, label="Balanced accuracy")
    ax.barh(y - h/2, df_e["f1"], height=h, color=PURPLE, label="F1 score")
    labels = [f"{r['model']} ({r['source'].split('_')[0] if r['source']!='cognition_structure' else 'smri'})"
              for _, r in df_e.iterrows()]
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlim(0.60, 0.92)
    ax.set_xlabel("Early-illness subgroup score vs. reference controls")
    ax.set_title("12. Early-illness balanced accuracy and F1 across evaluations", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig12_smri_early_bal_acc_f1.png")
    plt.close(fig)


def fig13_smri_early_sample_counts(df_e: pd.DataFrame) -> None:
    unique_e = df_e.drop_duplicates(subset=["source", "n_early_patients", "n_controls"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(unique_e))
    w = 0.34
    b1 = ax.bar(x - w/2, unique_e["n_early_patients"], width=w, color=ORANGE, label="Early Sz patients")
    b2 = ax.bar(x + w/2, unique_e["n_controls"], width=w, color=BLUE, label="Reference controls")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.8, f"{int(h)}",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, [_pretty_source(s) for s in unique_e["source"]], fontsize=8.5)
    ax.set_ylabel("Participants (n)")
    ax.set_ylim(0, 45)
    ax.set_title("13. Early-illness patient vs. reference control sample sizes", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "fig13_smri_early_sample_counts.png")
    plt.close(fig)


def fig14_smri_confound_correlations(summaries: dict[str, dict]) -> None:
    rows = []
    for src, s in summaries.items():
        _, comp = _comp_entry(s)
        _, smri_k = _model_keys(comp)
        demo = s["confounds"][next(iter(s["confounds"]))]["demographic"]
        rows.append({
            "label": f"{smri_k}\n({src.split('_')[0] if src!='cognition_structure' else 'smri'})",
            "age_rho": demo["age_probability_spearman"]["rho"],
            "motion_rho": demo["motion_probability_spearman"]["rho"],
            "motion_n": demo["motion_probability_spearman"]["n"],
        })
    cdf = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    y = np.arange(len(cdf))[::-1]
    h = 0.32
    ax.barh(y + h/2, cdf["age_rho"], height=h, color=BLUE, label="Age Spearman rho")
    ax.barh(y - h/2, cdf["motion_rho"], height=h, color=ORANGE, label="Motion Spearman rho")
    ax.axvline(0, color=INK, lw=1)
    for yi, (_, r) in zip(y, cdf.iterrows()):
        ax.text(max(0, r["age_rho"]) + 0.005, yi + h/2, f"{r['age_rho']:+.3f}", va="center", fontsize=8)
        ax.text(max(0, r["motion_rho"]) + 0.005, yi - h/2, f"{r['motion_rho']:+.3f} (n={r['motion_n']})",
                va="center", fontsize=8)
    ax.set_yticks(y, cdf["label"], fontsize=8.5)
    ax.set_xlim(-0.11, 0.21)
    ax.set_xlabel("Spearman correlation with predicted risk")
    ax.set_title("14. Age and head-motion confound correlations across sMRI/fusion runs", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig14_smri_confound_correlations.png")
    plt.close(fig)


def fig15_smri_shuffled_label_diagnostic(summaries: dict[str, dict]) -> None:
    rows = []
    for src, s in summaries.items():
        shuf = s.get("shuffled_label_diagnostic", {})
        for _, mdict in shuf.items():
            for m, val in mdict.items():
                rows.append({
                    "label": f"{m}\n({src.split('_')[0] if src!='cognition_structure' else 'smri'})",
                    "auc": float(val),
                })
    sdf = pd.DataFrame(rows).sort_values("auc")
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    y = np.arange(len(sdf))
    colors = [ORANGE if v > 0.50 else BLUE for v in sdf["auc"]]
    ax.barh(y, sdf["auc"], color=colors, height=0.55)
    ax.axvline(0.50, color=AXIS, lw=1, ls="-", label="0.50 chance")
    ax.axvline(0.55, color=INK_2, lw=1.2, ls="--", label="0.55 gate")
    for yi, (_, r) in zip(y, sdf.iterrows()):
        ax.text(r["auc"] + 0.004, yi, f"{r['auc']:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y, sdf["label"], fontsize=8.5)
    ax.set_xlim(0.38, 0.60)
    ax.set_xlabel("Shuffled-label ROC-AUC")
    ax.set_title("15. Shuffled-label diagnostic against 0.50 chance and 0.55 gate", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig15_smri_shuffled_label_diagnostic.png")
    plt.close(fig)


def fig16_smri_cohort_vs_exclusions(df_h: pd.DataFrame) -> None:
    sub = df_h.drop_duplicates(subset=["source", "cohort_n", "excl_controls", "excl_patients"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(sub))
    w = 0.45
    ax.bar(x, sub["cohort_n"], width=w, color=BLUE, label="Included cohort (n)")
    ax.bar(x, sub["excl_controls"], width=w, bottom=sub["cohort_n"], color=TEAL,
           label="Excluded controls (label 0)")
    ax.bar(x, sub["excl_patients"], width=w,
           bottom=sub["cohort_n"] + sub["excl_controls"], color=ORANGE,
           label="Excluded patients (label 1)")
    for xi, (_, r) in zip(x, sub.iterrows()):
        tot = r["cohort_n"] + r["excl_controls"] + r["excl_patients"]
        ax.text(xi, tot + 3, f"n={int(r['cohort_n'])}\n(-{int(r['excl_controls']+r['excl_patients'])})",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [_pretty_source(s) for s in sub["source"]], fontsize=8.5)
    ax.set_ylabel("Participants")
    ax.set_ylim(0, 340)
    ax.set_title("16. Included cohort size vs. QC/missingness exclusions by label", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "fig16_smri_cohort_vs_exclusions.png")
    plt.close(fig)


def fig17_smri_study_age_and_ratio(summaries: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"wspace": 0.32})
    sources = ["cognition_structure", "fusion_cognition_fmri", "fusion_all"]
    x = np.arange(len(sources))
    w = 0.34

    cobre_age = [summaries[s]["confounds"][next(iter(summaries[s]["confounds"]))]["demographic"]["study_balance"]["COBRE"]["mean_age"] for s in sources]
    bgs_age = [summaries[s]["confounds"][next(iter(summaries[s]["confounds"]))]["demographic"]["study_balance"]["BrainGluSchi"]["mean_age"] for s in sources]
    axes[0].bar(x - w/2, cobre_age, width=w, color=BLUE, label="COBRE mean age")
    axes[0].bar(x + w/2, bgs_age, width=w, color=ORANGE, label="BrainGluSchi mean age")
    for xi, ca, ba in zip(x, cobre_age, bgs_age):
        axes[0].text(xi - w/2, ca + 0.5, f"{ca:.1f}", ha="center", fontsize=8)
        axes[0].text(xi + w/2, ba + 0.5, f"{ba:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, [s.replace("_", "\n") for s in sources], fontsize=8)
    axes[0].set_ylabel("Mean age (years)")
    axes[0].set_ylim(0, 44)
    axes[0].set_title("Mean age by study", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", color=GRID, lw=0.8)
    _style(axes[0])

    cobre_ratio = []
    bgs_ratio = []
    for s in sources:
        sb = summaries[s]["confounds"][next(iter(summaries[s]["confounds"]))]["demographic"]["study_balance"]
        cobre_ratio.append(sb["COBRE"]["label_counts"]["1"] / sb["COBRE"]["label_counts"]["0"])
        bgs_ratio.append(sb["BrainGluSchi"]["label_counts"]["1"] / sb["BrainGluSchi"]["label_counts"]["0"])
    axes[1].bar(x - w/2, cobre_ratio, width=w, color=BLUE, label="COBRE (Pt/Ctrl)")
    axes[1].bar(x + w/2, bgs_ratio, width=w, color=ORANGE, label="BrainGluSchi (Pt/Ctrl)")
    axes[1].axhline(1.0, color=AXIS, lw=1, ls="--")
    for xi, cr, br in zip(x, cobre_ratio, bgs_ratio):
        axes[1].text(xi - w/2, cr + 0.02, f"{cr:.2f}", ha="center", fontsize=8)
        axes[1].text(xi + w/2, br + 0.02, f"{br:.2f}", ha="center", fontsize=8)
    axes[1].set_xticks(x, [s.replace("_", "\n") for s in sources], fontsize=8)
    axes[1].set_ylabel("Patient-to-control ratio")
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title("Class ratio by study", loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", color=GRID, lw=0.8)
    _style(axes[1])

    fig.suptitle("17. Study-level age and class-balance shifts across sMRI/fusion cohorts",
                 x=0.02, y=1.02, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(OUT / "fig17_smri_study_age_and_ratio.png")
    plt.close(fig)


def fig18_smri_missing_indicator_comparison(summaries: dict[str, dict]) -> None:
    ind_smri = summaries["cognition_structure"]["confounds"]["cognition_vs_cognition_smri"]["cognition_indicators"]
    all_flags = set()
    for st in ["COBRE", "BrainGluSchi"]:
        for lbl in ["0", "1"]:
            all_flags.update(ind_smri[st][lbl]["nonzero_flag_rates"].keys())
    ranked = sorted(
        all_flags,
        key=lambda f: max(
            ind_smri[st][lbl]["nonzero_flag_rates"].get(f, 0.0)
            for st in ["COBRE", "BrainGluSchi"] for lbl in ["0", "1"]
        ),
        reverse=True,
    )[:10]

    cols = [("COBRE", "0", "COBRE Ctrl (n=87)"),
            ("COBRE", "1", "COBRE Pt (n=77)"),
            ("BrainGluSchi", "0", "BGS Ctrl (n=37)"),
            ("BrainGluSchi", "1", "BGS Pt (n=29)")]
    mat = np.array([
        [ind_smri[st][lbl]["nonzero_flag_rates"].get(f, 0.0) for st, lbl, _ in cols]
        for f in ranked
    ])

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    im = ax.imshow(mat, cmap="Oranges", vmin=0.0, vmax=0.10, aspect="auto")
    ax.set_xticks(range(len(cols)), [c[2] for c in cols], fontsize=8.5)
    ax.set_yticks(range(len(ranked)), ranked, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.06 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0)
    ax.set_title("18. Top cognitive missing-indicator flag rates in sMRI cohort (n=230)", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(OUT / "fig18_smri_missing_indicator_comparison.png")
    plt.close(fig)


def fig19_smri_robustness_heatmap(df_h: pd.DataFrame, df_t: pd.DataFrame, df_e: pd.DataFrame) -> None:
    mean_cs = df_t.groupby(["source", "model"], as_index=False)["roc_auc"].mean().rename(columns={"roc_auc": "cs_mean_auc"})
    merged = (
        df_h[["source", "role", "model", "roc_auc"]]
        .rename(columns={"roc_auc": "heldout_auc"})
        .merge(mean_cs, on=["source", "model"])
        .merge(df_e[["source", "model", "roc_auc"]].rename(columns={"roc_auc": "early_auc"}), on=["source", "model"])
    ).sort_values("heldout_auc", ascending=False, kind="stable").reset_index(drop=True)
    row_labels = [f"{r['model']} [{r['source'].split('_')[0] if r['source']!='cognition_structure' else 'smri'}]"
                  for _, r in merged.iterrows()]
    mat = merged[["heldout_auc", "cs_mean_auc", "early_auc"]].to_numpy()

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    im = ax.imshow(mat, cmap="Blues", vmin=0.65, vmax=0.95, aspect="auto")
    ax.set_xticks(range(3), ["Overall Held-Out", "Cross-Study Mean", "Early Sz vs Ctrl"], fontsize=9)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.84 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0)
    ax.set_title("19. sMRI & fusion robustness matrix across evaluation regimes", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(OUT / "fig19_smri_robustness_heatmap.png")
    plt.close(fig)


def fig20_smri_attrition_vs_gain(df_h: pd.DataFrame) -> None:
    sub = df_h[df_h["role"] == "smri_enriched"].copy()
    sub["total_raw_n"] = sub["cohort_n"] + sub["excl_controls"] + sub["excl_patients"]
    sub["exclusion_rate"] = (sub["excl_controls"] + sub["excl_patients"]) / sub["total_raw_n"]

    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    colors = [BLUE, GREEN, ORANGE]
    for idx, (_, r) in enumerate(sub.iterrows()):
        ax.scatter(r["exclusion_rate"] * 100, r["paired_delta_auc"], s=110,
                   color=colors[idx % len(colors)], edgecolor="white", linewidth=1.5, zorder=3)
        dy = 0.0012 if idx != 1 else -0.0022
        ax.text(r["exclusion_rate"] * 100 + 0.8, r["paired_delta_auc"] + dy,
                f"{r['model']}\n(n={int(r['cohort_n'])}, excl={r['exclusion_rate']*100:.1f}%)",
                fontsize=8, va="center")
    ax.axhline(0, color=AXIS, lw=1, ls="--")
    ax.set_xlim(5, 42)
    ax.set_ylim(-0.003, 0.028)
    ax.set_xlabel("Cohort QC / missingness exclusion rate (%)")
    ax.set_ylabel("Paired Delta ROC-AUC vs. LR cognition")
    ax.set_title("20. Sample retention vs. paired discrimination gain across evaluations", loc="left")
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "fig20_smri_attrition_vs_gain.png")
    plt.close(fig)


def figA1_smri_paired_significance_scatter(df_h: pd.DataFrame) -> None:
    sub = df_h[df_h["role"] == "smri_enriched"].copy()
    sub["neg_log10_p"] = -np.log10(sub["paired_p_value"].clip(lower=1e-12))
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    ax.axhline(-np.log10(0.05), color=ORANGE, lw=1.2, ls=":", label="p = 0.05 threshold")
    ax.axvline(0, color=AXIS, lw=1, ls="--")
    for _, r in sub.iterrows():
        ax.scatter(r["paired_delta_auc"], r["neg_log10_p"], s=95, color=BLUE,
                   edgecolor="white", linewidth=1.4, zorder=3)
        ax.text(r["paired_delta_auc"] + 0.0007, r["neg_log10_p"] + 0.04,
                f"{r['model']} (d={r['paired_delta_auc']:+.3f}, p={r['paired_p_value']:.3f})",
                fontsize=8)
    ax.set_xlim(-0.002, 0.035)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("Paired Delta ROC-AUC (sMRI/fusion minus LR cognition)")
    ax.set_ylabel("-log10(paired p-value)")
    ax.set_title("A1. Paired effect size vs. statistical significance across evaluations", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "figA1_smri_paired_significance_scatter.png")
    plt.close(fig)


def figA2_smri_train_size_vs_transfer_auc(df_t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for role, color, label in [
        ("smri_enriched", BLUE, "sMRI / multimodal fusion"),
        ("baseline_cognition", ORANGE, "LR cognition baseline"),
    ]:
        sub = df_t[df_t["role"] == role]
        ax.scatter(sub["n_train"], sub["roc_auc"], color=color, s=75,
                   edgecolor="white", linewidth=1.2, alpha=0.88, label=label, zorder=3)
    for _, r in df_t.iterrows():
        if r["model"] in ("lr_cognition_smri", "late_fusion_all"):
            dy = 0.012 if r["n_train"] < 100 else -0.018
            ax.text(r["n_train"] + 2.5, r["roc_auc"] + dy,
                    f"{r['model'].replace('late_fusion_', 'lf_').replace('_cognition', '_cog')} ({r['n_train']}->{r['n_test']}): {r['roc_auc']:.2f}",
                    fontsize=7.5)
    ax.set_xlim(42, 185)
    ax.set_ylim(0.64, 0.97)
    ax.set_xlabel("Training cohort size (n_train)")
    ax.set_ylabel("Held-out target-study ROC-AUC")
    ax.set_title("A2. Training sample asymmetry vs. cross-study transfer ROC-AUC", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "figA2_smri_train_size_vs_transfer_auc.png")
    plt.close(fig)


def figA3_smri_transfer_ci_width_vs_test_n(df_t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for dir_name, color, label in [
        ("COBRE_to_BrainGluSchi", ORANGE, "Test on BrainGluSchi (smaller test n)"),
        ("BrainGluSchi_to_COBRE", BLUE, "Test on COBRE (larger test n)"),
    ]:
        sub = df_t[df_t["direction"] == dir_name]
        ax.scatter(sub["n_test"], sub["roc_auc_ci_width"], color=color, s=75,
                   edgecolor="white", linewidth=1.2, label=label, zorder=3)
    ax.set_xlabel("Target-study test sample size (n_test)")
    ax.set_ylabel("95% bootstrap ROC-AUC CI width")
    ax.set_ylim(0.09, 0.24)
    ax.set_title("A3. Cross-study interval width vs. target test sample size", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "figA3_smri_transfer_ci_width_vs_test_n.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CSV_OUT.mkdir(parents=True, exist_ok=True)
    summaries = _load_summaries()
    df_h, df_t, df_e = _build_master_tables(summaries)

    df_h.to_csv(CSV_OUT / "smri_heldout_metrics.csv", index=False)
    df_t.to_csv(CSV_OUT / "smri_cross_study_metrics.csv", index=False)
    df_e.to_csv(CSV_OUT / "smri_early_illness_metrics.csv", index=False)

    fig01_smri_heldout_auc_forest(df_h)
    fig02_smri_paired_delta_auc(df_h)
    fig03_smri_multi_metric_dumbbell(df_h)
    fig04_smri_ci_widths(df_h)
    fig05_smri_cross_study_slopegraph(df_t)
    fig06_smri_cross_study_ci_forest(df_t)
    fig07_smri_heldout_vs_cross_gap(df_h, df_t)
    fig08_smri_cross_study_f1_vs_auc(df_t)
    fig09_smri_tuning_budget_vs_transfer(df_t)
    fig10_smri_early_vs_heldout_auc(df_h, df_e)
    fig11_smri_early_sensitivity_vs_prob(df_e)
    fig12_smri_early_bal_acc_f1(df_e)
    fig13_smri_early_sample_counts(df_e)
    fig14_smri_confound_correlations(summaries)
    fig15_smri_shuffled_label_diagnostic(summaries)
    fig16_smri_cohort_vs_exclusions(df_h)
    fig17_smri_study_age_and_ratio(summaries)
    fig18_smri_missing_indicator_comparison(summaries)
    fig19_smri_robustness_heatmap(df_h, df_t, df_e)
    fig20_smri_attrition_vs_gain(df_h)

    figA1_smri_paired_significance_scatter(df_h)
    figA2_smri_train_size_vs_transfer_auc(df_t)
    figA3_smri_transfer_ci_width_vs_test_n(df_t)

    print(f"Generated 23 figures in {OUT} and summary CSVs in {CSV_OUT}")


if __name__ == "__main__":
    main()