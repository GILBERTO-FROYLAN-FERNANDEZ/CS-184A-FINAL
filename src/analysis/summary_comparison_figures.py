"""
Generate summary-driven comparison figures from evaluation_summary.json files,
including sMRI and multimodal fusion (cognition/fMRI late fusion and total fusion)
summaries when present.

Designed to live in `src/analysis/summary_comparison_figures.py` and be run from
the repository root via:
    python -m src.analysis.summary_comparison_figures

Reads summary JSONs across `results/*/evaluation_summary.json` (with automatic
fallback to `evaluation_summary*.json` in the current directory for standalone
inspection), writes PNG figures to `results/figures/summary_comparison/`, and
exports aggregate, ID-free CSV summaries to `data/private/summary_comparison_figures/`.
Cognition/fMRI late-fusion, sMRI, and total-fusion summaries are included
explicitly when present.

Includes:
- Cross-Modality & Model Benchmarks (Figures 1-7): Held-out ROC-AUC forest
  plot, multi-metric spread (ROC-AUC, balanced_accuracy, F1), modality
  ablation bridge (lr_smri, lr_fmri, lr_cognition, lr_cognition_fmri,
  late_fusion_cognition_fmri, total_fusion), structural/functional modality
  and representation comparisons, complexity vs. discrimination, paired
  delta-AUC comparisons, and 95% bootstrap CI width analysis.
- Cross-Study Generalization & Transfer (Figures 8-13): Bidirectional
  cross-study slopegraph (COBRE_to_BrainGluSchi vs. BrainGluSchi_to_COBRE),
  pooled vs. cross-study AUC comparison, cross-study F1 vs. ROC-AUC,
  training cohort asymmetry, directional cross-study ROC-AUC differences,
  and cross-study CI strips across test sample sizes.
- Early-Illness Subgroup Analysis (Figures 14-17): Early-illness ROC-AUC vs.
  overall cohort AUC, early sensitivity vs. mean predicted probability, early
  balanced accuracy and F1, and early-illness vs. control sample counts.
- Confounds, QC Exclusions & Leakage Diagnostics (Figures 18-25):
  Shuffled-label ROC-AUC against the 0.55 diagnostic gate, age and
  head-motion Spearman correlations, cohort vs. QC/missingness exclusions,
  study-level class and age balance, cognitive missing-indicator flag heatmaps
  and COBRE vs. BrainGluSchi shifts, patient-only confound availability
  (medication, illness_duration), and split_hash cohort coverage.
- Cross-Summary Consistency & Synthesis (Figures 26-30): Cross-summary
  ROC-AUC consistency for shared models, paired delta-AUC vs. -log10(p)
  volcano plot, study control/patient counts, overall/cross-study/early-illness
  robustness matrix, and head-motion correlation vs. held-out ROC-AUC.
- Additional High-Value Fusion & sMRI Insights (Figures 31-35):
  31. Total fusion & sMRI gain over unimodal baselines (delta ROC-AUC).
  32. Cross-study transfer retention (cross-study mean AUC minus pooled CV AUC).
  33. Early-illness vs. full-cohort discrimination gap across modalities/fusion.
  34. Fusion & sMRI balanced accuracy vs. F1 threshold behavior.
  35. Multi-metric stability (metric spread & CI span) for sMRI and fusion models.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ID = "Anonymized ID"
DEFAULT_OUT = Path("results/figures/summary_comparison")
DEFAULT_CSV_OUT = Path("data/private/summary_comparison_figures")
FUSION_SUMMARY = Path("results/fusion_cognition_fmri/evaluation_summary.json")
SMRI_SUMMARY = Path("results/smri/evaluation_summary.json")
TOTAL_FUSION_SUMMARY = Path("results/total_fusion/evaluation_summary.json")

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREEN, PURPLE, TEAL = "#257de0", "#f47230", "#4d9a63", "#7c5dfa", "#159a9c"

plt.rcParams.update({
    "font.family": ["DejaVu Sans"],
    "font.size": 9.5,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def _pretty_model_name(name: str) -> str:
    mapping = {
        "lr_cognition": "Cognition (LR)",
        "xgb_cognition": "Cognition (XGBoost)",
        "ft_cognition": "Cognition (FT-Transformer)",
        "lr_structure": "T1 (LR)",
        "xgb_structure": "T1 (XGBoost)",
        "lr_smri": "T1 (LR)",
        "xgb_smri": "T1 (XGBoost)",
        "lr_cognition_smri": "Cognition + T1 (LR)",
        "lr_fmri": "fMRI (LR)",
        "xgb_fmri": "fMRI (XGBoost)",
        "lr_fmri_edges": "fMRI connectivity edges (LR)",
        "bnt_fmri": "fMRI connectivity (BNT)",
        "lr_cognition_fmri": "Cognition + fMRI (LR)",
        "late_fusion_cognition_fmri": "Cognition + fMRI (late fusion)",
        "late_fusion_all": "Cognition + T1 + fMRI (late fusion)",
        "total_fusion": "Cognition + T1 + fMRI (fusion)",
        "total_fusion_cognition_fmri_smri": "Cognition + T1 + fMRI (fusion)",
        "late_fusion_total": "Cognition + T1 + fMRI (late fusion)",
    }
    model_name = str(name)
    if model_name in mapping:
        return mapping[model_name]
    for model_key in sorted(mapping, key=len, reverse=True):
        model_name = model_name.replace(model_key, mapping[model_key])
    return model_name.replace("_vs_", " vs ").replace("_", " ")


def _pretty_source_name(name: str) -> str:
    mapping = {
        "cognition_structure": "Cognition + T1",
        "fusion_cognition_fmri": "Cognition + fMRI",
        "fusion_all": "Cognition + T1 + fMRI",
        "cognition_baseline": "Cognition",
        "cognition_ft": "Cognition (FT-Transformer)",
        "structure_baseline": "T1",
        "fmri_baseline": "fMRI",
        "fmri_bnt": "fMRI connectivity (BNT)",
        "fmri_edges": "fMRI connectivity edges",
        "total_fusion": "Cognition + T1 + fMRI",
    }
    source_name = str(name)
    return mapping.get(source_name, source_name.replace("_", " "))


def _compact_model_name(name: str) -> str:
    mapping = {
        "lr_cognition": "Cognition LR",
        "xgb_cognition": "Cognition XGBoost",
        "ft_cognition": "Cognition FT-Transformer",
        "lr_structure": "T1 LR",
        "xgb_structure": "T1 XGBoost",
        "lr_smri": "T1 LR",
        "xgb_smri": "T1 XGBoost",
        "lr_cognition_smri": "Cognition + T1 LR",
        "lr_fmri": "fMRI LR",
        "xgb_fmri": "fMRI XGBoost",
        "lr_fmri_edges": "fMRI edges LR",
        "bnt_fmri": "fMRI BNT",
        "lr_cognition_fmri": "Cognition + fMRI LR",
        "late_fusion_cognition_fmri": "Cognition + fMRI late fusion",
        "late_fusion_all": "Cognition + T1 + fMRI late fusion",
        "total_fusion": "Cognition + T1 + fMRI fusion",
        "total_fusion_cognition_fmri_smri": "Cognition + T1 + fMRI fusion",
        "late_fusion_total": "Cognition + T1 + fMRI late fusion",
    }
    return mapping.get(str(name), _pretty_model_name(name))


def _spread_label_positions(
    values: list[float], lower: float, upper: float, min_gap: float
) -> tuple[list[float], float, float]:
    if not values:
        return [], lower, upper

    required_span = min_gap * (len(values) - 1)
    if required_span > upper - lower:
        midpoint = (upper + lower) / 2
        lower = midpoint - required_span / 2
        upper = midpoint + required_span / 2

    positions_by_index = {}
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    for index, value in ordered:
        position = max(value, lower)
        if positions_by_index:
            previous = max(positions_by_index.values())
            position = max(position, previous + min_gap)
        positions_by_index[index] = position

    ordered_positions = [positions_by_index[index] for index, _ in ordered]
    if ordered_positions[-1] > upper:
        shift = ordered_positions[-1] - upper
        ordered_positions = [position - shift for position in ordered_positions]
    if ordered_positions[0] < lower:
        shift = lower - ordered_positions[0]
        ordered_positions = [position + shift for position in ordered_positions]
    for (index, _), position in zip(ordered, ordered_positions):
        positions_by_index[index] = position

    return [positions_by_index[index] for index in range(len(values))], lower, upper


def _modality_color(model_name: str) -> str:
    return _figure01_modality_color(model_name)


def _figure01_modality_color(model_name: str) -> str:
    m = str(model_name).lower()
    modalities = {
        "cognition": "cognition" in m,
        "t1": "smri" in m or "structure" in m,
        "fmri": "fmri" in m,
    }

    if "fusion" in m or "total" in m:
        return PURPLE
    if sum(modalities.values()) > 1:
        return PURPLE
    if modalities["cognition"]:
        return GREEN
    if modalities["t1"]:
        return TEAL
    if modalities["fmri"]:
        return ORANGE
    return INK_2


def _color_model_ticklabels(ax: plt.Axes, model_names, axis: str = "y") -> None:
    tick_labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for tick_label, model_name in zip(tick_labels, model_names):
        tick_label.set_color(_figure01_modality_color(str(model_name)))


def _discover_summary_paths(repo_root: Path) -> list[Path]:
    found: list[Path] = []
    results_dir = repo_root / "results"
    if results_dir.is_dir():
        found.extend(sorted(results_dir.glob("*/evaluation_summary.json")))
        found.extend(sorted(results_dir.glob("*/*evaluation_summary*.json")))
    explicit_summaries = (
        FUSION_SUMMARY,
        SMRI_SUMMARY,
        TOTAL_FUSION_SUMMARY,
        Path("results/fusion_smri/evaluation_summary.json"),
        Path("results/cognition_fmri_smri/evaluation_summary.json"),
    )
    for rel_path in explicit_summaries:
        candidate = repo_root / rel_path
        if candidate.is_file():
            found.append(candidate)
    if not found:
        found.extend(sorted(Path(p) for p in glob.glob("evaluation_summary*.json")))
        found.extend(sorted(Path(p) for p in glob.glob(str(repo_root / "evaluation_summary*.json"))))
    unique: list[Path] = []
    seen: set[str] = set()
    for p in found:
        rp = str(p.resolve()) if p.exists() else str(p)
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def _load_summaries(paths: list[Path]) -> list[tuple[str, dict]]:
    loaded: list[tuple[str, dict]] = []
    for p in paths:
        if not p.is_file():
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        source_label = p.parent.name if p.parent.name not in ("", ".") else p.stem
        loaded.append((source_label, payload))
    return loaded


def _extract_model_rows(summaries: list[tuple[str, dict]]) -> pd.DataFrame:
    rows: list[dict] = []
    for source, doc in summaries:
        split_hash = str(doc.get("split_hash", ""))
        comparisons = doc.get("comparisons", {})
        if not isinstance(comparisons, dict):
            continue
        for comp_name, comp in comparisons.items():
            if not isinstance(comp, dict):
                continue
            cohort = comp.get("cohort", {})
            n_cohort = cohort.get("n", np.nan)
            qc = comp.get("qc_exclusions", {}).get("not_in_cohort_by_label", {})
            n_excl_0 = qc.get("0", qc.get(0, 0))
            n_excl_1 = qc.get("1", qc.get(1, 0))
            paired = comp.get("paired", {})
            delta_auc = paired.get("delta_auc", np.nan)
            p_val = paired.get("p_value", np.nan)
            models = comp.get("models", {})
            if not isinstance(models, dict):
                continue
            for m_name, m_info in models.items():
                if not isinstance(m_info, dict):
                    continue
                metrics = m_info.get("metrics", {})
                cis = m_info.get("bootstrap_ci", {})
                auc_ci = cis.get("roc_auc", [np.nan, np.nan])
                ba_ci = cis.get("balanced_accuracy", [np.nan, np.nan])
                f1_ci = cis.get("f1", [np.nan, np.nan])
                rows.append({
                    "source": source,
                    "split_hash": split_hash,
                    "comparison": comp_name,
                    "model": m_info.get("model", m_name),
                    "confirmatory": bool(paired.get("confirmatory", False)),
                    "n_cohort": n_cohort,
                    "n_excl_0": n_excl_0,
                    "n_excl_1": n_excl_1,
                    "roc_auc": metrics.get("roc_auc", np.nan),
                    "auc_ci_low": auc_ci[0] if len(auc_ci) > 0 else np.nan,
                    "auc_ci_high": auc_ci[1] if len(auc_ci) > 1 else np.nan,
                    "balanced_accuracy": metrics.get("balanced_accuracy", np.nan),
                    "ba_ci_low": ba_ci[0] if len(ba_ci) > 0 else np.nan,
                    "ba_ci_high": ba_ci[1] if len(ba_ci) > 1 else np.nan,
                    "f1": metrics.get("f1", np.nan),
                    "f1_ci_low": f1_ci[0] if len(f1_ci) > 0 else np.nan,
                    "f1_ci_high": f1_ci[1] if len(f1_ci) > 1 else np.nan,
                    "paired_delta_auc": delta_auc,
                    "paired_p_value": p_val,
                })
    return pd.DataFrame(rows)


def _extract_cross_study_rows(summaries: list[tuple[str, dict]]) -> pd.DataFrame:
    rows: list[dict] = []
    for source, doc in summaries:
        split_hash = str(doc.get("split_hash", ""))
        cross = doc.get("cross_study", {})
        if not isinstance(cross, dict):
            continue
        for comp_name, comp_map in cross.items():
            if not isinstance(comp_map, dict):
                continue
            for model_name, dir_map in comp_map.items():
                if not isinstance(dir_map, dict):
                    continue
                for direction, payload in dir_map.items():
                    if not isinstance(payload, dict):
                        continue
                    metrics = payload.get("metrics", {})
                    cis = payload.get("bootstrap_ci", {})
                    auc_ci = cis.get("roc_auc", [np.nan, np.nan])
                    f1_ci = cis.get("f1", [np.nan, np.nan])
                    tuning = payload.get("tuning_budget", {})
                    rows.append({
                        "source": source,
                        "split_hash": split_hash,
                        "comparison": comp_name,
                        "model": model_name,
                        "direction": direction,
                        "n_train": payload.get("n_train", np.nan),
                        "n_test": payload.get("n_test", np.nan),
                        "roc_auc": metrics.get("roc_auc", np.nan),
                        "auc_ci_low": auc_ci[0] if len(auc_ci) > 0 else np.nan,
                        "auc_ci_high": auc_ci[1] if len(auc_ci) > 1 else np.nan,
                        "balanced_accuracy": metrics.get("balanced_accuracy", np.nan),
                        "f1": metrics.get("f1", np.nan),
                        "f1_ci_low": f1_ci[0] if len(f1_ci) > 0 else np.nan,
                        "f1_ci_high": f1_ci[1] if len(f1_ci) > 1 else np.nan,
                        "inner_folds": tuning.get("inner_folds", np.nan),
                        "n_trials": tuning.get("n_trials", np.nan),
                    })
    return pd.DataFrame(rows)


def _extract_early_rows(summaries: list[tuple[str, dict]]) -> pd.DataFrame:
    rows: list[dict] = []
    for source, doc in summaries:
        early = doc.get("early", {})
        if not isinstance(early, dict):
            continue
        for key, payload in early.items():
            if not isinstance(payload, dict):
                continue
            m_ctrl = payload.get("metrics_against_stated_controls", {})
            rows.append({
                "source": source,
                "early_key": key,
                "model": payload.get("model", key),
                "n_early_patients": payload.get("n_early_patients", np.nan),
                "n_controls": payload.get("n_controls", np.nan),
                "early_sensitivity": payload.get("early_sensitivity", np.nan),
                "early_mean_probability": payload.get("early_mean_probability", np.nan),
                "early_roc_auc": m_ctrl.get("roc_auc", np.nan),
                "early_balanced_accuracy": m_ctrl.get("balanced_accuracy", np.nan),
                "early_f1": m_ctrl.get("f1", np.nan),
            })
    return pd.DataFrame(rows)


def _extract_shuffled_rows(summaries: list[tuple[str, dict]]) -> pd.DataFrame:
    rows: list[dict] = []
    for source, doc in summaries:
        shuf = doc.get("shuffled_label_diagnostic", {})
        if not isinstance(shuf, dict):
            continue
        for comp_name, model_map in shuf.items():
            if not isinstance(model_map, dict):
                continue
            for model_name, val in model_map.items():
                rows.append({
                    "source": source,
                    "comparison": comp_name,
                    "model": model_name,
                    "shuffled_auc": float(val),
                })
    return pd.DataFrame(rows)


def _extract_confound_rows(summaries: list[tuple[str, dict]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    demo_rows: list[dict] = []
    study_rows: list[dict] = []
    ind_rows: list[dict] = []
    for source, doc in summaries:
        conf = doc.get("confounds", {})
        if not isinstance(conf, dict):
            continue
        for comp_name, c_body in conf.items():
            if not isinstance(c_body, dict):
                continue
            demo = c_body.get("demographic", {})
            age_sp = demo.get("age_probability_spearman", {})
            mot_sp = demo.get("motion_probability_spearman", {})
            demo_rows.append({
                "source": source,
                "comparison": comp_name,
                "age_n": age_sp.get("n", np.nan),
                "age_rho": age_sp.get("rho", np.nan),
                "motion_n": mot_sp.get("n", np.nan),
                "motion_rho": mot_sp.get("rho", np.nan),
            })
            st_bal = demo.get("study_balance", {})
            if isinstance(st_bal, dict):
                for study_name, s_info in st_bal.items():
                    if not isinstance(s_info, dict):
                        continue
                    lc = s_info.get("label_counts", {})
                    sc = s_info.get("sex_raw_counts", {})
                    study_rows.append({
                        "source": source,
                        "comparison": comp_name,
                        "study": study_name,
                        "n": s_info.get("n", np.nan),
                        "mean_age": s_info.get("mean_age", np.nan),
                        "n_ctrl": lc.get("0", lc.get(0, np.nan)),
                        "n_pat": lc.get("1", lc.get(1, np.nan)),
                        "sex_1": sc.get("1", sc.get(1, np.nan)),
                        "sex_2": sc.get("2", sc.get(2, np.nan)),
                    })
            c_ind = c_body.get("cognition_indicators", {})
            if isinstance(c_ind, dict):
                for study_name, lbl_map in c_ind.items():
                    if not isinstance(lbl_map, dict):
                        continue
                    for lbl_key, l_info in lbl_map.items():
                        if not isinstance(l_info, dict):
                            continue
                        flags = l_info.get("nonzero_flag_rates", {})
                        if isinstance(flags, dict):
                            for feat, rate in flags.items():
                                ind_rows.append({
                                    "source": source,
                                    "comparison": comp_name,
                                    "study": study_name,
                                    "label": str(lbl_key),
                                    "n_group": l_info.get("n", np.nan),
                                    "indicator": feat,
                                    "flag_rate": float(rate),
                                })
    return pd.DataFrame(demo_rows), pd.DataFrame(study_rows), pd.DataFrame(ind_rows)


def fig01_all_models_auc_forest(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(
        subset=["model"]
    ).sort_values("roc_auc")
    sub.to_csv(csv_dir / "fig01_all_models_auc_forest.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    y = np.arange(len(sub))
    labels = [
        f"{_pretty_model_name(r['model'])} (n={int(r['n_cohort'])})"
        if pd.notna(r["n_cohort"]) else _pretty_model_name(r["model"])
        for _, r in sub.iterrows()
    ]
    for yi, (_, r) in enumerate(sub.iterrows()):
        col = _figure01_modality_color(str(r["model"]))
        ax.plot([r["auc_ci_low"], r["auc_ci_high"]], [yi, yi], color=col, lw=2)
        ax.scatter(r["roc_auc"], yi, color=col, s=60, edgecolor="white", zorder=3)
        high_val = r["auc_ci_high"] if pd.notna(r["auc_ci_high"]) else r["roc_auc"]
        ax.text(high_val + 0.01, yi, f"{r['roc_auc']:.3f}", va="center", fontsize=8.5)
    ax.axvline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_yticks(y, labels)
    _color_model_ticklabels(ax, sub["model"])
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel("Held-out ROC-AUC (95% bootstrap CI)")
    ax.set_title("01. All evaluated models: held-out ROC-AUC comparison", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig01_all_models_auc_forest.png")
    plt.close(fig)


def fig02_multi_metric_dumbbell(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(subset=["model"]).sort_values("roc_auc", ascending=True)
    sub.to_csv(csv_dir / "fig02_multi_metric_dumbbell.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    y = np.arange(len(sub))
    ax.scatter(sub["roc_auc"], y - 0.16, color=BLUE, s=50, label="ROC-AUC")
    ax.scatter(sub["balanced_accuracy"], y, color=GREEN, s=50, label="Balanced Acc")
    ax.scatter(sub["f1"], y + 0.16, color=ORANGE, s=50, label="F1")
    for yi, (_, r) in enumerate(sub.iterrows()):
        vals = [v for v in (r["roc_auc"], r["balanced_accuracy"], r["f1"]) if pd.notna(v)]
        if len(vals) >= 2:
            ax.plot([min(vals), max(vals)], [yi - 0.16, yi + 0.16], color=AXIS, lw=1, zorder=1)
    ax.set_yticks(y, [_pretty_model_name(model) for model in sub["model"]])
    _color_model_ticklabels(ax, sub["model"])
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("Score")
    ax.set_title("02. Multi-metric spread: ROC-AUC vs balanced accuracy vs F1", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig02_multi_metric_dumbbell.png")
    plt.close(fig)


def fig03_modality_ablation_bridge(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    wanted = [
        "lr_smri",
        "lr_fmri",
        "lr_cognition",
        "lr_cognition_fmri",
        "late_fusion_cognition_fmri",
        "total_fusion",
        "total_fusion_cognition_fmri_smri",
        "late_fusion_total",
    ]
    sub = df_models[df_models["model"].isin(wanted)].copy()
    sub["_prio"] = np.where(sub["n_cohort"] == 173, 0, 1)
    sub = sub.sort_values(["_prio", "roc_auc"]).drop_duplicates("model", keep="first").sort_values("roc_auc")
    sub.to_csv(csv_dir / "fig03_modality_ablation_bridge.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(sub))
    ax.plot(x, sub["roc_auc"], color=AXIS, lw=1.5, zorder=1)
    for xi, (_, row) in enumerate(sub.iterrows()):
        ax.scatter(
            xi,
            row["roc_auc"],
            color=_figure01_modality_color(str(row["model"])),
            s=55,
            zorder=3,
        )
    if sub["auc_ci_low"].notna().any() and sub["auc_ci_high"].notna().any():
        ax.fill_between(x, sub["auc_ci_low"], sub["auc_ci_high"], color=BLUE, alpha=0.15)
    for xi, (_, r) in enumerate(sub.iterrows()):
        n_txt = f"n={int(r['n_cohort'])}" if pd.notna(r["n_cohort"]) else "n=NA"
        ax.text(xi, r["roc_auc"] + 0.025, f"{r['roc_auc']:.3f} ({n_txt})", ha="center", fontsize=8.0)
    xtick_labels = [
        _pretty_model_name(model).replace(" + ", " +\n")
        for model in sub["model"]
    ]
    ax.set_xticks(x, xtick_labels)
    _color_model_ticklabels(ax, sub["model"], axis="x")
    ax.set_ylim(0.45, 1.04)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("03. Modality bridge: sMRI, fMRI, cognition, joint LR, late & total fusion", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig03_modality_ablation_bridge.png")
    plt.close(fig)


def fig04_fmri_representation_chart(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    fmri_models = [
        "lr_smri",
        "xgb_smri",
        "lr_fmri",
        "xgb_fmri",
        "lr_fmri_edges",
        "bnt_fmri",
        "total_fusion",
    ]
    sub = df_models[df_models["model"].isin(fmri_models)].drop_duplicates("model").sort_values("roc_auc")
    sub.to_csv(csv_dir / "fig04_fmri_representation_chart.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    y = np.arange(len(sub))
    repr_tag = {
        "lr_smri": "sMRI LR",
        "xgb_smri": "sMRI XGB",
        "lr_fmri": "28-net LR",
        "xgb_fmri": "28-net XGB",
        "lr_fmri_edges": "19.9k-edge LR",
        "bnt_fmri": "19.9k-edge BNT",
        "total_fusion": "All-modal fusion",
    }
    cols = [_modality_color(str(m)) for m in sub["model"]]
    ax.barh(y, sub["roc_auc"], color=cols, height=0.58)
    for yi, (_, r) in enumerate(sub.iterrows()):
        ax.text(r["roc_auc"] + 0.012, yi, f"{r['roc_auc']:.3f}", va="center", fontsize=9)
    ax.axvline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_yticks(y, [
        f"{_pretty_model_name(r['model'])} [{repr_tag.get(r['model'], '')}]"
        for _, r in sub.iterrows()
    ])
    _color_model_ticklabels(ax, sub["model"])
    ax.set_xlim(0.4, 0.92)
    ax.set_xlabel("Held-out ROC-AUC")
    ax.set_title("04. Structural & functional representations vs total fusion", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig04_fmri_representation_chart.png")
    plt.close(fig)


def fig05_complexity_vs_auc(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(subset=["model"]).copy()
    complexity_map = {
        "lr_smri": 1.0,
        "lr_fmri": 1.2,
        "lr_cognition": 1.5,
        "lr_cognition_fmri": 2.0,
        "late_fusion_cognition_fmri": 2.35,
        "lr_fmri_edges": 2.6,
        "xgb_smri": 3.2,
        "xgb_fmri": 3.5,
        "xgb_cognition": 4.0,
        "ft_cognition": 5.0,
        "bnt_fmri": 5.5,
        "total_fusion": 6.0,
        "total_fusion_cognition_fmri_smri": 6.2,
        "late_fusion_total": 6.0,
    }
    sub["complexity_rank"] = sub["model"].map(complexity_map).fillna(3.0)
    sub.to_csv(csv_dir / "fig05_complexity_vs_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    rows = list(sub.iterrows())
    label_positions, _, _ = _spread_label_positions(
        [float(row["roc_auc"]) for _, row in rows], 0.42, 1.0, 0.028
    )
    for (_, r), label_y in zip(rows, label_positions):
        col = _modality_color(str(r["model"]))
        ci_low = r["auc_ci_low"] if pd.notna(r["auc_ci_low"]) else r["roc_auc"]
        ci_high = r["auc_ci_high"] if pd.notna(r["auc_ci_high"]) else r["roc_auc"]
        ax.errorbar(
            r["complexity_rank"], r["roc_auc"],
            yerr=[[max(0.0, r["roc_auc"] - ci_low)], [max(0.0, ci_high - r["roc_auc"])]],
            fmt="o", color=col, capsize=3, markersize=7
        )
        ax.annotate(
            _compact_model_name(r["model"]),
            xy=(r["complexity_rank"], r["roc_auc"]),
            xytext=(r["complexity_rank"] + 0.12, label_y),
            textcoords="data",
            fontsize=7.8,
            va="center",
            color=col,
            arrowprops=dict(
                arrowstyle="-", color=col, lw=0.8, shrinkA=2, shrinkB=4
            ),
        )
    ax.axhline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0.42, 1.0)
    ax.set_xlabel("Model & feature-space complexity tier (ordinal)")
    ax.set_ylabel("Held-out ROC-AUC")
    ax.set_title("05. Model complexity vs held-out discrimination", loc="left")
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig05_complexity_vs_auc.png")
    plt.close(fig)


def fig06_paired_delta_auc(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    paired_df = df_models.drop_duplicates(subset=["source", "comparison", "paired_delta_auc", "paired_p_value"]).copy()
    paired_df = paired_df.dropna(subset=["paired_delta_auc"]).sort_values("paired_delta_auc")
    paired_df.to_csv(csv_dir / "fig06_paired_delta_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(paired_df))
    cols = [GREEN if d >= 0 else ORANGE for d in paired_df["paired_delta_auc"]]
    ax.barh(y, paired_df["paired_delta_auc"], color=cols, height=0.55)
    ax.axvline(0, color=INK, lw=1)
    for yi, (_, r) in enumerate(paired_df.iterrows()):
        d = r["paired_delta_auc"]
        p = r["paired_p_value"]
        offset = 0.005 if d >= 0 else -0.005
        ha = "left" if d >= 0 else "right"
        confirmatory = "confirmatory" if r["confirmatory"] else "exploratory"
        p_txt = f"{p:.4f}" if pd.notna(p) else "NA"
        ax.text(d + offset, yi, f"{d:+.3f} (p={p_txt}, {confirmatory})", va="center", ha=ha, fontsize=8.2)
    ax.set_yticks(y, [
        f"{_pretty_model_name(r['comparison'])} [{_pretty_source_name(r['source'])}]"
        for _, r in paired_df.iterrows()
    ])
    _color_model_ticklabels(ax, paired_df["comparison"])
    ax.set_xlim(-0.27, 0.14)
    ax.set_xlabel("Paired Delta ROC-AUC (second - first model)")
    ax.set_title("06. Paired model differences (Delta AUC and p-values)", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig06_paired_delta_auc.png")
    plt.close(fig)


def fig07_ci_width_comparison(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(subset=["model"]).copy()
    sub["auc_ci_width"] = sub["auc_ci_high"] - sub["auc_ci_low"]
    sub["ba_ci_width"] = sub["ba_ci_high"] - sub["ba_ci_low"]
    sub["f1_ci_width"] = sub["f1_ci_high"] - sub["f1_ci_low"]
    sub = sub.dropna(subset=["auc_ci_width"]).sort_values("auc_ci_width")
    sub.to_csv(csv_dir / "fig07_ci_width_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(sub))
    ax.scatter(sub["auc_ci_width"], y - 0.15, color=BLUE, s=45, label="ROC-AUC CI width")
    ax.scatter(sub["ba_ci_width"], y, color=GREEN, s=45, label="Bal. Acc CI width")
    ax.scatter(sub["f1_ci_width"], y + 0.15, color=ORANGE, s=45, label="F1 CI width")
    ax.set_yticks(y, [
        f"{_pretty_model_name(r['model'])} (n={int(r['n_cohort'])})"
        if pd.notna(r["n_cohort"]) else _pretty_model_name(r["model"])
        for _, r in sub.iterrows()
    ])
    _color_model_ticklabels(ax, sub["model"])
    ax.set_xlabel("95% Bootstrap CI span (high - low)")
    ax.set_title("07. Estimation uncertainty across cohorts and metrics", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig07_ci_width_comparison.png")
    plt.close(fig)


def fig08_cross_study_slopegraph(df_cross: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_cross.drop_duplicates(subset=["model", "direction"])
    piv = sub.pivot_table(index="model", columns="direction", values="roc_auc").dropna()
    piv.to_csv(csv_dir / "fig08_cross_study_slopegraph.csv")
    c1, c2 = "COBRE_to_BrainGluSchi", "BrainGluSchi_to_COBRE"
    fig, (overview_ax, detail_ax) = plt.subplots(
        1,
        2,
        figsize=(11.8, 5.2),
        gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.72},
    )
    fig.subplots_adjust(left=0.30, right=0.98, bottom=0.12, top=0.84)
    if c1 in piv.columns and c2 in piv.columns:
        def spread_end_labels(entries: list[tuple], lower: float, upper: float) -> tuple[list[tuple], float, float]:
            if not entries:
                return [], lower, upper
            entries = sorted(entries, key=lambda entry: entry[0])
            gap = (upper - lower) * 0.05
            needed_span = gap * (len(entries) - 1)
            if needed_span > upper - lower:
                midpoint = (upper + lower) / 2
                lower = midpoint - needed_span / 2
                upper = midpoint + needed_span / 2

            positions = []
            for value, *_ in entries:
                position = max(value, lower)
                if positions:
                    position = max(position, positions[-1] + gap)
                positions.append(position)
            if positions[-1] > upper:
                shift = positions[-1] - upper
                positions = [position - shift for position in positions]
            if positions[0] < lower:
                shift = lower - positions[0]
                positions = [position + shift for position in positions]
            return [
                (*entry, position)
                for entry, position in zip(entries, positions)
            ], lower, upper

        model_names = piv.index.to_series().astype(str)
        late_fusion_all = model_names.str.contains(
            "late_fusion_all", case=False, regex=False
        )
        cognition = piv.loc[
            model_names.str.contains("cognition|fusion", case=False)
            & ~late_fusion_all
        ]
        other_models = piv.drop(index=cognition.index)
        x = np.array([0, 1])

        other_end_labels = []
        for model, row in other_models.iterrows():
            col = _figure01_modality_color(str(model))
            overview_ax.plot(
                x, [row[c1], row[c2]], marker="o", color=col, alpha=0.8, lw=1.8,
                label=_pretty_model_name(model),
            )
            other_end_labels.append((float(row[c2]), model))

        other_end_labels.sort()
        min_label_gap = 0.018
        placed_labels = []
        for value, model in other_end_labels:
            label_y = value
            if placed_labels and label_y - placed_labels[-1][2] < min_label_gap:
                label_y = placed_labels[-1][2] + min_label_gap
            placed_labels.append((value, model, label_y))

        for _, model, label_y in placed_labels:
            overview_ax.text(
                1.04, label_y, _pretty_model_name(model),
                ha="left", va="center", fontsize=7.5,
                color=_figure01_modality_color(str(model)),
            )

        if not cognition.empty:
            mean_auc = cognition[[c1, c2]].mean()
            min_auc = cognition[[c1, c2]].min()
            max_auc = cognition[[c1, c2]].max()
            overview_ax.fill_between(
                x, [min_auc[c1], min_auc[c2]], [max_auc[c1], max_auc[c2]],
                color=BLUE, alpha=0.16, label="Cognition/fusion\nmodel range",
            )
            overview_ax.plot(
                x, [mean_auc[c1], mean_auc[c2]], marker="o", color=BLUE, lw=2.8,
                label="Cognition/fusion\nmodels (mean)",
            )

            end_labels = []
            for model, row in cognition.iterrows():
                color = _figure01_modality_color(str(model))
                detail_ax.plot(
                    x,
                    [row[c1], row[c2]],
                    color=color,
                    lw=1.8,
                )
                detail_ax.scatter(
                    [1],
                    [row[c2]],
                    color=color,
                    s=36,
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
                end_labels.append((float(row[c2]), model, color))

            low = float(cognition[[c1, c2]].to_numpy().min())
            high = float(cognition[[c1, c2]].to_numpy().max())
            padding = max((high - low) * 0.25, 0.005)
            detail_lower = max(0.45, low - padding)
            detail_upper = min(1.0, high + padding)
            placed_labels, detail_lower, detail_upper = spread_end_labels(
                end_labels, detail_lower, detail_upper
            )
            detail_ax.set_ylim(detail_lower, detail_upper)

            for value, model, color, label_y in placed_labels:
                detail_ax.plot(
                    [1.0, 1.04], [value, label_y],
                    color=INK_2, lw=0.8, zorder=2
                )
                detail_ax.text(
                    1.05,
                    label_y,
                    _pretty_model_name(model),
                    ha="left",
                    va="center",
                    fontsize=7.5,
                    color=color,
                    clip_on=False,
                    zorder=3,
                )
        else:
            detail_ax.text(0.5, 0.5, "No cognition/fusion models", ha="center", va="center",
                           transform=detail_ax.transAxes)
            detail_ax.set_ylim(0.45, 1.0)

    for ax in (overview_ax, detail_ax):
        ax.axhline(0.5, color=AXIS, lw=1, ls="--")
        ax.set_xticks(
            [0, 1],
            ["Train COBRE\nTest BrainGluSchi", "Train BrainGluSchi\nTest COBRE"],
        )
        ax.set_xlim(-0.1, 1.75 if ax is detail_ax else 1.2)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylabel("Cross-study ROC-AUC")
        ax.grid(axis="y", color=GRID, lw=0.8)
        _style(ax)

    overview_ax.set_ylim(0.47, 0.93)
    overview_ax.set_title("Overview: cognition/fusion mean and range", loc="left")
    legend_handles, legend_labels = overview_ax.get_legend_handles_labels()
    fig.legend(
        legend_handles,
        legend_labels,
        frameon=False,
        fontsize=7.5,
        loc="center left",
        bbox_to_anchor=(0.02, 0.5),
        borderaxespad=0,
    )
    detail_ax.set_title("Cognition & fusion models (zoom)", loc="left")
    fig.suptitle("08. Bidirectional cross-study transfer", x=0.30, ha="left", fontweight="bold")
    fig.savefig(out_dir / "fig08_cross_study_slopegraph.png")
    plt.close(fig)


def fig09_cross_vs_pooled_auc(df_models: pd.DataFrame, df_cross: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    pooled = df_models.groupby("model", as_index=False)["roc_auc"].mean().rename(columns={"roc_auc": "pooled_auc"})
    x_mean = df_cross.groupby("model", as_index=False)["roc_auc"].mean().rename(columns={"roc_auc": "cross_study_mean_auc"})
    merged = pooled.merge(x_mean, on="model", how="inner").sort_values("pooled_auc")
    merged.to_csv(csv_dir / "fig09_cross_vs_pooled_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    y = np.arange(len(merged))
    ax.scatter(merged["pooled_auc"], y, color=BLUE, s=60, label="Pooled CV ROC-AUC")
    ax.scatter(merged["cross_study_mean_auc"], y, color=ORANGE, s=60, label="Mean Cross-Study ROC-AUC")
    for yi, (_, r) in enumerate(merged.iterrows()):
        ax.plot([r["cross_study_mean_auc"], r["pooled_auc"]], [yi, yi], color=INK_2, lw=1.4)
    ax.set_yticks(y, [_pretty_model_name(model) for model in merged["model"]])
    for tick_label, model_name in zip(ax.get_yticklabels(), merged["model"]):
        tick_label.set_color(_figure01_modality_color(str(model_name)))
        tick_label.set_fontweight("bold")
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("09. Pooled held-out ROC-AUC vs mean cross-study transfer", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig09_cross_vs_pooled_auc.png")
    plt.close(fig)


def fig10_cross_study_f1_vs_auc(df_cross: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_cross.drop_duplicates(subset=["model", "direction"])
    sub.to_csv(csv_dir / "fig10_cross_study_f1_vs_auc.csv", index=False)
    fig, (overview_ax, cobre_ax, brain_ax) = plt.subplots(
        1,
        3,
        figsize=(15.5, 5.2),
        gridspec_kw={"width_ratios": [1.05, 1.0, 1.0], "wspace": 0.38},
    )
    cognition_mask = sub["model"].astype(str).str.contains("cognition|fusion", case=False)
    directions = (
        ("COBRE_to_BrainGluSchi", cobre_ax, "Train COBRE -> BrainGluSchi"),
        ("BrainGluSchi_to_COBRE", brain_ax, "Train BrainGluSchi -> COBRE"),
    )

    overview_labels = []
    for _, row in sub.iterrows():
        model = str(row["model"])
        direction = str(row["direction"])
        is_cognition = "cognition" in model.lower() or "fusion" in model.lower()
        color = _figure01_modality_color(model)
        marker = "o" if direction == "COBRE_to_BrainGluSchi" else "^"
        overview_ax.scatter(
            row["roc_auc"], row["f1"], marker=marker, color=color, s=60, alpha=0.85
        )
        if not is_cognition and direction == "COBRE_to_BrainGluSchi":
            overview_labels.append((
                float(row["f1"]),
                float(row["roc_auc"]),
                _compact_model_name(model),
                color,
            ))

    label_positions, _, _ = _spread_label_positions(
        [entry[0] for entry in overview_labels], 0.25, 0.92, 0.025
    )
    for (f1, auc, label, color), label_y in zip(overview_labels, label_positions):
        overview_ax.plot(
            [auc, auc + 0.006], [f1, label_y], color=INK_2, lw=0.7, zorder=2
        )
        overview_ax.text(
            auc + 0.008, label_y, label, fontsize=7.2, va="center", color=color
        )

    overview_ax.plot([0.45, 0.95], [0.45, 0.95], color=AXIS, lw=1, ls=":")
    overview_ax.set_xlim(0.45, 0.98)
    overview_ax.set_ylim(0.25, 0.92)
    overview_ax.set_xlabel("Cross-study ROC-AUC")
    overview_ax.set_ylabel("Cross-study F1")
    overview_ax.set_title("All models", loc="left")
    overview_ax.scatter(
        [], [], color=_figure01_modality_color("lr_cognition"),
        marker="o", label="Cognition-only",
    )
    overview_ax.scatter(
        [], [], color=_figure01_modality_color("lr_smri"),
        marker="o", label="T1/sMRI-only",
    )
    overview_ax.scatter(
        [], [], color=_figure01_modality_color("lr_fmri"),
        marker="o", label="fMRI-only",
    )
    overview_ax.scatter(
        [], [], color=_figure01_modality_color("lr_cognition_smri"),
        marker="o", label="Combined modalities",
    )
    overview_ax.scatter([], [], color=INK, marker="o", label="Train COBRE")
    overview_ax.scatter([], [], color=INK, marker="^", label="Train BrainGluSchi")
    overview_ax.legend(frameon=False, fontsize=7.0, loc="upper left", ncol=2)
    overview_ax.grid(color=GRID, lw=0.8)
    _style(overview_ax)

    for direction, ax, title in directions:
        group = sub.loc[
            sub["direction"].eq(direction) & cognition_mask
        ].copy()
        points = []
        for _, row in group.iterrows():
            model = str(row["model"])
            color = _figure01_modality_color(model)
            ax.scatter(row["roc_auc"], row["f1"], color=color, s=60, zorder=3)
            points.append((
                float(row["roc_auc"]),
                float(row["f1"]),
                _pretty_model_name(model),
                color,
            ))

        points.sort(key=lambda point: point[1])
        label_gap = 0.018
        placed = []
        for auc, f1, label, color in points:
            label_y = f1 if not placed else max(f1, placed[-1][2] + label_gap)
            placed.append((auc, f1, label_y, label, color))

        if placed:
            max_label_y = max(point[1] for point in points) + 0.025
            overflow = placed[-1][2] - max_label_y
            if overflow > 0:
                placed = [
                    (auc, f1, label_y - overflow, label, color)
                    for auc, f1, label_y, label, color in placed
                ]
            label_x = max(point[0] for point in points) + 0.008
            for auc, f1, label_y, label, color in placed:
                ax.plot(
                    [auc, label_x - 0.002],
                    [f1, label_y],
                    color=color,
                    lw=0.7,
                    alpha=0.75,
                )
                ax.text(
                    label_x,
                    label_y,
                    label,
                    color=color,
                    fontsize=8,
                    va="center",
                )
            min_auc = min(point[0] for point in points)
            max_auc = max(point[0] for point in points)
            min_f1 = min(min(point[1] for point in points), min(point[2] for point in placed))
            max_f1 = max(max(point[1] for point in points), max(point[2] for point in placed))
            ax.set_xlim(min_auc - 0.015, max_auc + 0.125)
            ax.set_ylim(min_f1 - 0.025, max_f1 + 0.025)
        ax.set_xlabel("Cross-study ROC-AUC")
        ax.set_ylabel("Cross-study F1")
        ax.set_title(title, loc="left")
        ax.grid(color=GRID, lw=0.8)
        _style(ax)

    fig.suptitle(
        "10. Cross-study ranking (ROC-AUC) vs thresholded F1",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.12, top=0.84, wspace=0.38)
    fig.savefig(out_dir / "fig10_cross_study_f1_vs_auc.png")
    plt.close(fig)


def fig11_train_asymmetry_impact(df_cross: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    direction_labels = {
        "BrainGluSchi_to_COBRE": "BrainGluSchi -> COBRE",
        "COBRE_to_BrainGluSchi": "COBRE -> BrainGluSchi",
    }
    sub = df_cross.loc[
        df_cross["direction"].isin(direction_labels),
        ["model", "direction", "roc_auc"],
    ]
    grp = sub.groupby(["model", "direction"], as_index=False)["roc_auc"].mean()
    grp.to_csv(csv_dir / "fig11_train_asymmetry_impact.csv", index=False)
    piv = grp.pivot(index="model", columns="direction", values="roc_auc").dropna(
        subset=list(direction_labels)
    )
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    y = np.arange(len(piv))
    chance_auc = 0.5
    ax.barh(
        y,
        chance_auc - piv["BrainGluSchi_to_COBRE"],
        left=chance_auc,
        height=0.36,
        color=PURPLE,
        label=direction_labels["BrainGluSchi_to_COBRE"],
    )
    ax.barh(
        y,
        piv["COBRE_to_BrainGluSchi"] - chance_auc,
        left=chance_auc,
        height=0.36,
        color=BLUE,
        label=direction_labels["COBRE_to_BrainGluSchi"],
    )
    ax.axvline(chance_auc, color=AXIS, lw=1, ls="--")
    ax.set_yticks(y, [_pretty_model_name(model) for model in piv.index])
    _color_model_ticklabels(ax, piv.index)
    ticks = np.linspace(0, 1, 9)
    tick_labels = [
        f"{(1 - tick) if tick < chance_auc else tick:.3f}".rstrip("0").rstrip(".")
        for tick in ticks
    ]
    ax.set_xticks(ticks, tick_labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cross-study ROC-AUC")
    ax.set_title("11. Cross-study ROC-AUC by transfer direction", loc="left")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.subplots_adjust(right=0.70)
    fig.savefig(out_dir / "fig11_train_asymmetry_impact.png")
    plt.close(fig)


def fig12_tuning_budget_vs_transfer(df_cross: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    directions = ("BrainGluSchi_to_COBRE", "COBRE_to_BrainGluSchi")
    sub = df_cross.loc[
        df_cross["direction"].isin(directions),
        ["model", "direction", "roc_auc"],
    ]
    grouped = sub.groupby(["model", "direction"], as_index=False)["roc_auc"].mean()
    pivoted = grouped.pivot(index="model", columns="direction", values="roc_auc")
    comparison = pivoted.dropna(subset=list(directions)).rename(
        columns={
            "BrainGluSchi_to_COBRE": "braingluschi_to_cobre_roc_auc",
            "COBRE_to_BrainGluSchi": "cobre_to_braingluschi_roc_auc",
        }
    )
    comparison["delta_roc_auc"] = (
        comparison["cobre_to_braingluschi_roc_auc"]
        - comparison["braingluschi_to_cobre_roc_auc"]
    )
    comparison = comparison.sort_values("delta_roc_auc")
    comparison.to_csv(csv_dir / "fig12_tuning_budget_vs_transfer.csv", index_label="model")

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    y = np.arange(len(comparison))
    delta = comparison["delta_roc_auc"]
    colors = [BLUE if value >= 0 else ORANGE for value in delta]
    ax.barh(y, delta, color=colors)
    ax.axvline(0, color=AXIS, lw=1, ls="--")
    ax.set_yticks(y, [_pretty_model_name(model) for model in comparison.index])
    _color_model_ticklabels(ax, comparison.index)
    ax.set_xlabel(
        "Delta ROC-AUC (COBRE -> BrainGluSchi minus BrainGluSchi -> COBRE)"
    )
    ax.set_ylabel("Model")
    ax.set_title("12. Cross-study ROC-AUC difference by model", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig12_tuning_budget_vs_transfer.png")
    plt.close(fig)


def fig13_cross_study_ci_strip(df_cross: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_cross.drop_duplicates(subset=["model", "direction"]).copy()
    sub["label_row"] = sub["model"].map(_pretty_model_name)
    sub = sub.sort_values("roc_auc")
    sub.to_csv(csv_dir / "fig13_cross_study_ci_strip.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    y = np.arange(len(sub))
    direction_colors = {
        "COBRE_to_BrainGluSchi": BLUE,
        "BrainGluSchi_to_COBRE": ORANGE,
    }
    direction_labels = {
        "COBRE_to_BrainGluSchi": "COBRE -> BrainGluSchi",
        "BrainGluSchi_to_COBRE": "BrainGluSchi -> COBRE",
    }
    seen_directions: set[str] = set()
    for yi, (_, r) in enumerate(sub.iterrows()):
        direction = str(r["direction"])
        color = direction_colors.get(direction, AXIS)
        label = direction_labels.get(direction, direction) if direction not in seen_directions else None
        ci_low = r["auc_ci_low"] if pd.notna(r["auc_ci_low"]) else r["roc_auc"]
        ci_high = r["auc_ci_high"] if pd.notna(r["auc_ci_high"]) else r["roc_auc"]
        ax.plot(
            [ci_low, ci_high],
            [yi, yi],
            color=color,
            lw=1.8,
            label=label,
        )
        ax.scatter(r["roc_auc"], yi, color=color, s=45, zorder=3)
        seen_directions.add(direction)
        n_txt = f"n={int(r['n_test'])}" if pd.notna(r["n_test"]) else "n=NA"
        ax.text(ci_high + 0.01, yi, f"{r['roc_auc']:.2f} ({n_txt})", va="center", fontsize=7.5)
    ax.axvline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_yticks(y, sub["label_row"])
    for tick_label, model_name in zip(ax.get_yticklabels(), sub["model"]):
        tick_label.set_color(_figure01_modality_color(str(model_name)))
        tick_label.set_fontweight("bold")
    ax.set_xlim(0.35, 1.08)
    ax.set_xlabel("Cross-study ROC-AUC (95% CI & test n)")
    ax.set_title("13. Cross-study transfer intervals across test cohort sizes", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
    )
    _style(ax)
    fig.savefig(out_dir / "fig13_cross_study_ci_strip.png")
    plt.close(fig)


def fig14_early_vs_full_auc(df_models: pd.DataFrame, df_early: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    full_m = df_models.groupby("model", as_index=False)["roc_auc"].mean().rename(columns={"roc_auc": "full_auc"})
    early_m = df_early.groupby("model", as_index=False)["early_roc_auc"].mean()
    merged = full_m.merge(early_m, on="model", how="inner").sort_values("full_auc")
    merged.to_csv(csv_dir / "fig14_early_vs_full_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    y = np.arange(len(merged))
    ax.scatter(merged["full_auc"], y, color=BLUE, s=60, label="Full cohort ROC-AUC")
    ax.scatter(merged["early_roc_auc"], y, color=ORANGE, s=60, label="Early Sz vs Ctrl ROC-AUC")
    for yi, (_, r) in enumerate(merged.iterrows()):
        ax.plot([r["early_roc_auc"], r["full_auc"]], [yi, yi], color=INK_2, lw=1.3)
    ax.axvline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_yticks(y, [_pretty_model_name(model) for model in merged["model"]])
    _color_model_ticklabels(ax, merged["model"])
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("14. Early-illness subgroup ROC-AUC vs overall cohort ROC-AUC", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig14_early_vs_full_auc.png")
    plt.close(fig)


def fig15_early_sensitivity_and_prob(df_early: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_early.drop_duplicates(subset=["model"]).sort_values("early_sensitivity")
    sub.to_csv(csv_dir / "fig15_early_sensitivity_and_prob.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    y = np.arange(len(sub))
    ax.scatter(sub["early_sensitivity"], y - 0.14, color=ORANGE, s=55, label="Early sensitivity")
    ax.scatter(sub["early_mean_probability"], y + 0.14, color=BLUE, s=55, label="Early mean probability")
    ax.set_yticks(y, [
        f"{_pretty_model_name(r['model'])} (n={int(r['n_early_patients'])})"
        if pd.notna(r["n_early_patients"]) else _pretty_model_name(r["model"])
        for _, r in sub.iterrows()
    ])
    _color_model_ticklabels(ax, sub["model"])
    ax.set_xlim(0.15, 0.95)
    ax.set_xlabel("Rate / probability on Early Sz patients")
    ax.set_title("15. Early-illness sensitivity and mean predicted patient probability", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig15_early_sensitivity_and_prob.png")
    plt.close(fig)


def fig16_early_bal_acc_f1(df_early: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_early.drop_duplicates(subset=["model"]).sort_values("early_balanced_accuracy")
    sub.to_csv(csv_dir / "fig16_early_bal_acc_f1.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    y = np.arange(len(sub))
    ax.barh(y - 0.16, sub["early_balanced_accuracy"], height=0.32, color=GREEN, label="Balanced accuracy")
    ax.barh(y + 0.16, sub["early_f1"], height=0.32, color=PURPLE, label="F1 score")
    ax.axvline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_yticks(y, [_pretty_model_name(model) for model in sub["model"]])
    _color_model_ticklabels(ax, sub["model"])
    ax.set_xlim(0.2, 0.95)
    ax.set_xlabel("Score vs stated controls")
    ax.set_title("16. Early-illness balanced accuracy and F1 across models", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig16_early_bal_acc_f1.png")
    plt.close(fig)


def fig17_early_sample_context(df_early: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_early.drop_duplicates(subset=["source", "n_early_patients", "n_controls"]).copy()
    sub.to_csv(csv_dir / "fig17_early_sample_context.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    y = np.arange(len(sub))
    ax.barh(y - 0.16, sub["n_early_patients"], height=0.32, color=ORANGE, label="Early Sz patients")
    ax.barh(y + 0.16, sub["n_controls"], height=0.32, color=BLUE, label="Reference controls")
    ax.set_yticks(y, [_pretty_source_name(source) for source in sub["source"]])
    _color_model_ticklabels(ax, sub["source"])
    ax.set_xlabel("Participants (n)")
    ax.set_title("17. Early-illness vs control subgroup counts by summary", loc="left")
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig17_early_sample_context.png")
    plt.close(fig)


def fig18_shuffled_label_gate(df_shuf: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_shuf.drop_duplicates(subset=["model"]).sort_values("shuffled_auc")
    sub.to_csv(csv_dir / "fig18_shuffled_label_gate.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(sub))
    cols = [ORANGE if v > 0.52 else BLUE for v in sub["shuffled_auc"]]
    ax.barh(y, sub["shuffled_auc"], color=cols, height=0.6)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.axvline(0.55, color=INK_2, lw=1.2, ls="--")
    ax.text(0.552, len(sub) - 0.5, "0.55 gate", va="top", fontsize=8, color=INK_2)
    ax.set_yticks(y, [_pretty_model_name(model) for model in sub["model"]])
    _color_model_ticklabels(ax, sub["model"])
    ax.set_xlim(0.4, 0.62)
    ax.set_xlabel("Shuffled-label ROC-AUC")
    ax.set_title("18. Shuffled-label diagnostic against 0.55 gate", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig18_shuffled_label_gate.png")
    plt.close(fig)


def fig19_age_motion_correlations(df_demo: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_demo.drop_duplicates(subset=["source", "comparison"]).copy()
    sub.to_csv(csv_dir / "fig19_age_motion_correlations.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    y = np.arange(len(sub))
    ax.scatter(sub["age_rho"], y - 0.14, color=BLUE, s=55, label="Age Spearman rho")
    valid_m = sub["motion_rho"].notna()
    ax.scatter(sub.loc[valid_m, "motion_rho"], y[valid_m.to_numpy()] + 0.14, color=ORANGE, s=55, label="Motion Spearman rho")
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, [
        f"{_pretty_model_name(r['comparison'])} [{_pretty_source_name(r['source'])}]"
        for _, r in sub.iterrows()
    ])
    _color_model_ticklabels(ax, sub["comparison"])
    ax.set_xlim(-0.15, 0.35)
    ax.set_xlabel("Spearman correlation with predicted probability")
    ax.set_title("19. Age and head-motion correlations with predicted risk", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig19_age_motion_correlations.png")
    plt.close(fig)


def fig20_cohort_and_qc_exclusions(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(subset=["source", "n_cohort", "n_excl_0", "n_excl_1"]).copy()
    sub["total_excl"] = pd.to_numeric(sub["n_excl_0"], errors="coerce").fillna(0) + pd.to_numeric(sub["n_excl_1"], errors="coerce").fillna(0)
    sub.to_csv(csv_dir / "fig20_cohort_and_qc_exclusions.csv", index=False)
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    y = np.arange(len(sub))
    included = pd.to_numeric(sub["n_cohort"], errors="coerce").fillna(0)
    ax.barh(y, included, height=0.58, color=BLUE, label="Included cohort (n)")
    ax.barh(
        y,
        sub["total_excl"],
        left=included,
        height=0.58,
        color=ORANGE,
        label="Excluded QC/missing (0+1)",
    )
    ytick_labels = [
        f"{_pretty_source_name(r['source'])} (n={int(r['n_cohort'])})"
        if pd.notna(r["n_cohort"]) else f"{_pretty_source_name(r['source'])} (n=NA)"
        for _, r in sub.iterrows()
    ]
    ax.set_yticks(y, ytick_labels)
    _color_model_ticklabels(ax, sub["source"])
    ax.invert_yaxis()
    ax.set_xlabel("Participants")
    ax.set_title("20. Cohort size vs QC/missingness exclusions", loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig20_cohort_and_qc_exclusions.png")
    plt.close(fig)


def fig21_study_demographics_balance(df_study: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_study.drop_duplicates(subset=["source", "study", "n"]).copy()
    sub.to_csv(csv_dir / "fig21_study_demographics_balance.csv", index=False)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18.0, max(8.5, len(sub) * 0.45)),
        sharey=True,
        gridspec_kw={"wspace": 0.28},
    )
    labels = [
        f"{_pretty_source_name(r['source'])} | {r['study']}"
        for _, r in sub.iterrows()
    ]
    y = np.arange(len(sub))
    axes[0].barh(y - 0.17, sub["n_ctrl"], height=0.32, color=BLUE, label="Controls (0)")
    axes[0].barh(y + 0.17, sub["n_pat"], height=0.32, color=ORANGE, label="Patients (1)")
    axes[0].set_yticks(y, labels)
    _color_model_ticklabels(axes[0], sub["source"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Participants")
    axes[0].set_title("Study class balance", loc="left")

    axes[1].barh(y, sub["mean_age"], height=0.55, color=GREEN)
    axes[1].set_xlabel("Mean age (years)")
    axes[1].set_title("Mean age by study & summary", loc="left")

    sex_1 = sub["sex_1"].fillna(0)
    sex_2 = sub["sex_2"].fillna(0)
    axes[2].barh(y, sex_1, height=0.55, color=BLUE, label="Sex/raw code 1")
    axes[2].barh(
        y,
        sex_2,
        left=sex_1,
        height=0.55,
        color=ORANGE,
        label="Sex/raw code 2",
    )
    axes[2].set_xlabel("Participants")
    axes[2].set_title("Raw sex-code counts", loc="left")
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.8)
        _style(ax)
    class_handles, class_labels = axes[0].get_legend_handles_labels()
    sex_handles, sex_labels = axes[2].get_legend_handles_labels()
    fig.legend(
        class_handles + sex_handles,
        class_labels + sex_labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.21, right=0.91, bottom=0.16, top=0.91, wspace=0.28)
    fig.suptitle(
        "21. Study-level class, age, and sex-code balance across summaries",
        x=0.02,
        y=0.98,
        ha="left",
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig21_study_demographics_balance.png")
    plt.close(fig)


def fig22_indicator_heatmap(df_ind: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    if df_ind.empty:
        fig, ax = plt.subplots(figsize=(7.0, 3.5))
        ax.text(0.5, 0.5, "No nonzero cognition indicators in summary", ha="center", va="center")
        _style(ax)
        fig.savefig(out_dir / "fig22_indicator_heatmap.png")
        plt.close(fig)
        return
    df_ind.to_csv(csv_dir / "fig22_indicator_heatmap.csv", index=False)
    top_feats = df_ind.groupby("indicator")["flag_rate"].mean().sort_values(ascending=False).head(12).index
    sub = df_ind[df_ind["indicator"].isin(top_feats)].copy()
    sub["cell"] = sub["study"] + "_lbl" + sub["label"]
    piv = sub.pivot_table(index="indicator", columns="cell", values="flag_rate", aggfunc="mean").fillna(0.0)
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    im = ax.imshow(piv.to_numpy(), cmap="Oranges", aspect="auto", vmin=0, vmax=max(0.1, float(piv.to_numpy().max())))
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(piv.index)), piv.index)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    ax.set_title("22. Nonzero cognitive missing-indicator flag rates", loc="left")
    fig.savefig(out_dir / "fig22_indicator_heatmap.png")
    plt.close(fig)


def fig23_cobre_vs_bgs_indicators(df_ind: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    if df_ind.empty:
        fig, ax = plt.subplots(figsize=(7.0, 3.5))
        ax.text(0.5, 0.5, "No indicator rates to compare across studies", ha="center", va="center")
        _style(ax)
        fig.savefig(out_dir / "fig23_cobre_vs_bgs_indicators.png")
        plt.close(fig)
        return
    piv = df_ind.groupby(["indicator", "study"], as_index=False)["flag_rate"].mean().pivot(index="indicator", columns="study", values="flag_rate").fillna(0.0)
    piv["diff_cobre_minus_bgs"] = piv.get("COBRE", 0.0) - piv.get("BrainGluSchi", 0.0)
    piv = piv.sort_values("diff_cobre_minus_bgs").tail(12)
    piv.to_csv(csv_dir / "fig23_cobre_vs_bgs_indicators.csv")
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    y = np.arange(len(piv))
    ax.barh(y, piv["diff_cobre_minus_bgs"], color=BLUE, height=0.6)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y, piv.index)
    ax.set_xlabel("Mean flag rate difference (COBRE - BrainGluSchi)")
    ax.set_title("23. Study shift in cognitive missing-sentinel rates", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig23_cobre_vs_bgs_indicators.png")
    plt.close(fig)


def fig24_patient_confound_availability(summaries: list[tuple[str, dict]], out_dir: Path, csv_dir: Path) -> None:
    rows = []
    for source, doc in summaries:
        for comp_name, c_body in doc.get("confounds", {}).items():
            po = c_body.get("patient_only", {}) if isinstance(c_body, dict) else {}
            for field in ("medication", "illness_duration"):
                status = po.get(field, {}).get("status", "unknown") if isinstance(po.get(field), dict) else "unknown"
                rows.append({"source": source, "comparison": comp_name, "field": field, "available": 1 if status == "available" else 0, "status": status})
    df = pd.DataFrame(rows)
    df.to_csv(csv_dir / "fig24_patient_confound_availability.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(df))
    cols = [GREEN if v == 1 else ORANGE for v in df["available"]]
    ax.barh(y, np.ones(len(df)), color=cols, height=0.55)
    for yi, (_, r) in enumerate(df.iterrows()):
        ax.text(0.5, yi, str(r["status"]), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y, [
        f"{_pretty_source_name(r['source'])} | {r['field']}"
        for _, r in df.iterrows()
    ])
    _color_model_ticklabels(ax, df["source"])
    ax.set_xticks([])
    ax.set_title("24. Patient-only clinical metadata availability status", loc="left")
    _style(ax)
    fig.savefig(out_dir / "fig24_patient_confound_availability.png")
    plt.close(fig)


def fig25_split_hash_coverage(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.copy()
    sub["short_hash"] = sub["split_hash"].astype(str).str.slice(0, 10)
    grp = sub.groupby(["short_hash", "source"], as_index=False).agg(n_models=("model", "nunique"), n_cohort=("n_cohort", "first"))
    grp.to_csv(csv_dir / "fig25_split_hash_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(grp))
    bar_colors = [
        _figure01_modality_color(str(source))
        for source in grp["source"]
    ]
    ax.bar(x, grp["n_cohort"], width=0.45, color=bar_colors)
    for xi, (_, r) in enumerate(grp.iterrows()):
        n_val = r["n_cohort"] if pd.notna(r["n_cohort"]) else 0.0
        ax.text(xi, n_val + 4, f"{int(r['n_models'])} models", ha="center", fontsize=8.5)
    xtick_labels = [
        f"{r['short_hash']}\n({_pretty_source_name(r['source'])})"
        for _, r in grp.iterrows()
    ]
    ax.set_xticks(x, xtick_labels)
    _color_model_ticklabels(ax, grp["source"], axis="x")
    ax.set_ylabel("Cohort size (n)")
    ax.set_title("25. Split-hash groups, cohort sizes, and evaluated model counts", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig25_split_hash_coverage.png")
    plt.close(fig)


def fig26_cross_summary_consistency(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    unique_models = df_models.drop_duplicates(
        subset=["source", "model", "n_cohort", "roc_auc"]
    )
    counts = unique_models["model"].value_counts()
    dup_models = counts[counts > 1].index.tolist()
    sub = unique_models[unique_models["model"].isin(dup_models)].copy()
    sub.to_csv(csv_dir / "fig26_cross_summary_consistency.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for i, mod in enumerate(dup_models):
        m_df = sub[sub["model"] == mod].sort_values(["roc_auc", "source"])
        count = len(m_df)
        point_x = i + np.linspace(-0.12, 0.12, count)
        label_center = float(np.clip(m_df["roc_auc"].mean(), 0.878, 0.912))
        label_y = label_center + (
            np.arange(count) - (count - 1) / 2
        ) * 0.0036
        for x_point, y_label, (_, r) in zip(point_x, label_y, m_df.iterrows()):
            auc = float(r["roc_auc"])
            n_txt = f"n={int(r['n_cohort'])}" if pd.notna(r["n_cohort"]) else "n=NA"
            label_x = i + 0.18
            label = f"{_pretty_source_name(r['source'])} ({n_txt}, {auc:.3f})"
            model_color = _figure01_modality_color(str(mod))
            ax.scatter(x_point, auc, s=65, color=model_color, zorder=3)
            ax.plot(
                [x_point, label_x - 0.01],
                [auc, y_label],
                color=model_color,
                lw=0.75,
                zorder=2,
            )
            ax.text(
                label_x, y_label, label, fontsize=7.8, va="center",
                ha="left", zorder=4, color=model_color,
            )
    ax.set_xticks(
        range(len(dup_models)),
        [_pretty_model_name(model) for model in dup_models],
    )
    _color_model_ticklabels(ax, dup_models, axis="x")
    ax.set_xlim(-0.4, max(1.0, len(dup_models) + 0.8))
    ax.set_ylim(0.88, 0.92)
    ax.set_ylabel("Held-out ROC-AUC")
    ax.set_title("26. Cross-summary ROC-AUC consistency for shared models", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig26_cross_summary_consistency.png")
    plt.close(fig)


def fig27_delta_auc_volcano(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(subset=["source", "comparison", "paired_delta_auc", "paired_p_value"]).dropna(subset=["paired_delta_auc", "paired_p_value"]).copy()
    sub["neg_log10_p"] = -np.log10(np.clip(sub["paired_p_value"].astype(float), 1e-12, 1.0))
    sub.to_csv(csv_dir / "fig27_delta_auc_volcano.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.scatter(sub["paired_delta_auc"], sub["neg_log10_p"], color=PURPLE, s=70)
    ax.axvline(0, color=AXIS, lw=1, ls="--")
    ax.axhline(-math.log10(0.05), color=ORANGE, lw=1, ls=":", label="p=0.05")
    for _, r in sub.iterrows():
        ax.text(
            r["paired_delta_auc"] + 0.004,
            r["neg_log10_p"],
            f"{_pretty_model_name(r['comparison'])} [{_pretty_source_name(r['source'])}]",
            fontsize=7.5,
            va="center",
            color=_figure01_modality_color(str(r["comparison"])),
        )
    ax.set_xlabel("Paired Delta ROC-AUC")
    ax.set_ylabel("-log10(p-value)")
    ax.set_title("27. Paired Delta AUC vs statistical significance (-log10 p)", loc="left")
    ax.legend(frameon=False)
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig27_delta_auc_volcano.png")
    plt.close(fig)


def fig28_study_class_breakdown(df_study: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_study.drop_duplicates(subset=["source", "study", "n"]).copy()
    sub["slice"] = sub["source"].map(_pretty_source_name) + " | " + sub["study"]
    sub.to_csv(csv_dir / "fig28_study_class_breakdown.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    y = np.arange(len(sub))
    ax.barh(y, sub["n_ctrl"], color=BLUE, height=0.58, label="Controls (0)")
    ax.barh(y, sub["n_pat"], left=sub["n_ctrl"], color=ORANGE, height=0.58, label="Patients (1)")
    ax.set_yticks(y, sub["slice"])
    _color_model_ticklabels(ax, sub["source"])
    ax.set_xlabel("Participants (n)")
    ax.set_title("28. Control vs patient counts across study summaries", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig28_study_class_breakdown.png")
    plt.close(fig)


def fig29_modality_robustness_matrix(df_models: pd.DataFrame, df_cross: pd.DataFrame, df_early: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    m_overall = df_models.groupby("model")["roc_auc"].mean()
    m_cross = df_cross.groupby("model")["roc_auc"].mean()
    m_early = df_early.groupby("model")["early_roc_auc"].mean()
    mat = pd.DataFrame({
        "Overall Held-Out": m_overall,
        "Cross-Study Mean": m_cross,
        "Early Sz vs Ctrl": m_early,
    }).dropna(how="all").sort_values("Overall Held-Out", ascending=False, na_position="last")
    mat.to_csv(csv_dir / "fig29_modality_robustness_matrix.csv")
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=0.4, vmax=0.95, aspect="auto")
    ax.set_xticks(range(len(mat.columns)), mat.columns)
    ax.set_yticks(
        range(len(mat.index)),
        [_pretty_model_name(model) for model in mat.index],
    )
    _color_model_ticklabels(ax, mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5, color="white" if v > 0.72 else INK)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    ax.set_title("29. Robustness matrix: overall, cross-study, and early-illness AUC", loc="left")
    fig.savefig(out_dir / "fig29_modality_robustness_matrix.png")
    plt.close(fig)


def fig30_motion_confound_vs_auc(df_models: pd.DataFrame, df_demo: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    merged = df_models.merge(df_demo, on=["source", "comparison"], how="left").dropna(subset=["motion_rho"])
    merged = merged.drop_duplicates(subset=["model"])
    merged.to_csv(csv_dir / "fig30_motion_confound_vs_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for _, r in merged.iterrows():
        col = _modality_color(str(r["model"]))
        ax.scatter(r["motion_rho"], r["roc_auc"], color=col, s=65)
        ax.text(
            r["motion_rho"] + 0.006,
            r["roc_auc"],
            _pretty_model_name(r["model"]),
            fontsize=8,
            va="center",
            color=col,
        )
    ax.axvline(0, color=AXIS, lw=1, ls="--")
    ax.set_xlabel("Motion-probability Spearman rho")
    ax.set_ylabel("Held-out ROC-AUC")
    ax.set_title("30. Head-motion correlation vs held-out ROC-AUC", loc="left")
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig30_motion_confound_vs_auc.png")
    plt.close(fig)


def fig31_fusion_and_smri_gain_over_baselines(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(subset=["model"]).copy()
    auc_map = dict(zip(sub["model"], sub["roc_auc"]))
    fmri_base = auc_map.get("lr_fmri", np.nan)
    smri_base = auc_map.get("lr_smri", np.nan)
    cog_base = auc_map.get("lr_cognition", np.nan)

    rows = []
    for _, r in sub.iterrows():
        m = str(r["model"])
        auc = r["roc_auc"]
        if pd.isna(auc):
            continue
        if "fusion" in m or "smri" in m or "cognition_fmri" in m:
            rows.append({
                "model": m,
                "roc_auc": auc,
                "gain_vs_lr_fmri": auc - fmri_base if pd.notna(fmri_base) else np.nan,
                "gain_vs_lr_smri": auc - smri_base if pd.notna(smri_base) else np.nan,
                "gain_vs_lr_cognition": auc - cog_base if pd.notna(cog_base) else np.nan,
            })
    gain_df = pd.DataFrame(rows).sort_values("gain_vs_lr_fmri", na_position="first")
    gain_df.to_csv(csv_dir / "fig31_fusion_and_smri_gain_over_baselines.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(gain_df))
    ax.scatter(
        gain_df["gain_vs_lr_fmri"], y - 0.16,
        color=_figure01_modality_color("lr_fmri"), s=55, label="vs fMRI (LR)",
    )
    ax.scatter(
        gain_df["gain_vs_lr_smri"], y,
        color=_figure01_modality_color("lr_smri"), s=55, label="vs T1 (LR)",
    )
    ax.scatter(
        gain_df["gain_vs_lr_cognition"], y + 0.16,
        color=_figure01_modality_color("lr_cognition"), s=55, label="vs Cognition (LR)",
    )
    ax.axvline(0, color=INK, lw=1, ls="--")
    ax.set_yticks(y, [_pretty_model_name(model) for model in gain_df["model"]])
    _color_model_ticklabels(ax, gain_df["model"])
    ax.set_xlabel("ROC-AUC difference (model - baseline)")
    ax.set_title("31. sMRI & fusion discrimination gain over unimodal baselines", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig31_fusion_and_smri_gain_over_baselines.png")
    plt.close(fig)


def fig32_cross_study_transfer_retention(df_models: pd.DataFrame, df_cross: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    pooled = df_models.groupby("model", as_index=False)["roc_auc"].mean().rename(columns={"roc_auc": "pooled_auc"})
    x_mean = df_cross.groupby("model", as_index=False)["roc_auc"].mean().rename(columns={"roc_auc": "cross_auc"})
    merged = pooled.merge(x_mean, on="model", how="inner")
    merged["retention_delta"] = merged["cross_auc"] - merged["pooled_auc"]
    merged = merged.sort_values("retention_delta")
    merged.to_csv(csv_dir / "fig32_cross_study_transfer_retention.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    y = np.arange(len(merged))
    cols = [_modality_color(str(m)) for m in merged["model"]]
    ax.barh(y, merged["retention_delta"], color=cols, height=0.56)
    ax.axvline(0, color=INK, lw=1)
    for yi, (_, r) in enumerate(merged.iterrows()):
        d = r["retention_delta"]
        offset = 0.004 if d >= 0 else -0.004
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, yi, f"{d:+.3f}", va="center", ha=ha, fontsize=8.2)
    ax.set_yticks(y, [_pretty_model_name(model) for model in merged["model"]])
    _color_model_ticklabels(ax, merged["model"])
    ax.set_xlabel("Cross-study mean ROC-AUC minus pooled CV ROC-AUC")
    ax.set_title("32. Cross-study generalization retention relative to pooled CV", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig32_cross_study_transfer_retention.png")
    plt.close(fig)


def fig33_early_vs_full_auc_gap(df_models: pd.DataFrame, df_early: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    full_m = df_models.groupby("model", as_index=False)["roc_auc"].mean().rename(columns={"roc_auc": "full_auc"})
    early_m = df_early.groupby("model", as_index=False)["early_roc_auc"].mean()
    merged = full_m.merge(early_m, on="model", how="inner")
    merged["early_vs_full_delta"] = merged["early_roc_auc"] - merged["full_auc"]
    merged = merged.sort_values("early_vs_full_delta")
    merged.to_csv(csv_dir / "fig33_early_vs_full_auc_gap.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    y = np.arange(len(merged))
    cols = [GREEN if d >= 0 else ORANGE for d in merged["early_vs_full_delta"]]
    ax.barh(y, merged["early_vs_full_delta"], color=cols, height=0.56)
    ax.axvline(0, color=INK, lw=1)
    for yi, (_, r) in enumerate(merged.iterrows()):
        d = r["early_vs_full_delta"]
        offset = 0.004 if d >= 0 else -0.004
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, yi, f"{d:+.3f}", va="center", ha=ha, fontsize=8.2)
    ax.set_yticks(y, [_pretty_model_name(model) for model in merged["model"]])
    _color_model_ticklabels(ax, merged["model"])
    ax.set_xlabel("Early Sz vs Ctrl ROC-AUC minus full cohort ROC-AUC")
    ax.set_title("33. Early-illness subgroup shift vs full cohort discrimination", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig33_early_vs_full_auc_gap.png")
    plt.close(fig)


def fig34_fusion_smri_f1_vs_bal_acc(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(subset=["model"]).dropna(subset=["balanced_accuracy", "f1"]).copy()
    sub.to_csv(csv_dir / "fig34_fusion_smri_f1_vs_bal_acc.csv", index=False)

    modality_colors = sub["model"].map(
        lambda model: _modality_color(str(model))
    )
    fmri_or_t1_mask = modality_colors.isin((ORANGE, TEAL))
    panel_data = [
        (sub.loc[fmri_or_t1_mask], "fMRI and structure models", (0.50, 0.75), (0.43, 0.71)),
        (sub.loc[~fmri_or_t1_mask], "Cognition and fusion models (zoom)", (0.79, 0.92), (0.76, 0.87)),
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.2),
        gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.36},
    )
    label_offsets = {
        "lr_cognition": (-0.008, 0.014, "right"),
        "xgb_cognition": (0.008, 0.009, "left"),
        "lr_cognition_fmri": (0.008, -0.012, "left"),
        "ft_cognition": (0.008, -0.012, "left"),
        "lr_cognition_smri": (0.008, 0.011, "left"),
        "late_fusion_all": (0.008, -0.002, "left"),
        "late_fusion_cognition_fmri": (0.008, -0.018, "left"),
    }
    for ax, (panel, title, xlim, ylim) in zip(axes, panel_data):
        rows = list(panel.iterrows())
        label_positions, y_lower, y_upper = _spread_label_positions(
            [float(row["f1"]) for _, row in rows],
            ylim[0],
            ylim[1],
            0.024,
        )
        for (_, r), label_y in zip(rows, label_positions):
            model = str(r["model"])
            col = _modality_color(model)
            dx, _, ha = label_offsets.get(model, (0.006, 0.006, "left"))
            ax.scatter(r["balanced_accuracy"], r["f1"], color=col, s=65, zorder=3)
            ax.annotate(
                _compact_model_name(model),
                xy=(r["balanced_accuracy"], r["f1"]),
                xytext=(r["balanced_accuracy"] + dx, label_y),
                textcoords="data",
                fontsize=7.8,
                ha=ha,
                va="center",
                color=col,
                arrowprops=dict(
                    arrowstyle="-", color=col, lw=0.8, shrinkA=2, shrinkB=4
                ),
            )
        ax.plot([0.4, 1.0], [0.4, 1.0], color=AXIS, lw=1, ls=":")
        ax.set_xlim(*xlim)
        ax.set_ylim(y_lower, y_upper)
        ax.set_xlabel("Held-out balanced accuracy")
        ax.set_ylabel("Held-out F1 score")
        ax.set_title(title, loc="left")
        ax.grid(color=GRID, lw=0.8)
        _style(ax)
    fig.suptitle(
        "34. Thresholded operating point alignment: balanced accuracy vs F1",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig34_fusion_smri_f1_vs_bal_acc.png")
    plt.close(fig)


def fig35_multi_metric_stability_profile(df_models: pd.DataFrame, out_dir: Path, csv_dir: Path) -> None:
    sub = df_models.drop_duplicates(subset=["model"]).copy()
    sub["metric_range"] = sub[["roc_auc", "balanced_accuracy", "f1"]].max(axis=1) - sub[["roc_auc", "balanced_accuracy", "f1"]].min(axis=1)
    sub["auc_ci_span"] = sub["auc_ci_high"] - sub["auc_ci_low"]
    sub = sub.dropna(subset=["metric_range"]).sort_values("metric_range", ascending=True)
    sub.to_csv(csv_dir / "fig35_multi_metric_stability_profile.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    y = np.arange(len(sub))
    ax.scatter(sub["metric_range"], y - 0.14, color=PURPLE, s=55, label="Cross-metric spread (max-min)")
    valid_ci = sub["auc_ci_span"].notna()
    ax.scatter(sub.loc[valid_ci, "auc_ci_span"], y[valid_ci.to_numpy()] + 0.14, color=TEAL, s=55, label="95% AUC CI width")
    ax.set_yticks(y, [_pretty_model_name(model) for model in sub["model"]])
    _color_model_ticklabels(ax, sub["model"])
    ax.set_xlabel("Score spread / interval width")
    ax.set_title("35. Multi-metric consistency & bootstrap interval width profile", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(out_dir / "fig35_multi_metric_stability_profile.png")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all 35 summary comparison figures.")
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root path.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output PNG directory.")
    parser.add_argument("--csv-dir", type=Path, default=DEFAULT_CSV_OUT, help="Output CSV directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    csv_dir = args.csv_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    paths = _discover_summary_paths(args.repo_root)
    summaries = _load_summaries(paths)

    df_models = _extract_model_rows(summaries)
    df_cross = _extract_cross_study_rows(summaries)
    df_early = _extract_early_rows(summaries)
    df_shuf = _extract_shuffled_rows(summaries)
    df_demo, df_study, df_ind = _extract_confound_rows(summaries)

    fig01_all_models_auc_forest(df_models, out_dir, csv_dir)
    fig02_multi_metric_dumbbell(df_models, out_dir, csv_dir)
    fig03_modality_ablation_bridge(df_models, out_dir, csv_dir)
    fig04_fmri_representation_chart(df_models, out_dir, csv_dir)
    fig05_complexity_vs_auc(df_models, out_dir, csv_dir)
    fig06_paired_delta_auc(df_models, out_dir, csv_dir)
    fig07_ci_width_comparison(df_models, out_dir, csv_dir)
    fig08_cross_study_slopegraph(df_cross, out_dir, csv_dir)
    fig09_cross_vs_pooled_auc(df_models, df_cross, out_dir, csv_dir)
    fig10_cross_study_f1_vs_auc(df_cross, out_dir, csv_dir)
    fig11_train_asymmetry_impact(df_cross, out_dir, csv_dir)
    fig12_tuning_budget_vs_transfer(df_cross, out_dir, csv_dir)
    fig13_cross_study_ci_strip(df_cross, out_dir, csv_dir)
    fig14_early_vs_full_auc(df_models, df_early, out_dir, csv_dir)
    fig15_early_sensitivity_and_prob(df_early, out_dir, csv_dir)
    fig16_early_bal_acc_f1(df_early, out_dir, csv_dir)
    fig17_early_sample_context(df_early, out_dir, csv_dir)
    fig18_shuffled_label_gate(df_shuf, out_dir, csv_dir)
    fig19_age_motion_correlations(df_demo, out_dir, csv_dir)
    fig20_cohort_and_qc_exclusions(df_models, out_dir, csv_dir)
    fig21_study_demographics_balance(df_study, out_dir, csv_dir)
    fig22_indicator_heatmap(df_ind, out_dir, csv_dir)
    fig23_cobre_vs_bgs_indicators(df_ind, out_dir, csv_dir)
    fig24_patient_confound_availability(summaries, out_dir, csv_dir)
    fig25_split_hash_coverage(df_models, out_dir, csv_dir)
    fig26_cross_summary_consistency(df_models, out_dir, csv_dir)
    fig27_delta_auc_volcano(df_models, out_dir, csv_dir)
    fig28_study_class_breakdown(df_study, out_dir, csv_dir)
    fig29_modality_robustness_matrix(df_models, df_cross, df_early, out_dir, csv_dir)
    fig30_motion_confound_vs_auc(df_models, df_demo, out_dir, csv_dir)
    fig31_fusion_and_smri_gain_over_baselines(df_models, out_dir, csv_dir)
    fig32_cross_study_transfer_retention(df_models, df_cross, out_dir, csv_dir)
    fig33_early_vs_full_auc_gap(df_models, df_early, out_dir, csv_dir)
    fig34_fusion_smri_f1_vs_bal_acc(df_models, out_dir, csv_dir)
    fig35_multi_metric_stability_profile(df_models, out_dir, csv_dir)

    print(f"Generated 35 summary comparison figures in {out_dir} and CSVs in {csv_dir}")


if __name__ == "__main__":
    main()
