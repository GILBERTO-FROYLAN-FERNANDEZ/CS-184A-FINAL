"""
Figures for the cognition-only FT-Transformer evaluation.

These figures summarize a 235-person, cognition-only schizophrenia-vs-control
analysis across the COBRE and BrainGluSchi studies using 52 reviewed cognitive
scores. They compare logistic regression, XGBoost, and an FT-Transformer with
held-out, person-level nested cross-validation; additional plots audit study
transfer, illness-stage and demographic subgroups, data quality, feature
importance, and model alternatives. Interpret the results as descriptive and
associative rather than causal, and distinguish held-out estimates from the
separate full-cohort reusable FT-Transformer. The script uses private person-
level inputs only to calculate aggregate statistics, and exports feature names,
group counts, model metrics, confidence intervals, and other ID-free summaries.

Writes PNG figures and JSON metadata to results/figures/cognition/. CSV
summaries are written under data/private/cognition_figures/ and are not
published with the figures.
  1. model_comparison.png
  2. shuffled_label_diagnostic.png
  3. linkage_audit.png
  4. roc_pr_decision_curves.png
  5. ft_probability_distributions.png
  6. cross_study_transfer.png
  7. study_shift_diagnostic.png
  8. subgroup_<model>.png
  9. early_illness.png
 10. cognitive_timing.png
 11. domain_baseline_auc.png
 12. leave_one_domain_out.png
 13. cognitive_profiles.png
 14. cognition_group_differences.png
 15. importance_agreement.png
 16. lr_feature_coefficients.png
 17. cognition_missingness.png
 18. missingness_cooccurrence.png
 19. outlier_panel.png
 20. learning_curve.png

The joblib at results/cognition_ft/CognitiveFTTransformerModel.joblib is also
loaded for its final architecture and fitted threshold; those values describe
the full-cohort reusable model, not the held-out cross-validation estimate.

Run from the repo root after the cognition evaluation:
    python -m src.analysis.cognitive_figures
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import false_discovery_control, ttest_ind
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing.cognition import (
    load_clinical_csv,
    load_raw_cognition,
    retain_first_visit,
)
from src.preprocessing.people import load_demographic_info

ID = "Anonymized ID"
OUT = Path("results/figures/cognition")
CSV_OUT = Path("data/private/cognition_figures")
SUMMARY = Path("results/cognition_ft/evaluation_summary.json")
MODEL_PATH = Path("results/cognition_ft/CognitiveFTTransformerModel.joblib")
COGNITION = Path("data/features/cognition.csv")
COGNITION_MISSINGNESS = Path("data/features/cognition_missingness.csv")

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#4d9a63"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.edgecolor": AXIS, "axes.titlesize": 11,
    "axes.titleweight": "semibold", "figure.dpi": 150, "savefig.bbox": "tight",
})


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def _cohort() -> pd.DataFrame:
    labels = load_demographic_info(Path("data"))["label"]
    frame = pd.read_csv(COGNITION)
    frame["label"] = frame[ID].map(labels)
    return frame.dropna(subset=["label"]).astype({"label": int})


def _load_joblib_metadata() -> dict:
    if not MODEL_PATH.is_file():
        return {}
    try:
        import joblib

        module = importlib.import_module("src.evaluation.CognitiveFTTransformer")
        setattr(sys.modules["__main__"], "CognitiveFTTransformer",
                module.CognitiveFTTransformer)
        pipeline = joblib.load(MODEL_PATH)
        model = pipeline.named_steps["model"]
        return {
            "pipeline": [str(step) for step in pipeline.named_steps],
            "n_blocks": model.n_blocks,
            "d_block": model.d_block,
            "attention_heads": model.attention_n_heads,
            "attention_dropout": model.attention_dropout,
            "ffn_dropout": model.ffn_dropout,
            "learning_rate": model.lr,
            "weight_decay": model.weight_decay,
            "random_state": model.random_state,
            "threshold": model.threshold_,
            "best_epoch": getattr(model, "best_epoch_", None),
        }
    except Exception as error:
        return {"load_error": type(error).__name__}


def figure_model_comparison(summary: dict) -> dict:
    rows = []
    comparison = summary["comparisons"]["cognition_lr_vs_ft"]["models"]
    for name, label in [
        ("lr_cognition", "Logistic regression"),
        ("ft_cognition", "FT-Transformer"),
    ]:
        result = comparison[name]
        low, high = result["bootstrap_ci"]["roc_auc"]
        rows.append((label, result["metrics"]["roc_auc"], low, high))

    xgb = summary["comparisons"]["cognition_xgb_vs_ft"]["models"]["xgb_cognition"]
    low, high = xgb["bootstrap_ci"]["roc_auc"]
    rows.append(("XGBoost", xgb["metrics"]["roc_auc"], low, high))
    rows.sort(key=lambda row: row[1])

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(rows))[::-1]
    for yi, (name, auc, low, high) in zip(y, rows):
        color = BLUE if auc == max(r[1] for r in rows) else "#84b9f3"
        ax.plot([low, high], [yi, yi], color=color, lw=2,
                solid_capstyle="round", zorder=2)
        ax.scatter(auc, yi, s=75, color=color, edgecolor="white",
                   linewidth=2, zorder=3)
        ax.text(high + 0.012, yi, f"{auc:.3f}", va="center",
                fontsize=10, fontweight="semibold" if color == BLUE else "normal")
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.text(0.5, y[-1] - 0.55, "chance", ha="center", fontsize=8.5,
            color=INK_2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(y[-1] - 0.65, y[0] + 0.65)
    ax.set_xlabel("ROC-AUC (95% person-bootstrap CI)")
    ax.set_title("Cognition-only models: patients vs controls (235 people)", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "model_comparison.png")
    plt.close(fig)

    metadata = _load_joblib_metadata()
    (OUT / "ft_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def figure_cross_study(summary: dict) -> None:
    cross = summary["cross_study"]
    names = ["lr_cognition", "xgb_cognition", "ft_cognition"]
    directions = ["COBRE_to_BrainGluSchi", "BrainGluSchi_to_COBRE"]
    pretty = {"lr_cognition": "LR", "xgb_cognition": "XGBoost",
              "ft_cognition": "FT"}

    family = cross["cognition_lr_vs_ft"]
    if "xgb_cognition" not in family:
        family = cross["cognition_xgb_vs_ft"]
    rows = []
    for model in names:
        source = (cross["cognition_lr_vs_ft"].get(model)
                  or cross["cognition_xgb_vs_ft"].get(model))
        if source:
            for direction in directions:
                r = source[direction]
                rows.append((model, direction, r["metrics"]["roc_auc"],
                             r["bootstrap_ci"]["roc_auc"]))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8),
                             gridspec_kw={"wspace": 0.35})
    for ax, direction in zip(axes, directions):
        subset = [r for r in rows if r[1] == direction]
        subset.sort(key=lambda r: r[2])
        y = np.arange(len(subset))[::-1]
        for yi, (model, _, auc, ci) in zip(y, subset):
            ax.plot(ci, [yi, yi], color=BLUE, lw=2)
            ax.scatter(auc, yi, s=65, color=BLUE, edgecolor="white",
                       linewidth=1.5, zorder=3)
            ax.text(ci[1] + 0.012, yi, f"{auc:.3f}", va="center",
                    fontsize=9)
        ax.set_yticks(y, [pretty[r[0]] for r in subset])
        ax.set_xlim(0.45, 1.0)
        ax.axvline(0.5, color=AXIS, lw=1)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_title(direction.replace("_", " \N{RIGHTWARDS ARROW} "), loc="left",
                      fontsize=10)
        ax.set_xlabel("ROC-AUC")
        _style(ax)
        ax.spines["left"].set_visible(False)
    fig.suptitle("Cross-study generalization", x=0.02, y=1.02,
                 ha="left", fontsize=12, fontweight="semibold")
    fig.savefig(OUT / "cross_study_transfer.png")
    plt.close(fig)


def _averaged_predictions() -> pd.DataFrame:
    paths = list(Path("data/private/cognition_ft").glob(
        "predictions_*_ft_cognition.csv"))
    if not paths:
        return pd.DataFrame()
    frame = pd.concat([pd.read_csv(path) for path in paths],
                      ignore_index=True)
    return (frame.groupby([ID, "label", "study"], as_index=False)
            .agg(probability=("probability", "mean"),
                 threshold=("threshold", "mean")))


def figure_probability_distributions() -> None:
    frame = _averaged_predictions()
    if frame.empty:
        return
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                             gridspec_kw={"wspace": 0.32})
    ax = axes[0]
    threshold = float(frame["threshold"].mean())
    for x, label, name, color in [(0, 0, "Controls", BLUE),
                                  (1, 1, "Patients", ORANGE)]:
        values = frame.loc[frame["label"] == label, "probability"].to_numpy()
        jitter = rng.uniform(-0.16, 0.16, len(values))
        ax.scatter(x + jitter, values, s=16, color=color, alpha=0.55,
                   edgecolor="white", linewidth=0.4)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        ax.plot([x - 0.24, x + 0.24], [median, median],
                color=INK, lw=2)
    ax.axhline(threshold, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(1.5, threshold + 0.015, f"mean held-out threshold {threshold:.3f}",
            ha="right", color=INK_2, fontsize=8.5)
    ax.set_xticks([0, 1], ["Controls", "Patients"])
    ax.set_ylabel("Averaged held-out patient probability")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("FT-Transformer probability separation", loc="left")
    _style(ax)

    ax = axes[1]
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (3, 3)))
    y_true = frame["label"].to_numpy()
    prob = frame["probability"].to_numpy()
    fraction_positive, mean_predicted = calibration_curve(
        y_true, prob, n_bins=8, strategy="quantile")
    ax.plot(mean_predicted, fraction_positive, marker="o", color=GREEN,
            lw=2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed patient fraction")
    ax.set_title("Calibration across held-out people", loc="left")
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "ft_probability_distributions.png")
    plt.close(fig)


def figure_early_illness(summary: dict) -> None:
    early = summary["early"]
    models = []
    for key, r in early.items():
        model = r["model"]
        if model not in [m[0] for m in models]:
            models.append((model, r["n_early_patients"], r["n_controls"],
                           r["early_sensitivity"],
                           r["metrics_against_stated_controls"]["roc_auc"]))
    if not models:
        return
    models.sort(key=lambda r: r[4])
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(models))
    for yi, (model, n_early, n_controls, sensitivity, auc) in enumerate(models):
        ax.barh(yi, auc, color=BLUE if model == "ft_cognition" else "#84b9f3",
                height=0.55)
        ax.text(auc + 0.012, yi, f"{auc:.3f}", va="center", fontsize=9)
        ax.text(0.46, yi - 0.28,
                f"sensitivity {sensitivity:.2f}", va="center",
                fontsize=8, color=INK_2)
    ax.set_yticks(y, [m.replace("_cognition", "").upper()
                      if m != "ft_cognition" else "FT-Transformer"
                      for m, *_ in models])
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("ROC-AUC vs 38 BrainGluSchi controls")
    ax.set_title("Early-illness subgroup (24 Early Sz patients)", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "early_illness.png")
    plt.close(fig)


def figure_shuffled_label(summary: dict) -> None:
    gate = summary.get("shuffled_label_gate")
    records: list[tuple[str, float]] = []
    means: dict[str, float] = {}
    if gate:
        for payload in gate.values():
            for model, result in payload["models"].items():
                records.extend(
                    (model, value) for value in result.get("repeat_aucs", [])
                )
                if "mean_auc" in result:
                    means[model] = float(result["mean_auc"])
    else:
        diagnostic = summary.get("shuffled_label_diagnostic", {})
        means = {
            model: float(value)
            for comparison in diagnostic.values()
            for model, value in comparison.items()
        }
    if not records and not means:
        return
    frame = pd.DataFrame(records, columns=["model", "auc"])
    order = ["lr_cognition", "xgb_cognition", "ft_cognition"]
    present = set(frame["model"]) if not frame.empty else set()
    present.update(means)
    order = [name for name in order if name in present]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    rng = np.random.default_rng(11)
    for i, model in enumerate(order):
        values = (frame.loc[frame["model"] == model, "auc"].to_numpy()
                  if not frame.empty else np.array([]))
        color = ORANGE if model == "ft_cognition" else "#84b9f3"
        if len(values):
            jitter = rng.uniform(-0.12, 0.12, len(values))
            ax.scatter(i + jitter, values, s=55, color=color,
                       edgecolor="white", linewidth=1)
            mean = values.mean()
        else:
            mean = means[model]
        ax.plot([i - 0.22, i + 0.22], [mean, mean], color=INK, lw=2)
    ax.axhline(0.55, color=INK_2, lw=1.2, ls=(0, (4, 3)))
    ax.text(len(order) - 0.5, 0.555, "0.55 gate", va="bottom",
            ha="right", fontsize=8.5, color=INK_2)
    ax.axhline(0.5, color=AXIS, lw=1)
    ax.set_xticks(range(len(order)),
                  ["LR" if n == "lr_cognition" else
                   "XGBoost" if n == "xgb_cognition" else "FT"
                   for n in order])
    ax.set_ylabel("Shuffled-label AUC")
    ax.set_ylim(0.38, 0.68)
    title = ("Shuffled-label diagnostic (repeated fits)" if records else
             "Shuffled-label diagnostic (aggregate mean AUC)")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "shuffled_label_diagnostic.png")
    plt.close(fig)


def figure_missingness() -> None:
    frame = _cohort()
    miss = frame.drop(columns=[ID, "label"]).isna().mean().sort_values(
        ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    y = np.arange(len(miss))[::-1]
    ax.barh(y, miss.values * 100, color=BLUE, height=0.72)
    ax.set_yticks(y, miss.index)
    ax.set_xlabel("Missing values (%)")
    ax.set_title("Most incomplete cognitive features", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "cognition_missingness.png")
    plt.close(fig)


def figure_group_differences() -> pd.DataFrame:
    frame = _cohort()
    columns = [c for c in frame.columns
               if c.endswith("_T-Score") or c.endswith("_StandardScore")
               or c == "CPT-IP_T-Score"]
    columns = [c for c in columns if c not in (ID, "label")]
    controls = frame.loc[frame["label"] == 0, columns]
    patients = frame.loc[frame["label"] == 1, columns]

    rows = []
    for column in columns:
        c = controls[column].dropna()
        p = patients[column].dropna()
        if len(c) < 2 or len(p) < 2:
            continue
        test = ttest_ind(p, c, equal_var=False)
        pooled_sd = np.sqrt((p.var(ddof=1) + c.var(ddof=1)) / 2)
        d = (p.mean() - c.mean()) / pooled_sd if pooled_sd else 0.0
        rows.append((column, c.mean(), p.mean(), p.mean() - c.mean(),
                     d, test.pvalue))
    stats = pd.DataFrame(rows, columns=[
        "feature", "controls_mean", "patients_mean", "difference",
        "hedges_like_d", "p"])
    if stats.empty:
        return stats
    stats["q_fdr"] = false_discovery_control(stats["p"].to_numpy())
    stats = stats.sort_values("hedges_like_d")

    top = pd.concat([stats.head(10), stats.tail(10)]).drop_duplicates()
    top = top.sort_values("hedges_like_d")
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    colors = [ORANGE if value > 0 else BLUE
              for value in top["hedges_like_d"]]
    ax.barh(np.arange(len(top)), top["hedges_like_d"], color=colors,
            height=0.72)
    ax.set_yticks(np.arange(len(top)),
                  [name.replace("_", " ") for name in top["feature"]])
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Patient - control standardized mean difference")
    ax.set_title("Descriptive cognitive-score differences", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "cognition_group_differences.png")
    plt.close(fig)
    stats.to_csv(CSV_OUT / "cognition_group_differences.csv", index=False)
    return stats


def figure_lr_coefficients() -> pd.DataFrame:
    frame = _cohort()
    features = [c for c in frame.columns if c not in (ID, "label")]
    X = frame[features]
    y = frame["label"]
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, random_state=0)),
    ])
    search = GridSearchCV(
        pipeline,
        {"model__C": list(np.logspace(-3, 3, 30))},
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
        n_jobs=1,
    )
    search.fit(X, y)
    model = search.best_estimator_.named_steps["model"]
    stats = pd.DataFrame({
        "feature": features,
        "coefficient": model.coef_[0],
    }).sort_values("coefficient")
    top = pd.concat([stats.head(12), stats.tail(12)]).drop_duplicates()
    top = top.sort_values("coefficient")

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    colors = [ORANGE if value > 0 else BLUE for value in top["coefficient"]]
    ax.barh(np.arange(len(top)), top["coefficient"], color=colors, height=0.72)
    ax.set_yticks(np.arange(len(top)),
                  [name.replace("_", " ") for name in top["feature"]])
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Standardized logistic-regression coefficient")
    ax.set_title(
        "Descriptive full-cohort LR coefficients "
        f"(CV-selected C={search.best_params_['model__C']:.4g})",
        loc="left",
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "lr_feature_coefficients.png")
    plt.close(fig)
    stats.to_csv(CSV_OUT / "lr_feature_coefficients.csv", index=False)
    return stats


def _subject_context(cohort: pd.DataFrame) -> pd.DataFrame:
    """Add only aggregate-able demographics and study fields to in-memory rows."""
    demo = load_demographic_info(Path("data"))
    study = pd.read_csv("data/features/cognition_study.csv")
    context = cohort[[ID, "label"]].copy()
    context = context.merge(study[[ID, "study"]], on=ID, how="left")
    context = context.merge(
        demo.reset_index()[[ID, "sex", "age"]], on=ID, how="left"
    )
    context["age_band"] = pd.cut(
        context["age"], [-np.inf, 30, 40, np.inf],
        labels=["<=30", "31-40", "41+"],
    ).astype("string")
    context["sex"] = context["sex"].replace({"1": "Male", "2": "Female"})
    return context


def _subgroup_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in predictions["model"].drop_duplicates():
        frame = predictions[predictions["model"] == model].copy()
        grouping_specs = [
            ("study", ["study"]),
            ("sex", ["sex"]),
            ("age_band", ["age_band"]),
        ]
        for subgroup_name, columns in grouping_specs:
            for _, group in frame.groupby(columns, dropna=False):
                values = group.iloc[0]
                label = str(values[subgroup_name])
                y = group["label"].to_numpy(dtype=int)
                prob = group["probability"].to_numpy(dtype=float)
                threshold = float(group["threshold"].median())
                if len(np.unique(y)) < 2:
                    continue
                pred = prob >= threshold
                auc = roc_auc_score(y, prob)
                sensitivity = pred[y == 1].mean()
                specificity = (~pred[y == 0]).mean()
                rows.append({
                    "model": model,
                    "subgroup": subgroup_name,
                    "level": label,
                    "n": len(group),
                    "n_controls": int((y == 0).sum()),
                    "n_patients": int((y == 1).sum()),
                    "roc_auc": auc,
                    "sensitivity": sensitivity,
                    "specificity": specificity,
                    "threshold": threshold,
                })
    return pd.DataFrame(rows)


def figure_subgroup_performance() -> pd.DataFrame:
    cohort = _cohort()
    context = _subject_context(cohort)

    prediction_frames = []
    for path in sorted(Path("data/private/cognition_ft").glob(
            "predictions*.csv")):
        frame = pd.read_csv(path)
        averaged = (frame.groupby([ID, "label", "model"], as_index=False)
                    .agg(probability=("probability", "mean"),
                         threshold=("threshold", "median")))
        prediction_frames.append(averaged)
    if not prediction_frames:
        return pd.DataFrame()
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions = predictions.merge(
        context[[ID, "study", "sex", "age_band"]], on=ID, how="left")

    # Early/chronic subject type comes from the raw neuropsych/demographic data.
    cobre_demo = load_clinical_csv(
        Path("data/cobre_clinical/1139_Demographics_20261123.csv"))
    bgs_demo = load_clinical_csv(
        Path("data/braingluschi_clinical/2079_Demographics_20261123.csv"))
    subject_type = pd.concat([
        cobre_demo[[ID, "Subject Type"]],
        bgs_demo[[ID, "Subject Type"]],
    ], ignore_index=True).drop_duplicates(ID)
    subject_type["diagnosis_stage"] = np.select(
        [subject_type["Subject Type"].eq("Early Sz"),
         subject_type["Subject Type"].eq("Chronic Sz")],
        ["Early Sz", "Chronic Sz"],
        default="Other",
    )
    people = pd.read_csv("data/features/people.csv")[[ID, "primary_id"]]
    subject_type = subject_type.merge(people, on=ID, how="left")
    subject_type[ID] = subject_type["primary_id"].fillna(
        subject_type[ID])
    subject_type = subject_type.drop(columns="primary_id")
    priority = {"Early Sz": 2, "Chronic Sz": 1, "Other": 0}
    subject_type["_priority"] = subject_type["diagnosis_stage"].map(priority)
    subject_type = (
        subject_type.sort_values("_priority", ascending=False)
        .drop_duplicates(ID)
        .drop(columns="_priority")
    )
    predictions = predictions.merge(
        subject_type[[ID, "diagnosis_stage"]], on=ID, how="left")
    grouping = predictions.groupby(
        ["model", ID, "label", "study", "sex", "age_band",
         "diagnosis_stage"], as_index=False
    ).agg(probability=("probability", "mean"),
          threshold=("threshold", "median"))
    predictions = grouping

    rows = []
    specs = [
        ("study", "study"),
        ("sex", "sex"),
        ("age_band", "age_band"),
    ]
    for model in predictions["model"].drop_duplicates():
        model_frame = predictions[predictions["model"] == model]
        for subgroup, column in specs:
            for level, group in model_frame.groupby(column, dropna=True):
                y = group["label"].to_numpy(dtype=int)
                prob = group["probability"].to_numpy(dtype=float)
                threshold = float(group["threshold"].median())
                if len(np.unique(y)) < 2:
                    continue
                pred = prob >= threshold
                rng = np.random.default_rng(100 + len(rows))
                auc_samples = []
                for _ in range(500):
                    positions = rng.integers(0, len(y), len(y))
                    if len(np.unique(y[positions])) < 2:
                        continue
                    auc_samples.append(roc_auc_score(
                        y[positions], prob[positions]))
                auc_low, auc_high = (
                    np.percentile(auc_samples, [2.5, 97.5])
                    if auc_samples else (np.nan, np.nan)
                )
                rows.append({
                    "model": model, "subgroup": subgroup,
                    "level": str(level), "n": len(group),
                    "n_controls": int((y == 0).sum()),
                    "n_patients": int((y == 1).sum()),
                    "roc_auc": roc_auc_score(y, prob),
                    "sensitivity": float(pred[y == 1].mean()),
                    "specificity": float((~pred[y == 0]).mean()),
                    "roc_auc_ci_low": float(auc_low),
                    "roc_auc_ci_high": float(auc_high),
                })

    # Early Sz and Chronic Sz are patient subgroups. Report each against
    # controls, so the AUC/sensitivity row has a diagnostic reference class.
    for model in predictions["model"].drop_duplicates():
        model_frame = predictions[predictions["model"] == model]
        controls = model_frame[model_frame["label"].eq(0)]
        for stage in ["Early Sz", "Chronic Sz"]:
            patients = model_frame[
                (model_frame["label"].eq(1))
                & (model_frame["diagnosis_stage"].eq(stage))
            ]
            comparison = pd.concat([controls, patients], ignore_index=True)
            y = comparison["label"].to_numpy(dtype=int)
            prob = comparison["probability"].to_numpy(dtype=float)
            threshold = float(comparison["threshold"].median())
            if len(patients) < 2 or len(np.unique(y)) < 2:
                continue
            pred = prob >= threshold
            rng = np.random.default_rng(300 + ("Early" in stage))
            samples = []
            for _ in range(500):
                positions = rng.integers(0, len(y), len(y))
                if len(np.unique(y[positions])) < 2:
                    continue
                samples.append(roc_auc_score(y[positions], prob[positions]))
            auc_low, auc_high = np.percentile(samples, [2.5, 97.5])
            rows.append({
                "model": model,
                "subgroup": "diagnosis_stage",
                "level": stage,
                "n": len(comparison),
                "n_controls": int((y == 0).sum()),
                "n_patients": int((y == 1).sum()),
                "roc_auc": roc_auc_score(y, prob),
                "sensitivity": float(pred[y == 1].mean()),
                "specificity": float((~pred[y == 0]).mean()),
                "roc_auc_ci_low": float(auc_low),
                "roc_auc_ci_high": float(auc_high),
            })

    # Administration Type is a cognitive QC variable, not a model feature.
    cobre, bgs = load_raw_cognition(Path("data"))
    raw_admin = pd.concat([
        cobre[[ID, "Administration Type"]],
        bgs[[ID, "Administration Type"]],
    ], ignore_index=True).drop_duplicates(ID)
    raw_admin = raw_admin.rename(columns={"Administration Type": "administration_type"})
    for model in predictions["model"].drop_duplicates():
        model_frame = predictions[predictions["model"] == model].merge(
            raw_admin, on=ID, how="left")
        for level, group in model_frame.groupby("administration_type", dropna=True):
            y = group["label"].to_numpy(dtype=int)
            prob = group["probability"].to_numpy(dtype=float)
            threshold = float(group["threshold"].median())
            if len(np.unique(y)) < 2:
                continue
            pred = prob >= threshold
            rng = np.random.default_rng(200 + int(level))
            samples = []
            for _ in range(500):
                positions = rng.integers(0, len(y), len(y))
                if len(np.unique(y[positions])) < 2:
                    continue
                samples.append(roc_auc_score(y[positions], prob[positions]))
            auc_low, auc_high = np.percentile(samples, [2.5, 97.5])
            rows.append({
                "model": model, "subgroup": "administration_type",
                "level": f"{int(level)}",
                "n": len(group),
                "n_controls": int((y == 0).sum()),
                "n_patients": int((y == 1).sum()),
                "roc_auc": roc_auc_score(y, prob),
                "sensitivity": float(pred[y == 1].mean()),
                "specificity": float((~pred[y == 0]).mean()),
                "roc_auc_ci_low": float(auc_low),
                "roc_auc_ci_high": float(auc_high),
            })

    stats = pd.DataFrame(rows)
    stats.to_csv(CSV_OUT / "subgroup_performance.csv", index=False)

    for model in stats["model"].drop_duplicates():
        model_stats = stats[stats["model"] == model].copy()
        fig, ax = plt.subplots(figsize=(9.5, 6.0))
        y = np.arange(len(model_stats))[::-1]
        ax.barh(y, model_stats["roc_auc"], color=BLUE, height=0.65)
        ax.errorbar(
            model_stats["roc_auc"], y,
            xerr=[
                model_stats["roc_auc"] - model_stats["roc_auc_ci_low"],
                model_stats["roc_auc_ci_high"] - model_stats["roc_auc"],
            ],
            fmt="none", ecolor=INK_2, capsize=3, lw=1,
        )
        labels = (model_stats["subgroup"] + ": " + model_stats["level"])
        ax.set_yticks(y, labels)
        for yi, (_, row) in zip(y, model_stats.iterrows()):
            ax.text(row["roc_auc"] + 0.012, yi,
                    f"n={row['n']}, sens={row['sensitivity']:.2f}, "
                    f"spec={row['specificity']:.2f}",
                    va="center", fontsize=8)
        ax.axvline(0.5, color=AXIS, lw=1)
        ax.set_xlim(0.45, 1.0)
        ax.set_xlabel("Held-out ROC-AUC")
        ax.set_title(f"{model}: subgroup performance", loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        _style(ax)
        ax.spines["left"].set_visible(False)
        fig.savefig(OUT / f"subgroup_{model}.png")
        plt.close(fig)
    return stats


def _same_split_lr_predictions(
    feature_sets: dict[str, pd.DataFrame],
    *,
    seed_count: int = 3,
    learning_curve_sizes: list[float] | None = None,
) -> pd.DataFrame:
    """Fit fast LR baselines/domain models on the same existing outer splits."""
    splits = pd.read_csv("data/private/cognition_ft/evaluation_splits.csv")
    cohort = _cohort().set_index(ID)
    records = []
    rng = np.random.default_rng(19)
    for set_name, features in feature_sets.items():
        X = features.reindex(cohort.index)
        y = cohort["label"].astype(int)
        for seed in range(seed_count):
            seed_splits = splits[splits["seed"] == seed]
            for fold in sorted(seed_splits["fold"].unique()):
                test_ids = seed_splits.loc[
                    seed_splits["fold"] == fold, ID
                ].tolist()
                train_ids = seed_splits.loc[
                    seed_splits["fold"] != fold, ID
                ].tolist()
                train_ids = [person for person in train_ids if person in X.index]
                test_ids = [person for person in test_ids if person in X.index]
                X_train = X.loc[train_ids]
                y_train = y.loc[train_ids]
                X_test = X.loc[test_ids]
                y_test = y.loc[test_ids]

                sizes = learning_curve_sizes or [1.0]
                for fraction in sizes:
                    if fraction < 1.0:
                        n_keep = max(
                            2,
                            int(round(len(X_train) * fraction)),
                        )
                        keep = rng.choice(
                            len(X_train), size=n_keep, replace=False)
                        X_fit = X_train.iloc[keep]
                        y_fit = y_train.iloc[keep]
                    else:
                        X_fit, y_fit = X_train, y_train
                    pipeline = Pipeline([
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                        ("model", LogisticRegression(
                            C=1.0, max_iter=3000, random_state=seed)),
                    ])
                    pipeline.fit(X_fit, y_fit)
                    prob = pipeline.predict_proba(X_test)[:, 1]
                    threshold = float(np.quantile(prob, 0.5))
                    for person, label, probability in zip(
                            test_ids, y_test.to_numpy(), prob):
                        records.append({
                            "model": set_name, "seed": seed,
                            "fold": fold, "fraction": fraction,
                            "Anonymized ID": person,
                            "label": int(label),
                            "probability": float(probability),
                        })
    frame = pd.DataFrame(records)
    return frame


def figure_domain_and_baseline_auc() -> pd.DataFrame:
    cohort = _cohort().set_index(ID)
    feature_names = [
        c for c in cohort.columns
        if c not in ("label",)
    ]

    domain_prefixes = {
        "Premorbid_IQ": ("WTAR_",),
        "Executive_Fluency": ("FAS_", "Animal_Fluency"),
        "Processing_Speed": ("CPT-IP_", "TMT_A_", "BACS_SC_"),
        "Attention": ("HVLT_", "WMS-III_SS_", "LNS_", "MatricsDomain_Attention"),
        "Working_Memory": ("LNS_", "MatricsDomain_WorkingMemory"),
        "Verbal_Learning": ("HVLT_", "MatricsDomain_VerbalLearning"),
        "Visual_Learning": ("BVMT_", "MatricsDomain_VisualLearning"),
        "Reasoning": ("NAB_Mazes_", "MatricsDomain_Reasoning"),
        "Social_Cognition": ("MSCEIT_", "MatricsDomain_Social"),
    }
    feature_sets = {}
    for domain, prefixes in domain_prefixes.items():
        columns = [
            c for c in feature_names
            if c.startswith(prefixes)
        ]
        if columns:
            feature_sets[domain] = cohort[columns]

    composite = [
        c for c in feature_names
        if c.startswith("MatricsDomain_") and c.endswith("_T-Score")
    ]
    if composite:
        feature_sets["MATRICS_composite"] = cohort[composite]

    # Leave-one-domain-out sets use all 52 columns, excluding each domain family.
    all_features = cohort[feature_names]
    for domain, prefixes in domain_prefixes.items():
        excluded = [
            c for c in feature_names
            if c.startswith(prefixes)
        ]
        remaining = [c for c in feature_names if c not in excluded]
        if remaining:
            feature_sets[f"LOO_{domain}"] = all_features[remaining]

    # Minimal non-cognitive baselines.
    context = _subject_context(cohort.reset_index())
    context = context.set_index(ID)
    feature_sets["Age_only"] = pd.DataFrame(
        {"age": context["age"]}, index=context.index)
    sex_numeric = pd.Series(
        context["sex"].map({"Male": 1, "Female": 0}),
        index=context.index,
        name="sex",
    )
    feature_sets["Age_sex"] = pd.concat([
        pd.DataFrame({"age": context["age"]}, index=context.index),
        sex_numeric,
    ], axis=1)
    feature_sets["Study_only"] = pd.get_dummies(
        context["study"], prefix="study", dtype=int)

    predictions = _same_split_lr_predictions(feature_sets, seed_count=3)
    rows = []
    for (model, fraction), group in predictions.groupby(
            ["model", "fraction"]):
        y = group["label"].to_numpy(dtype=int)
        prob = group["probability"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        auc = roc_auc_score(y, prob)
        rows.append({"model": model, "fraction": fraction,
                     "roc_auc": auc, "n_predictions": len(group)})
    auc_table = pd.DataFrame(rows)
    auc_table.to_csv(CSV_OUT / "domain_leaveout_baselines.csv", index=False)

    domain_rows = auc_table[
        ~auc_table["model"].str.startswith("LOO_")
        & auc_table["model"].isin([
            *domain_prefixes.keys(), "MATRICS_composite",
            "Age_only", "Age_sex", "Study_only",
        ])
    ].sort_values("roc_auc")
    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    y = np.arange(len(domain_rows))[::-1]
    ax.barh(y, domain_rows["roc_auc"], color=BLUE, height=0.68)
    ax.set_yticks(y, [name.replace("_", " ") for name in domain_rows["model"]])
    for yi, auc in zip(y, domain_rows["roc_auc"]):
        ax.text(auc + 0.012, yi, f"{auc:.3f}", va="center", fontsize=8.5)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("Outer-fold logistic-regression ROC-AUC")
    ax.set_title("Single domains and simple baselines", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "domain_baseline_auc.png")
    plt.close(fig)

    loo = auc_table[auc_table["model"].str.startswith("LOO_")].copy()
    loo["domain"] = loo["model"].str.replace("LOO_", "", regex=False)
    loo = loo.sort_values("roc_auc")
    full_auc = auc_table.loc[
        auc_table["model"].eq("MATRICS_composite"), "roc_auc"
    ]
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    y = np.arange(len(loo))[::-1]
    ax.barh(y, loo["roc_auc"], color=ORANGE, height=0.68)
    ax.set_yticks(y, [name.replace("_", " ") for name in loo["domain"]])
    for yi, auc in zip(y, loo["roc_auc"]):
        ax.text(auc + 0.012, yi, f"{auc:.3f}", va="center", fontsize=8.5)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("Outer-fold ROC-AUC after removing each domain")
    ax.set_title("Leave-one-domain-out sensitivity", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "leave_one_domain_out.png")
    plt.close(fig)
    return auc_table


def figure_learning_curve() -> pd.DataFrame:
    cohort = _cohort().set_index(ID)
    features = cohort.drop(columns="label")
    predictions = _same_split_lr_predictions(
        {"Logistic_regression": features},
        seed_count=3,
        learning_curve_sizes=[0.25, 0.50, 0.75, 1.0],
    )
    rows = []
    for (fraction, seed, fold), group in predictions.groupby(
            ["fraction", "seed", "fold"]):
        y = group["label"].to_numpy(dtype=int)
        prob = group["probability"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        splits = pd.read_csv("data/private/cognition_ft/evaluation_splits.csv")
        fold_people = splits[
            (splits["seed"] == seed) & (splits["fold"] != fold)
        ][ID].nunique()
        rows.append({
            "model": "Logistic regression",
            "fraction": fraction,
            "training_people": int(round(fold_people * fraction)),
            "roc_auc": roc_auc_score(y, prob),
        })
    stats = pd.DataFrame(rows)
    stats.to_csv(CSV_OUT / "learning_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for fraction, group in stats.groupby("fraction"):
        ax.scatter([group["training_people"].iloc[0]] * len(group),
                   group["roc_auc"], s=28, color=BLUE, alpha=0.6)
    summary = stats.groupby("training_people")["roc_auc"].agg(
        ["mean", "std"]).reset_index()
    ax.plot(summary["training_people"], summary["mean"],
            color=BLUE, marker="o", lw=2)
    ax.set_xlabel("Training people")
    ax.set_ylabel("Outer-fold ROC-AUC")
    ax.set_ylim(0.45, 1.0)
    ax.set_title("Cognitive LR learning curve", loc="left")
    ax.grid(color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "learning_curve.png")
    plt.close(fig)
    return stats


def figure_study_shift() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = _cohort().merge(
        pd.read_csv("data/features/cognition_study.csv")[[ID, "study"]],
        on=ID,
        how="left",
    )
    controls = frame[frame["label"] == 0].copy()
    feature_names = [
        c for c in controls.columns
        if c not in (ID, "label", "study")
    ]
    X = controls[feature_names]
    y = controls["study"].eq("COBRE").astype(int)
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, random_state=0)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    from sklearn.model_selection import cross_val_predict
    prob = cross_val_predict(
        pipeline, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    auc = roc_auc_score(y, prob)

    differences = []
    for column in feature_names:
        cobre = controls.loc[controls["study"] == "COBRE", column].dropna()
        bgs = controls.loc[controls["study"] == "BrainGluSchi", column].dropna()
        if len(cobre) < 2 or len(bgs) < 2:
            continue
        pooled = np.sqrt((cobre.var(ddof=1) + bgs.var(ddof=1)) / 2)
        d = (cobre.mean() - bgs.mean()) / pooled if pooled else 0.0
        differences.append((column, d))
    shift = pd.DataFrame(differences, columns=["feature", "cobre_minus_bgs_d"])
    shift["absolute_d"] = shift["cobre_minus_bgs_d"].abs()
    shift = shift.sort_values("absolute_d", ascending=False)
    shift.to_csv(CSV_OUT / "control_study_feature_shift.csv", index=False)

    top = shift.head(20).sort_values("cobre_minus_bgs_d")
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    colors = [ORANGE if value > 0 else BLUE
              for value in top["cobre_minus_bgs_d"]]
    ax.barh(np.arange(len(top)), top["cobre_minus_bgs_d"],
            color=colors, height=0.68)
    ax.set_yticks(np.arange(len(top)),
                  [name.replace("_", " ") for name in top["feature"]])
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("COBRE minus BrainGluSchi standardized mean difference")
    ax.set_title(
        f"Control-only study shift (study-classifier CV AUC {auc:.3f})",
        loc="left",
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "study_shift_diagnostic.png")
    plt.close(fig)
    return shift, pd.DataFrame({"study_classifier_auc": [auc],
                                "n_controls": [len(controls)]})


def figure_linkage_audit() -> pd.DataFrame:
    people = pd.read_csv("data/features/people.csv")
    cognition = pd.read_csv("data/features/cognition.csv")
    features = [c for c in cognition.columns if c != ID]
    study = pd.read_csv("data/features/cognition_study.csv")
    frame = cognition.merge(study[[ID, "study"]], on=ID, how="left")
    frame = frame.merge(people[[ID, "person_id"]], on=ID, how="left")
    cobre = frame[frame["study"] == "COBRE"].copy()
    bgs = frame[frame["study"] == "BrainGluSchi"].copy()
    matched = set(zip(
        people.loc[
            people["n_ids"] > 1, "primary_id"
        ].tolist(),
        people.loc[
            people["n_ids"] > 1, "person_id"
        ].tolist(),
    ))

    rows = []
    for _, left in cobre.iterrows():
        left_scores = left[features]
        for _, right in bgs.iterrows():
            jointly = left_scores.notna() & right[features].notna()
            if not jointly.any():
                continue
            fraction = float((
                left_scores[jointly].to_numpy()
                == right[features][jointly].to_numpy()
            ).mean())
            person_match = (
                left["person_id"] == right["person_id"]
                and pd.notna(left["person_id"])
            )
            rows.append({
                "fraction_identical": fraction,
                "matched_pair": bool(person_match),
            })
    audit = pd.DataFrame(rows)
    audit.to_csv(CSV_OUT / "linkage_audit_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for matched_pair, color, label in [
        (True, ORANGE, "Linked pair"),
        (False, BLUE, "Unmatched pair"),
    ]:
        values = audit.loc[
            audit["matched_pair"] == matched_pair,
            "fraction_identical",
        ]
        if len(values):
            ax.hist(values, bins=np.linspace(0, 1, 21),
                    alpha=0.62, color=color, label=label,
                    density=True)
    ax.set_xlabel("Fraction of jointly observed scores exactly identical")
    ax.set_ylabel("Density")
    ax.set_title("Cross-study cognitive linkage audit", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    fig.savefig(OUT / "linkage_audit.png")
    plt.close(fig)
    return audit


def figure_timing_check() -> pd.DataFrame:
    cobre, bgs = load_raw_cognition(Path("data"))
    frames = []
    for study, frame in (("COBRE", cobre), ("BrainGluSchi", bgs)):
        timing = "Days since sub study enrollment" \
            if "Days since sub study enrollment" in frame else \
            "Days since enrollment"
        if timing not in frame:
            continue
        part = frame[[ID, timing]].copy()
        part["study"] = study
        part["timing_days"] = pd.to_numeric(part[timing], errors="coerce")
        frames.append(part[[ID, "study", "timing_days"]])
    timing = pd.concat(frames, ignore_index=True)
    timing = timing.merge(
        load_demographic_info(Path("data")).reset_index()[[ID, "label"]],
        on=ID,
        how="left",
    ).dropna(subset=["label", "timing_days"])

    rows = []
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    positions = []
    labels = []
    position = 0
    for study in ["COBRE", "BrainGluSchi"]:
        for label, name, color in [(0, "Control", BLUE), (1, "Patient", ORANGE)]:
            values = timing.loc[
                (timing["study"] == study) & (timing["label"] == label),
                "timing_days",
            ].dropna()
            positions.append(position)
            labels.append(f"{study}\n{name}")
            ax.boxplot(values, positions=[position], widths=0.65,
                       patch_artist=True,
                       boxprops={"facecolor": color, "alpha": 0.65},
                       medianprops={"color": INK, "linewidth": 1.5},
                       flierprops={"marker": ".", "alpha": 0.35})
            rows.append({
                "study": study, "label": int(label),
                "n": len(values),
                "median_days": float(values.median()) if len(values) else np.nan,
                "mean_days": float(values.mean()) if len(values) else np.nan,
            })
            position += 1
        position += 1
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Days from enrollment to cognitive testing")
    ax.set_title("Cognitive-test timing check", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    stats = pd.DataFrame(rows)
    stats.to_csv(CSV_OUT / "cognitive_timing.csv", index=False)
    fig.savefig(OUT / "cognitive_timing.png")
    plt.close(fig)
    return stats


def _concatenate_heldout_predictions() -> pd.DataFrame:
    frames = []
    for path in sorted(Path("data/private/cognition_ft").glob(
            "predictions*.csv")):
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    return (frame.groupby([ID, "label", "model"], as_index=False)
            .agg(probability=("probability", "mean"),
                 threshold=("threshold", "median")))


def figure_roc_pr_decision_curves() -> pd.DataFrame:
    predictions = _concatenate_heldout_predictions()
    if predictions.empty:
        return pd.DataFrame()
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2),
                             gridspec_kw={"wspace": 0.32})
    colors = {"lr_cognition": BLUE,
              "xgb_cognition": GREEN,
              "ft_cognition": ORANGE}
    for model, group in predictions.groupby("model"):
        y = group["label"].to_numpy(dtype=int)
        prob = group["probability"].to_numpy(dtype=float)
        color = colors.get(model, INK_2)
        fpr, tpr, _ = roc_curve(y, prob)
        precision, recall, _ = precision_recall_curve(y, prob)
        prevalence = y.mean()
        thresholds = np.linspace(0.05, 0.95, 91)
        net_benefit = []
        for threshold in thresholds:
            pred = prob >= threshold
            tp = int((pred & (y == 1)).sum())
            fp = int((pred & (y == 0)).sum())
            benefit = tp / len(y) - fp / len(y) * (
                threshold / (1 - threshold))
            net_benefit.append(max(0.0, benefit))
            rows.append({
                "model": model, "threshold": threshold,
                "net_benefit": benefit,
                "sensitivity": float((pred[y == 1]).mean()),
                "specificity": float((~pred[y == 0]).mean()),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y, pred.astype(int))),
            })
        axes[0].plot(fpr, tpr, color=color, lw=2,
                     label=f"{model.replace('_cognition', '').upper()} "
                           f"(AUC {roc_auc_score(y, prob):.3f})")
        axes[1].plot(recall, precision, color=color, lw=2)
        axes[2].plot(thresholds, net_benefit, color=color, lw=2,
                     label=model.replace("_cognition", "").upper())
    axes[0].plot([0, 1], [0, 1], color=AXIS, lw=1,
                 ls=(0, (3, 3)))
    axes[0].set_xlabel("False-positive rate")
    axes[0].set_ylabel("True-positive rate")
    axes[0].set_title("ROC curves", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curves", loc="left")
    axes[2].set_xlabel("Decision threshold")
    axes[2].set_ylabel("Net benefit")
    axes[2].set_ylim(bottom=0)
    axes[2].set_title("Decision-curve analysis", loc="left")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(color=GRID, lw=0.8)
        _style(ax)
    fig.savefig(OUT / "roc_pr_decision_curves.png")
    plt.close(fig)
    stats = pd.DataFrame(rows)
    stats.to_csv(CSV_OUT / "decision_curve.csv", index=False)
    return stats


def figure_cognitive_profiles() -> pd.DataFrame:
    frame = _cohort()
    frame = frame.merge(
        pd.read_csv("data/features/cognition_study.csv")[[ID, "study"]],
        on=ID,
        how="left",
    )
    cobre_demo = load_clinical_csv(
        Path("data/cobre_clinical/1139_Demographics_20261123.csv"))
    bgs_demo = load_clinical_csv(
        Path("data/braingluschi_clinical/2079_Demographics_20261123.csv"))
    subject_type = pd.concat([
        cobre_demo[[ID, "Subject Type"]],
        bgs_demo[[ID, "Subject Type"]],
    ], ignore_index=True).drop_duplicates(ID)
    subject_type["diagnosis_stage"] = np.select(
        [subject_type["Subject Type"].eq("Early Sz"),
         subject_type["Subject Type"].eq("Chronic Sz")],
        ["Early Sz", "Chronic Sz"],
        default="Other",
    )
    people = pd.read_csv("data/features/people.csv")[[ID, "primary_id"]]
    subject_type = subject_type.merge(people, on=ID, how="left")
    subject_type[ID] = subject_type["primary_id"].fillna(
        subject_type[ID])
    subject_type = subject_type.drop(columns="primary_id")
    priority = {"Early Sz": 2, "Chronic Sz": 1, "Other": 0}
    subject_type["_priority"] = subject_type["diagnosis_stage"].map(priority)
    subject_type = (
        subject_type.sort_values("_priority", ascending=False)
        .drop_duplicates(ID)
        .drop(columns="_priority")
    )
    frame = frame.merge(subject_type, on=ID, how="left")
    frame["profile_group"] = np.select(
        [frame["Subject Type"].eq("Early Sz"),
         frame["Subject Type"].eq("Chronic Sz")],
        ["Early Sz", "Chronic Sz"],
        default="Controls",
    )
    frame.loc[frame["label"] == 0, "profile_group"] = "Controls"

    domain_prefixes = {
        "Premorbid/estimated IQ": ("WTAR_",),
        "Attention/speed": ("TMT_A_", "BACS_SC_", "CPT-IP_",
                            "MatricsDomain_Attention"),
        "Working memory": ("LNS_", "MatricsDomain_WorkingMemory"),
        "Verbal learning": ("HVLT_", "MatricsDomain_VerbalLearning"),
        "Visual learning": ("BVMT_", "MatricsDomain_VisualLearning"),
        "Reasoning": ("NAB_Mazes_", "MatricsDomain_Reasoning"),
        "Social cognition": ("MSCEIT_", "MatricsDomain_Social"),
        "Executive/fluency": ("FAS_", "Animal_Fluency"),
    }
    rows = []
    for domain, prefixes in domain_prefixes.items():
        columns = [
            c for c in frame.columns
            if c.startswith(prefixes)
        ]
        pooled = frame[columns].stack().dropna()
        for group, values in frame.groupby("profile_group"):
            score_values = values[columns].stack().dropna()
            z = ((score_values.mean() - pooled.mean()) /
                 pooled.std(ddof=1) if pooled.std(ddof=1) else 0.0)
            rows.append({
                "domain": domain, "group": group,
                "n_people": values[ID].nunique(),
                "mean_z": z,
            })
    profiles = pd.DataFrame(rows)
    profiles.to_csv(CSV_OUT / "cognitive_profiles.csv", index=False)

    pivot = profiles.pivot(index="domain", columns="group", values="mean_z")
    pivot = pivot.reindex(
        [d for d in domain_prefixes if d in pivot.index])
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    image = ax.imshow(pivot.to_numpy(), cmap="RdBu_r",
                      vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if abs(value) > 0.55 else INK)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    ax.set_title("Cognitive profiles by subject group", loc="left")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(OUT / "cognitive_profiles.png")
    plt.close(fig)
    return profiles


def figure_missingness_cooccurrence() -> pd.DataFrame:
    indicators = pd.read_csv("data/features/cognition_indicators.csv")
    indicator_columns = [
        c for c in indicators.columns
        if c != ID and indicators[c].sum() > 0
    ]
    corr = indicators[indicator_columns].corr().fillna(0)
    if len(corr) > 24:
        variance = indicators[indicator_columns].var().sort_values(
            ascending=False)
        selected = variance.head(24).index.tolist()
        corr = indicators[selected].corr().fillna(0)
    corr.to_csv(
        CSV_OUT / "missingness_cooccurrence.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9.0, 8.0))
    image = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
    labels = [name.replace("__code", " ")
              .replace("9999", "missing")
              .replace("8888", "not applicable")
              for name in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=70, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    ax.set_title("Missing-sentinel co-occurrence", loc="left")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(OUT / "missingness_cooccurrence.png")
    plt.close(fig)
    return corr.reset_index(names="feature")


def figure_importance_agreement() -> pd.DataFrame:
    frame = _cohort()
    features = [c for c in frame.columns if c not in (ID, "label")]
    X = frame[features]
    y = frame["label"]
    lr = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            C=1.0, max_iter=3000, random_state=0)),
    ])
    lr.fit(X, y)
    lr_importance = pd.Series(
        np.abs(lr.named_steps["model"].coef_[0]),
        index=features,
        name="lr_abs_coefficient",
    )

    xgb_importance = pd.Series(0.0, index=features, name="xgb_permutation")
    try:
        from xgboost import XGBClassifier
        xgb = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                random_state=0, n_jobs=1, n_estimators=200,
                max_depth=3, learning_rate=0.05, verbosity=0)),
        ])
        xgb.fit(X, y)
        result = permutation_importance(
            xgb, X, y, scoring="roc_auc", n_repeats=5,
            random_state=0, n_jobs=1,
        )
        xgb_importance = pd.Series(
            result.importances_mean, index=features,
            name="xgb_permutation",
        )
    except (ImportError, Exception) as error:
        print(f"XGBoost importance unavailable: {type(error).__name__}")

    agreement = pd.concat([lr_importance, xgb_importance], axis=1)
    agreement["lr_abs_coefficient"] = agreement[
        "lr_abs_coefficient"].fillna(0)
    agreement["xgb_permutation"] = agreement[
        "xgb_permutation"].clip(lower=0).fillna(0)

    metadata = _load_joblib_metadata()
    ft_importance = pd.Series(0.0, index=features,
                              name="ft_permutation")
    if "load_error" not in metadata:
        try:
            import joblib
            pipeline = joblib.load(MODEL_PATH)
            X_ft = X.rename(
                columns={feature: f"cognition::{feature}"
                         for feature in features}
            )
            result = permutation_importance(
                pipeline, X_ft, y, scoring="roc_auc", n_repeats=3,
                random_state=0, n_jobs=1,
            )
            ft_importance = pd.Series(
                result.importances_mean, index=features,
                name="ft_permutation",
            )
        except Exception as error:
            print(f"FT permutation importance unavailable: "
                  f"{type(error).__name__}: {error}")
    agreement = pd.concat([agreement, ft_importance], axis=1)
    agreement = agreement.fillna(0)
    agreement["xgb_permutation"] = agreement[
        "xgb_permutation"].clip(lower=0)
    agreement["ft_permutation"] = agreement[
        "ft_permutation"].clip(lower=0)
    agreement.reset_index().rename(columns={"index": "feature"}).to_csv(
        CSV_OUT / "importance_agreement.csv", index=False)

    methods = ["lr_abs_coefficient", "xgb_permutation", "ft_permutation"]
    corr = agreement[methods].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    image = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
    labels = ["LR coefficient", "XGBoost permutation", "FT permutation"]
    ax.set_xticks(range(3), labels, rotation=30, ha="right")
    ax.set_yticks(range(3), labels)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", fontsize=10,
                    color="white" if corr.iloc[i, j] > 0.65 else INK)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    ax.set_title("Cross-model feature-importance agreement", loc="left")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(OUT / "importance_agreement.png")
    plt.close(fig)
    return agreement.reset_index(names="feature")


def figure_outlier_panel() -> pd.DataFrame:
    frame = _cohort().merge(
        pd.read_csv("data/features/cognition_study.csv")[[ID, "study"]],
        on=ID,
        how="left",
    )
    features = [c for c in frame.columns
                if c not in (ID, "label", "study")]

    shifts = []
    for feature in features:
        cobre = frame.loc[frame["study"] == "COBRE", feature].dropna()
        bgs = frame.loc[
            frame["study"] == "BrainGluSchi", feature
        ].dropna()
        if len(cobre) < 2 or len(bgs) < 2:
            continue
        pooled = np.sqrt((cobre.var(ddof=1) + bgs.var(ddof=1)) / 2)
        d = (cobre.mean() - bgs.mean()) / pooled if pooled else 0.0
        shifts.append((feature, d))
    shift = pd.DataFrame(shifts, columns=["feature", "difference"])
    selected = (shift.assign(abs_difference=shift["difference"].abs())
                .sort_values("abs_difference", ascending=False)
                .head(12)["feature"].tolist())

    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.0),
                             gridspec_kw={"wspace": 0.45, "hspace": 0.55})
    for ax, feature in zip(axes.flat, selected):
        values = []
        positions = []
        for position, study in enumerate(
                ["COBRE", "BrainGluSchi"], start=1):
            pooled = frame[feature].dropna()
            z = ((frame.loc[
                (frame["study"] == study), feature
            ].dropna() - pooled.mean()) / pooled.std(ddof=1))
            if len(z):
                values.append(z)
                positions.append(position)
        ax.boxplot(values, positions=positions, widths=0.65,
                   patch_artist=True,
                   boxprops={"facecolor": BLUE, "alpha": 0.55},
                   medianprops={"color": INK, "linewidth": 1.2},
                   flierprops={"marker": ".", "alpha": 0.45})
        ax.set_xticks([1, 2], ["COBRE", "BGS"])
        ax.set_title(feature.replace("_", " "), loc="left", fontsize=8)
        ax.axhline(0, color=AXIS, lw=1)
        ax.grid(axis="y", color=GRID, lw=0.7)
        _style(ax)
    fig.suptitle(
        "Largest study-level outlier/shift panel (pooled-score z)",
        x=0.02, y=1.01, ha="left", fontsize=12,
        fontweight="semibold",
    )
    fig.savefig(OUT / "outlier_panel.png")
    plt.close(fig)
    shift.to_csv(CSV_OUT / "outlier_study_shifts.csv", index=False)
    return shift
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CSV_OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    figure_model_comparison(summary)
    figure_shuffled_label(summary)
    figure_linkage_audit()
    figure_roc_pr_decision_curves()
    figure_probability_distributions()
    figure_cross_study(summary)
    figure_study_shift()
    figure_subgroup_performance()
    figure_early_illness(summary)
    figure_timing_check()
    figure_domain_and_baseline_auc()
    figure_cognitive_profiles()
    figure_group_differences()
    figure_importance_agreement()
    figure_lr_coefficients()
    figure_missingness()
    figure_missingness_cooccurrence()
    figure_outlier_panel()
    figure_learning_curve()
    print(f"Wrote cognitive figures to {OUT} and private CSVs to {CSV_OUT}")


if __name__ == "__main__":
    main()