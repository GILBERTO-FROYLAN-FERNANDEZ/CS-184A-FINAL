"""
Fit and save one final, full-cohort model per type for project.ipynb.

evaluation.py trains ~15 models per run (5 folds x 3 seeds) and keeps none of them; its
honest results are the held-out predictions in data/private/<run>/predictions_*.csv.
This script trains each model once more on everyone in its cohort, tuned the same way
(evaluation.fit_outer_fold: nested random search + Youden threshold), and saves it so
the notebook can load it instead of retraining.

These models have seen every person, so their predictions on those people are NOT a
performance estimate. Use the saved held-out predictions for that.

Each file in data/private/models/<name>.joblib (git-ignored: trained on subject data)
holds a dict:
    pipeline          fitted sklearn Pipeline (impute -> scale -> model)
    threshold         Youden cutoff from inner cross-validation
    feature_columns   column order the pipeline expects ("<modality>::<feature>")
    modalities, model, best_params, inner_auc, n_people, config

Usage:
    python -m src.models.save_final_models                 # all models
    python -m src.models.save_final_models --only bnt_fmri # one model

Loading in the notebook:
    bundle = joblib.load("data/private/models/lr_cognition.joblib")
    prob = bundle["pipeline"].predict_proba(X[bundle["feature_columns"]])[:, 1]
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import joblib
import pandas as pd

import src.evaluation.evaluation as E

log = logging.getLogger(__name__)

OUTPUT_DIR = Path("data/private/models")

# (config, spec name inside it). Specs are read from the config's comparisons, so the
# saved model is exactly the one that was evaluated.
MODELS = [
    ("configs/cognition_baseline.yaml", "lr_cognition"),
    ("configs/cognition_baseline.yaml", "xgb_cognition"),
    ("configs/fmri_baseline.yaml", "lr_fmri"),          # 28 network features
    ("configs/fmri_baseline.yaml", "xgb_fmri"),
    ("configs/fmri_bnt.yaml", "lr_fmri_edges"),         # all 19,900 edges
    ("configs/fmri_bnt.yaml", "bnt_fmri"),
    ("configs/fusion_cognition_fmri.yaml", "late_fusion_cognition_fmri"),  # cognition + edges
    ("configs/structure_baseline.yaml", "lr_structure"),  # T1: FastSurfer volumes
    ("configs/structure_baseline.yaml", "xgb_structure"),
    ("configs/fusion_all.yaml", "late_fusion_all"),       # cognition + T1 + edges
]

# Already trained by src/evaluation/CognitiveFTTransformer.py (3.5 h); copied, not retrained.
FT_SOURCE = Path("results/cognition_ft/CognitiveFTTransformerModel.joblib")
FT_NAME = "ft_cognition"


def find_spec(config: dict, name: str) -> dict:
    for comparison in E.define_comparisons(config):
        for spec in (comparison["baseline"], comparison["candidate"]):
            if spec["name"] == name:
                return spec
    raise ValueError(f"No model spec named {name}")


def fit_final(config_path: str, name: str) -> dict:
    config = E.load_config(Path(config_path))
    E._ACTIVE_CONFIG = config
    spec = find_spec(config, name)
    E.validate_model_interface(spec)

    tables = E.load_feature_tables(config)
    subjects = E.build_subject_table(config, tables)
    E.validate_subject_table(subjects)
    E.validate_feature_joins(subjects, tables)
    cohort = E.freeze_cohort(subjects, spec["modalities"])
    people = pd.Index(cohort[E.ID])
    matrix = E._feature_matrix(spec, people, tables)
    labels = cohort.set_index(E.ID)["label"].astype(int)

    # RandomizedSearchCV(refit=True) inside fit_outer_fold refits the best settings on
    # every person passed in, here the whole cohort.
    pipeline, threshold, tuning = E.fit_outer_fold(
        spec, people, matrix, labels, config, seed=int(config["seeds"][0])
    )
    return {
        "pipeline": pipeline,
        "threshold": float(threshold),
        "feature_columns": list(matrix.columns),
        "modalities": list(spec["modalities"]),
        "model": spec["model"],
        "best_params": tuning["best_params"],
        "inner_auc": tuning["inner_best_auc"],
        "n_people": len(people),
        "config": config_path,
    }


def copy_ft() -> None:
    """Re-save Gilberto's trained FT pipeline in the same bundle format as the others.

    CognitiveFTTransformer.py saves it while running as __main__, so the pickle refers to
    __main__.CognitiveFTTransformer and loads only inside that script. Loading it here
    with that name aliased, then saving again, records the real module path.
    """
    import __main__

    from src.evaluation import CognitiveFTTransformer as ft_module

    if not FT_SOURCE.is_file():
        log.warning("%s not found; run src.evaluation.CognitiveFTTransformer first", FT_SOURCE)
        return
    __main__.CognitiveFTTransformer = ft_module.CognitiveFTTransformer
    pipeline = joblib.load(FT_SOURCE)
    model = pipeline.named_steps["model"]
    bundle = {
        "pipeline": pipeline,
        "threshold": float(model.threshold_),
        "feature_columns": list(pipeline.feature_names_in_),
        "modalities": ["cognition"],
        "model": "ft_transformer",
        "best_params": {k: v for k, v in pipeline.get_params().items()
                        if k.startswith("model__") and not k.endswith("_")},
        "inner_auc": None,   # logged by CognitiveFTTransformer.py (0.902)
        "n_people": None,
        "config": "configs/cognition_ft.yaml",
    }
    target = OUTPUT_DIR / f"{FT_NAME}.joblib"
    joblib.dump(bundle, target)
    log.info("%s: re-saved the trained FT-Transformer to %s (%d features, threshold %.3f)",
             FT_NAME, target, len(bundle["feature_columns"]), bundle["threshold"])


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    names = [name for _, name in MODELS] + [FT_NAME]
    parser.add_argument("--only", choices=names, help="save just this model")
    args = parser.parse_args(argv)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for config_path, name in MODELS:
        if args.only and args.only != name:
            continue
        start = time.time()
        bundle = fit_final(config_path, name)
        joblib.dump(bundle, OUTPUT_DIR / f"{name}.joblib")
        log.info("%s: saved (n=%d, %d features, inner AUC %.3f, threshold %.3f, %.0fs) %s",
                 name, bundle["n_people"], len(bundle["feature_columns"]), bundle["inner_auc"],
                 bundle["threshold"], time.time() - start, bundle["best_params"])
    if not args.only or args.only == FT_NAME:
        copy_ft()


if __name__ == "__main__":
    main()
