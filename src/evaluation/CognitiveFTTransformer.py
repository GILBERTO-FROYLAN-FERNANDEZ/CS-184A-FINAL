"""
FT-Transformer for the 52 reviewed cognitive scores.

What this is
------------
`CognitiveFTTransformer` is a scikit-learn-compatible binary classifier (fit,
predict_proba, predict, clone) wrapping rtdl_revisiting_models.FTTransformer.
Every cognitive score becomes one token; a CLS token outputs a logit for
P(schizophrenia). Because it follows the scikit-learn contract, evaluation.py
treats it exactly like logistic regression and XGBoost:

    SimpleImputer -> StandardScaler -> CognitiveFTTransformer
        tuned with RandomizedSearchCV on outer-training people only,
        threshold chosen from training-only out-of-fold probabilities via
        evaluation.select_threshold, scored on untouched outer-test people,
        then the same bootstrap, paired permutation tests, cross-study transfer,
        shuffled-label diagnostic, and confound checks.

Data & Schema Alignment
-----------------------
- Enforces the exact 52-feature cognition input contract from
  `src.preprocessing.cognition` and `src.evaluation.evaluation`.
- Rejects NaN and infinite inputs so a missing training-fold imputer cannot go
  unnoticed.
- Computes its decision threshold with `evaluation.select_threshold` using
  `youden_on_training_predictions` so standalone `.predict()` calls match
  `evaluation.py`.
- Supports YAML experiment configurations through `evaluation.py`.
- After evaluation, runs a separate ROC-AUC search/refit on the full configured
  cohort and saves the reusable pipeline as
  `results_dir/CognitiveFTTransformerModel.joblib`. Its neural network is
  refit on all cohort rows with early stopping disabled; this does not change
  the held-out evaluation metrics.

Training & Stabilization Decisions
----------------------------------
- **EMA-smoothed early stopping (`VAL_LOSS_EMA_ALPHA = 0.30`):** Because a 15%
  validation slice within nested CV or single-study splits contains roughly
  15-30 subjects, raw single-epoch BCE loss can spike on borderline cases.
  Checkpoint selection and patience tracking use an exponential moving average
  of validation BCE loss to dampen single-epoch variance without shrinking the
  training set further.
- **Cosine annealing LR (`USE_COSINE_SCHEDULE = True`):** Smoothly decays the
  AdamW learning rate across `MAX_EPOCHS` to stabilize late-epoch updates on
  small tabular sample sizes.
- **Replicable seed variation (`RANDOM_SEEDS = [0, 1, 2]`):** Exposed in
  `SEARCH_SPACE` (`model__random_state`) and propagated to PyTorch RNGs,
  batch shuffling, and the stratified early-stopping split so runs remain
  deterministic while sampling across distinct initializations.
- **Consistent threshold & input contract:** Standalone `.predict()` uses
  `evaluation.select_threshold(..., "youden_on_training_predictions")` rather
  than a fixed 0.5 cutoff, and `_as_array()` enforces the exact 52-feature
  cognition whitelist (`EXPECTED_N_FEATURES = 52`) while rejecting NaNs/infs.

Using it from the top-level ML/ directory
-----------------------------------------
Run through this module so the model is registered first:

    python -m src.evaluation.CognitiveFTTransformer --config configs/cognition_ft.yaml

or call `register()` before `evaluation.run_evaluation`.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from rtdl_revisiting_models import FTTransformer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from torch import nn

from src.evaluation import evaluation as eval_runner
from src.preprocessing.cognition import (
    DEFAULT_WHITELIST,
    EXPECTED_N_FEATURES,
    load_approved_features,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Hyperparameters & Replicable Seeds
# --------------------------------------------------------------------------

# Architecture. Compact: 2-3 blocks and embedding dimension 32-64.
# D_BLOCK must be divisible by ATTENTION_N_HEADS.
N_BLOCKS = 2
D_BLOCK = 64
ATTENTION_N_HEADS = 4
ATTENTION_DROPOUT = 0.2
FFN_D_HIDDEN_MULTIPLIER = 4 / 3
FFN_ACTIVATION = "ReGLU"
FFN_DROPOUT = 0.1
RESIDUAL_DROPOUT = 0.0

# Optimisation & validation-loss stabilization.
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
MAX_EPOCHS = 200
EARLY_STOPPING_PATIENCE = 20
VALIDATION_FRACTION = 0.15      # share of training rows held for early stopping
VAL_LOSS_EMA_ALPHA = 0.30       # EMA smoothing factor (1.0 = unsmoothed raw BCE)
USE_COSINE_SCHEDULE = True      # smooth LR decay over MAX_EPOCHS
MIN_DELTA = 1e-4                # smallest smoothed validation-loss drop to count
THRESHOLD_RULE = "youden_on_training_predictions"

# Replicable seed list (varied across CV/search trials for reproducibility).
RANDOM_SEEDS: list[int] = [0, 1, 2]
RANDOM_STATE = RANDOM_SEEDS[0]

DEVICE = "cpu"                  # "cpu", "cuda", or "auto"
TORCH_NUM_THREADS = 1           # None leaves PyTorch's default
LOG_EVERY_N_FITS = 10           # log progress every N fits during large CV runs

# Inner-search space, in Pipeline parameter names ("model" is the final step in
# evaluation.fit_outer_fold). The search draws n_trials random combinations.
SEARCH_SPACE: dict[str, list[Any]] = {
    "model__n_blocks": [2, 3],
    "model__d_block": [32, 48, 64],            # all divisible by ATTENTION_N_HEADS
    "model__attention_dropout": [0.0, 0.1, 0.2, 0.3],
    "model__ffn_dropout": [0.0, 0.1, 0.2, 0.3],
    "model__lr": [1e-4, 3e-4, 1e-3],
    "model__weight_decay": [1e-5, 1e-4, 1e-3, 1e-2],
    "model__random_state": list(RANDOM_SEEDS),
}

MODEL_NAME = "ft_transformer"

# Environment keys used to share progress across joblib/loky worker processes.
_ENV_PROGRESS_FILE = "COGNITIVE_FT_PROGRESS_FILE"
_ENV_TOTAL_FITS = "COGNITIVE_FT_TOTAL_FITS"
_ENV_START_TIME = "COGNITIVE_FT_START_TIME"

_STANDALONE_FIT_COUNT = 0
_STANDALONE_START_TIME = time.time()

MAX_FIT_LOG_LINES = 50          # caps per-fit progress lines so total logs stay < 100


# --------------------------------------------------------------------------
# Progress & Formatting Helpers
# --------------------------------------------------------------------------
def _format_duration(seconds: float) -> str:
    """Format seconds into a compact human-readable string (e.g. 04m 12s)."""
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}h {minutes:02d}m {secs:02d}s"
    return f"{minutes:02d}m {secs:02d}s"


def _estimate_total_ft_fits(config: dict[str, Any]) -> dict[str, int]:
    """Compute the exact number of FT-Transformer fits scheduled by config."""
    budget = config.get("models", {}).get(MODEL_NAME, {}).get("tuning_budget")
    if not budget:
        return {
            "gate": 0,
            "cv": 0,
            "cross_study": 0,
            "final_model": 0,
            "total": 0,
        }

    inner_folds = int(budget["inner_folds"])
    n_trials = int(budget["n_trials"])
    # RandomizedSearchCV runs (n_trials * inner_folds + 1 refit), plus
    # cross_val_predict runs inner_folds OOF fits for Youden threshold selection.
    fits_per_outer = n_trials * inner_folds + inner_folds + 1
    outer_folds = len(config["seeds"]) * int(config["n_folds"])

    gate = config.get("shuffled_label_gate", {})
    gate_repeats = (
        int(gate.get("n_repeats", 0)) if gate.get("enabled", False) else 0
    )
    directions = len(config.get("cross_study", {}).get("directions", []))

    gate_fits = 0
    cv_fits = 0
    cross_study_fits = 0
    final_model_fits = 0

    for comparison in config.get("comparisons", []):
        specs = [comparison["baseline"], comparison["candidate"]]
        ft_specs = [
            spec
            for spec in specs
            if spec.get("model") == MODEL_NAME and "predictions" not in spec
        ]
        n_ft = len(ft_specs)
        if not n_ft:
            continue
        gate_fits += n_ft * gate_repeats * outer_folds * fits_per_outer
        cv_fits += n_ft * outer_folds * fits_per_outer
        cross_study_fits += n_ft * directions * fits_per_outer
        final_model_fits = fits_per_outer + 1

    return {
        "gate": gate_fits,
        "cv": cv_fits,
        "cross_study": cross_study_fits,
        "final_model": final_model_fits,
        "total": gate_fits + cv_fits + cross_study_fits + final_model_fits,
    }


def _record_fit_completion() -> tuple[int, int | None, float]:
    """Increment completed fit count safely across processes and compute elapsed time."""
    global _STANDALONE_FIT_COUNT
    progress_path = os.environ.get(_ENV_PROGRESS_FILE)
    if progress_path:
        with open(progress_path, "ab") as handle:
            handle.write(b"1")
            handle.flush()
        completed = os.path.getsize(progress_path)
    else:
        _STANDALONE_FIT_COUNT += 1
        completed = _STANDALONE_FIT_COUNT

    total_raw = os.environ.get(_ENV_TOTAL_FITS)
    total = int(total_raw) if total_raw and int(total_raw) > 0 else None

    start_raw = os.environ.get(_ENV_START_TIME)
    start_time = float(start_raw) if start_raw else _STANDALONE_START_TIME
    elapsed = max(0.0, time.time() - start_time)
    return completed, total, elapsed


def _should_log_fit(completed: int, total: int | None) -> bool:
    """Emit at most MAX_FIT_LOG_LINES progress updates so total logs stay < 100."""
    if total is None or total <= MAX_FIT_LOG_LINES:
        return True
    stride = max(1, total // MAX_FIT_LOG_LINES)
    return completed == 1 or completed == total or (completed % stride == 0)


def log_evaluation_summary(
    aggregate: dict[str, Any],
    config: dict[str, Any],
    elapsed_s: float,
) -> None:
    """Log an ID-free summary of metrics, comparisons, and transfer results."""
    log.info("=" * 72)
    log.info(
        "FT-TRANSFORMER EVALUATION COMPLETE | Total time: %s | split_hash: %s",
        _format_duration(elapsed_s),
        aggregate.get("split_hash", "n/a")[:12],
    )
    log.info("=" * 72)

    # 1. Shuffled-label leakage gate
    gate_results = aggregate.get("shuffled_label_diagnostic", {})
    if gate_results:
        max_allowed = config.get("shuffled_label_gate", {}).get("max_mean_auc", 0.55)
        for comp_name, status in gate_results.items():
            if isinstance(status, dict) and "status" not in status:
                formatted = ", ".join(
                    f"{model}={auc:.4f}" for model, auc in status.items()
                )
                log.info(
                    "Shuffled-label gate [%s] (limit <= %.2f): %s",
                    comp_name,
                    max_allowed,
                    formatted,
                )

    # 2. Nested CV comparisons & bootstrap intervals
    for comp_name, comp_data in aggregate.get("comparisons", {}).items():
        cohort_n = comp_data.get("cohort", {}).get("n", "?")
        log.info("-" * 72)
        log.info("Comparison: %s (frozen cohort n=%s)", comp_name, cohort_n)
        for model_name, model_data in comp_data.get("models", {}).items():
            metrics = model_data.get("metrics", {})
            cis = model_data.get("bootstrap_ci", {})
            auc = metrics.get("roc_auc")
            auc_ci = cis.get("roc_auc")
            bacc = metrics.get("balanced_accuracy")
            bacc_ci = cis.get("balanced_accuracy")
            f1 = metrics.get("f1")
            f1_ci = cis.get("f1")

            auc_str = (
                f"{auc:.4f} [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]"
                if auc is not None and auc_ci is not None
                else f"{auc}"
            )
            bacc_str = (
                f"{bacc:.4f} [{bacc_ci[0]:.4f}, {bacc_ci[1]:.4f}]"
                if bacc is not None and bacc_ci is not None
                else f"{bacc}"
            )
            f1_str = (
                f"{f1:.4f} [{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]"
                if f1 is not None and f1_ci is not None
                else f"{f1}"
            )
            log.info(
                "  %-18s | ROC-AUC: %s | BalAcc: %s | F1: %s",
                model_name,
                auc_str,
                bacc_str,
                f1_str,
            )

        paired = comp_data.get("paired", {})
        if paired:
            log.info(
                "  Paired permutation test: delta_auc=%+.4f, p=%.4f (confirmatory=%s)",
                paired.get("delta_auc", float("nan")),
                paired.get("p_value", float("nan")),
                paired.get("confirmatory", False),
            )

    # 3. Cross-study transfer
    cross_study = aggregate.get("cross_study", {})
    if cross_study:
        log.info("-" * 72)
        log.info("Cross-Study Transfer:")
        for comp_name, models_map in cross_study.items():
            for model_name, dirs in models_map.items():
                for direction, res in dirs.items():
                    m = res.get("metrics", {})
                    log.info(
                        "  [%s] %-16s %-22s (n_train=%d, n_test=%d) | ROC-AUC=%.4f | BalAcc=%.4f",
                        comp_name,
                        model_name,
                        direction,
                        res.get("n_train", 0),
                        res.get("n_test", 0),
                        m.get("roc_auc") or float("nan"),
                        m.get("balanced_accuracy") or float("nan"),
                    )

    # 4. Early-illness sensitivity
    early = aggregate.get("early", {})
    if early:
        log.info("-" * 72)
        log.info("Early-Illness Subgroup (Early Sz vs. stated controls):")
        for key, res in early.items():
            if "early_sensitivity" in res:
                m = res.get("metrics_against_stated_controls", {})
                log.info(
                    "  %-34s | n_early=%d, n_ctrl=%d | Sens=%.4f | MeanProb=%.4f | ROC-AUC=%.4f",
                    key,
                    res["n_early_patients"],
                    res["n_controls"],
                    res["early_sensitivity"],
                    res["early_mean_probability"],
                    m.get("roc_auc") or float("nan"),
                )

    log.info("-" * 72)
    log.info("Aggregate JSON written to: %s", config.get("results_dir"))
    log.info("Private audit written to:  %s", config.get("private_dir"))
    log.info("=" * 72)


# --------------------------------------------------------------------------
# 1. Input & Schema Validation (aligned with cognition.py & evaluation.py)
# --------------------------------------------------------------------------
def validate_cognition_feature_frame(
    X: pd.DataFrame,
    whitelist_path: Path = DEFAULT_WHITELIST,
) -> None:
    """Verify DataFrame columns match the 52 approved cognitive features.

    Accepts either raw feature names or `evaluation.py`'s `cognition::<name>`
    prefixed columns.
    """
    approved = load_approved_features(whitelist_path)
    cols = [c.removeprefix("cognition::") for c in X.columns]
    if cols != approved:
        raise ValueError(
            "Input DataFrame columns/order do not match the 52 approved "
            "cognitive features in the whitelist."
        )


def validate_pipeline_inputs(config_path: Path) -> dict[str, Any]:
    """Run evaluation.py's config, subject, and feature-join checks."""
    config = eval_runner.load_config(config_path)
    eval_runner._ACTIVE_CONFIG = config
    tables = eval_runner.load_feature_tables(config)
    subjects = eval_runner.build_subject_table(config, tables)
    eval_runner.validate_subject_table(subjects)
    eval_runner.validate_feature_joins(subjects, tables)
    return config


# --------------------------------------------------------------------------
# 2. Model
# --------------------------------------------------------------------------
class CognitiveFTTransformer(ClassifierMixin, BaseEstimator):
    """Binary FT-Transformer classifier for imputed, standardized cognitive scores.

    Parameters
    ----------
    n_blocks, d_block, attention_n_heads, attention_dropout,
    ffn_d_hidden_multiplier, ffn_activation, ffn_dropout, residual_dropout
        Passed to rtdl_revisiting_models.FTTransformer.
    lr, weight_decay, batch_size, max_epochs
        AdamW optimisation settings.
    early_stopping_patience, validation_fraction, val_loss_ema_alpha
        Stop when EMA-smoothed validation BCE loss has not improved for
        `early_stopping_patience` epochs and restore the best weights.
        `validation_fraction=None` disables early stopping (training then runs
        all `max_epochs`).
    use_cosine_schedule
        Apply CosineAnnealingLR across `max_epochs`.
    expected_n_features
        Enforces the 52-feature cognition input contract by default.
    device
        "cpu", "cuda" or "auto".
    random_state
        Seeds weight initialisation, batching and the early-stopping split.

    Attributes
    ----------
    classes_ : np.ndarray
        The two class labels, in sorted order.
    n_features_in_ : int
        Number of input columns (52 for cognition).
    threshold_ : float
        Decision threshold selected via `evaluation.select_threshold` using
        `youden_on_training_predictions`.
    best_epoch_ : int
        Epoch whose weights were kept (1-based).
    history_ : dict[str, list[float]]
        Per-epoch training loss, raw validation loss, and smoothed validation loss.
    train_metrics_ : dict[str, float | None]
        Calibration/training split ROC-AUC, balanced accuracy, and F1 at `threshold_`.
    """

    def __init__(
        self,
        n_blocks: int = N_BLOCKS,
        d_block: int = D_BLOCK,
        attention_n_heads: int = ATTENTION_N_HEADS,
        attention_dropout: float = ATTENTION_DROPOUT,
        ffn_d_hidden_multiplier: float = FFN_D_HIDDEN_MULTIPLIER,
        ffn_activation: str = FFN_ACTIVATION,
        ffn_dropout: float = FFN_DROPOUT,
        residual_dropout: float = RESIDUAL_DROPOUT,
        lr: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        batch_size: int = BATCH_SIZE,
        max_epochs: int = MAX_EPOCHS,
        early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
        validation_fraction: float | None = VALIDATION_FRACTION,
        val_loss_ema_alpha: float = VAL_LOSS_EMA_ALPHA,
        use_cosine_schedule: bool = USE_COSINE_SCHEDULE,
        expected_n_features: int | None = EXPECTED_N_FEATURES,
        device: str = DEVICE,
        random_state: int = RANDOM_STATE,
    ):
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.attention_n_heads = attention_n_heads
        self.attention_dropout = attention_dropout
        self.ffn_d_hidden_multiplier = ffn_d_hidden_multiplier
        self.ffn_activation = ffn_activation
        self.ffn_dropout = ffn_dropout
        self.residual_dropout = residual_dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.validation_fraction = validation_fraction
        self.val_loss_ema_alpha = val_loss_ema_alpha
        self.use_cosine_schedule = use_cosine_schedule
        self.expected_n_features = expected_n_features
        self.device = device
        self.random_state = random_state

    # -- helpers -----------------------------------------------------------
    def _device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _as_array(
        self, X: Any, *, expected_features: int | None = None
    ) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if self.expected_n_features == EXPECTED_N_FEATURES:
                validate_cognition_feature_frame(X)
            raw = X.to_numpy(dtype=np.float32)
        else:
            raw = np.asarray(X, dtype=np.float32)

        if raw.ndim != 2 or raw.shape[0] == 0:
            raise ValueError("X must be a non-empty 2-D array")

        required_cols = (
            expected_features
            if expected_features is not None
            else self.expected_n_features
        )
        if required_cols is not None and raw.shape[1] != required_cols:
            raise ValueError(
                f"X has {raw.shape[1]} features; expected {required_cols}"
            )
        if np.isnan(raw).any():
            raise ValueError(
                "X contains NaN. Impute inside the training pipeline "
                "(evaluation.py adds a SimpleImputer before this model)."
            )
        if not np.isfinite(raw).all():
            raise ValueError("X contains infinite values")
        return raw

    def _build_network(self, n_features: int) -> FTTransformer:
        if self.d_block % self.attention_n_heads:
            raise ValueError(
                f"d_block={self.d_block} must be divisible by "
                f"attention_n_heads={self.attention_n_heads}"
            )
        return FTTransformer(
            n_cont_features=n_features,
            cat_cardinalities=[],
            d_out=1,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            attention_n_heads=self.attention_n_heads,
            attention_dropout=self.attention_dropout,
            ffn_d_hidden=None,
            ffn_d_hidden_multiplier=self.ffn_d_hidden_multiplier,
            ffn_activation=self.ffn_activation,
            ffn_dropout=self.ffn_dropout,
            residual_dropout=self.residual_dropout,
        )

    @staticmethod
    def _logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return model(x, None).squeeze(-1)

    @torch.no_grad()
    def _predict_chunked_proba(
        self, model: nn.Module, values: np.ndarray, device: torch.device
    ) -> np.ndarray:
        model.eval()
        positive = []
        for start in range(0, len(values), 1024):
            chunk = torch.as_tensor(values[start:start + 1024], device=device)
            positive.append(
                torch.sigmoid(self._logits(model, chunk)).cpu().numpy()
            )
        return np.concatenate(positive).astype(np.float64)

    # -- scikit-learn API --------------------------------------------------
    def fit(self, X: Any, y: Any) -> "CognitiveFTTransformer":
        fit_start = time.perf_counter()
        values = self._as_array(X)
        y_series = pd.Series(y)
        if y_series.isna().any():
            raise ValueError("y contains missing values")
        labels = y_series.to_numpy()
        if labels.shape[0] != values.shape[0]:
            raise ValueError("X and y have different numbers of rows")
        self.classes_ = np.unique(labels)
        if len(self.classes_) != 2:
            raise ValueError("CognitiveFTTransformer is a binary classifier")
        target = (labels == self.classes_[1]).astype(np.float32)

        if not (0.0 < float(self.val_loss_ema_alpha) <= 1.0):
            raise ValueError("val_loss_ema_alpha must lie in (0, 1]")

        if TORCH_NUM_THREADS is not None:
            torch.set_num_threads(int(TORCH_NUM_THREADS))
        seed = int(self.random_state)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        device = self._device()

        # Early-stopping slice, taken strictly from the training rows.
        if self.validation_fraction:
            train_rows, stop_rows = train_test_split(
                np.arange(len(target)),
                test_size=float(self.validation_fraction),
                stratify=target,
                random_state=seed,
            )
            if (
                len(np.unique(target[stop_rows])) < 2
                or len(np.unique(target[train_rows])) < 2
            ):
                raise ValueError(
                    "Early-stopping split lacks both classes; use more training "
                    "rows or a larger validation_fraction"
                )
        else:
            train_rows, stop_rows = np.arange(len(target)), None

        x_train = torch.as_tensor(values[train_rows], device=device)
        y_train = torch.as_tensor(target[train_rows], device=device)
        if stop_rows is not None:
            x_stop = torch.as_tensor(values[stop_rows], device=device)
            y_stop = torch.as_tensor(target[stop_rows], device=device)

        model = self._build_network(values.shape[1]).to(device)
        optimizer = torch.optim.AdamW(
            model.make_parameter_groups(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, int(self.max_epochs))
            )
            if self.use_cosine_schedule
            else None
        )
        loss_fn = nn.BCEWithLogitsLoss()
        generator = torch.Generator().manual_seed(seed)

        n_train = len(train_rows)
        batch = max(1, min(int(self.batch_size), n_train))
        best_loss, best_epoch, best_state, waited = np.inf, 0, None, 0
        ema_loss: float | None = None
        alpha = float(self.val_loss_ema_alpha)
        history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_loss_ema": [],
        }

        for epoch in range(1, int(self.max_epochs) + 1):
            model.train()
            order = torch.randperm(n_train, generator=generator).to(device)
            running = 0.0
            for start in range(0, n_train, batch):
                index = order[start:start + batch]
                optimizer.zero_grad()
                loss = loss_fn(
                    self._logits(model, x_train[index]), y_train[index]
                )
                loss.backward()
                optimizer.step()
                running += float(loss.detach()) * len(index)
            if scheduler is not None:
                scheduler.step()
            history["train_loss"].append(running / n_train)

            if stop_rows is None:
                continue

            model.eval()
            with torch.no_grad():
                stop_loss = float(loss_fn(self._logits(model, x_stop), y_stop))
            ema_loss = (
                stop_loss
                if ema_loss is None
                else alpha * stop_loss + (1.0 - alpha) * ema_loss
            )
            history["val_loss"].append(stop_loss)
            history["val_loss_ema"].append(ema_loss)

            if ema_loss < best_loss - MIN_DELTA:
                best_loss, best_epoch, waited = ema_loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                waited += 1
                if waited >= int(self.early_stopping_patience):
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        else:
            best_epoch = len(history["train_loss"])
        model.eval()

        # Select decision threshold using evaluation.py's exact Youden rule
        # on training-only predictions (held-out early-stopping slice when
        # available, otherwise training rows).
        if stop_rows is not None:
            cal_probs = self._predict_chunked_proba(
                model, values[stop_rows], device
            )
            cal_labels = target[stop_rows].astype(int)
        else:
            cal_probs = self._predict_chunked_proba(
                model, values[train_rows], device
            )
            cal_labels = target[train_rows].astype(int)

        self.threshold_ = eval_runner.select_threshold(
            pd.Series(cal_probs),
            pd.Series(cal_labels),
            THRESHOLD_RULE,
        )
        self.train_metrics_ = eval_runner.compute_metrics(
            pd.Series(cal_labels),
            pd.Series(cal_probs),
            self.threshold_,
        )
        self.model_ = model
        self.n_features_in_ = values.shape[1]
        self.best_epoch_ = best_epoch
        self.history_ = history

        fit_duration = time.perf_counter() - fit_start
        completed, total, elapsed = _record_fit_completion()
        if _should_log_fit(completed, total):
            if total is not None:
                pct = 100.0 * completed / total
                rate = completed / max(elapsed, 1e-6)
                eta = (total - completed) / max(rate, 1e-6)
                progress_tag = (
                    f"[Fit {completed}/{total} ({pct:5.1f}%) | "
                    f"Elapsed {_format_duration(elapsed)} | "
                    f"ETA {_format_duration(eta)}]"
                )
            else:
                progress_tag = (
                    f"[Fit {completed} | Elapsed {_format_duration(elapsed)}]"
                )

            best_idx = max(0, best_epoch - 1)
            tr_loss = history["train_loss"][best_idx]
            val_raw = (
                f"{history['val_loss'][best_idx]:.4f}"
                if history["val_loss"]
                else "n/a"
            )
            val_ema = (
                f"{history['val_loss_ema'][best_idx]:.4f}"
                if history["val_loss_ema"]
                else "n/a"
            )
            cal_auc = self.train_metrics_.get("roc_auc")
            cal_bacc = self.train_metrics_.get("balanced_accuracy")
            cal_f1 = self.train_metrics_.get("f1")

            if not logging.getLogger().handlers:
                logging.basicConfig(
                    level=logging.INFO, format="%(levelname)s: %(message)s"
                )
            log.info(
                "%s seed=%d blocks=%d d=%d lr=%.0e wd=%.0e | "
                "rows=%d/%d | epoch=%d/%d (%.2fs) | "
                "loss(tr/val/ema)=%.4f/%s/%s | "
                "cal(AUC=%.3f, BalAcc=%.3f, F1=%.3f, thr=%.3f)",
                progress_tag,
                seed,
                self.n_blocks,
                self.d_block,
                self.lr,
                self.weight_decay,
                len(train_rows),
                len(stop_rows) if stop_rows is not None else 0,
                best_epoch,
                int(self.max_epochs),
                fit_duration,
                tr_loss,
                val_raw,
                val_ema,
                cal_auc if cal_auc is not None else float("nan"),
                cal_bacc if cal_bacc is not None else float("nan"),
                cal_f1 if cal_f1 is not None else float("nan"),
                self.threshold_,
            )
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "model_")
        values = self._as_array(X, expected_features=self.n_features_in_)
        device = next(self.model_.parameters()).device
        p = self._predict_chunked_proba(self.model_, values, device)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "threshold_")
        return self.classes_[
            (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)
        ]


def _run_shuffled_label_gate_nonfatal(
    specs: list[dict[str, Any]],
    cohort: pd.DataFrame,
    splits: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    config: dict[str, Any],
    split_hash: str,
    comparison_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mirror the gate, preserving its return shape and warning on exceedance."""
    gate = config.get("shuffled_label_gate", {})
    if not gate.get("enabled", False):
        return {"status": "disabled"}, {
            "enabled": False,
            "status": "disabled",
            "max_mean_auc": gate.get("max_mean_auc"),
            "models": {},
        }

    if any("predictions" in spec for spec in specs):
        raise ValueError(
            "Cannot run shuffled-label retraining from external predictions. "
            "Disable the gate explicitly or provide trainable models."
        )

    limit = float(gate["max_mean_auc"])
    results: dict[str, float] = {}
    model_details: dict[str, dict[str, Any]] = {}
    exceeded_any = False

    for spec in specs:
        repeat_aucs = []
        for repeat in range(int(gate["n_repeats"])):
            raw = eval_runner.run_cross_validation(
                spec,
                cohort,
                splits,
                tables,
                config,
                split_hash,
                shuffle_training_labels_seed=90_000 + repeat,
            )
            averaged = eval_runner.average_across_seeds(
                eval_runner.pool_out_of_fold(raw)
            )
            repeat_aucs.append(float(eval_runner.roc_auc_score(
                averaged["label"], averaged["probability"]
            )))

        mean_auc = float(np.mean(repeat_aucs))
        threshold_exceeded = mean_auc > limit
        results[spec["name"]] = mean_auc
        model_details[spec["name"]] = {
            "mean_auc": mean_auc,
            "repeat_aucs": repeat_aucs,
            "threshold_exceeded": threshold_exceeded,
        }

        if threshold_exceeded:
            exceeded_any = True
            log.warning(
                "Shuffled-label gate exceeded: comparison=%s model=%s "
                "mean shuffled-label AUC=%.4f > limit=%.4f; "
                "continuing run and recording warning",
                comparison_name,
                spec["name"],
                mean_auc,
                limit,
            )

    return results, {
        "enabled": True,
        "status": "exceeded" if exceeded_any else "passed",
        "max_mean_auc": limit,
        "models": model_details,
    }

def _run_evaluation_with_nonfatal_gate(
    config_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Temporarily override the gate so exceedances do not abort evaluation."""
    comparisons = eval_runner.define_comparisons(config)
    comparison_names = [comparison["name"] for comparison in comparisons]
    gate_details: dict[str, dict[str, Any]] = {}
    gate_call_index = 0
    original_gate = eval_runner.run_shuffled_label_gate

    # run_evaluation calls the gate once per comparison in config order.
    def run_nonfatal_gate(
        specs: list[dict[str, Any]],
        cohort: pd.DataFrame,
        splits: pd.DataFrame,
        tables: dict[str, pd.DataFrame],
        gate_config: dict[str, Any],
        split_hash: str,
    ) -> dict[str, Any]:
        nonlocal gate_call_index
        if gate_call_index >= len(comparison_names):
            raise RuntimeError(
                "evaluation.py called the shuffled-label gate more times "
                "than there are configured comparisons"
            )
        comparison_name = comparison_names[gate_call_index]
        gate_call_index += 1
        results, details = _run_shuffled_label_gate_nonfatal(
            specs,
            cohort,
            splits,
            tables,
            gate_config,
            split_hash,
            comparison_name,
        )
        gate_details[comparison_name] = details
        return results

    eval_runner.run_shuffled_label_gate = run_nonfatal_gate
    try:
        aggregate = eval_runner.run_evaluation(config_path)
    finally:
        eval_runner.run_shuffled_label_gate = original_gate

    if gate_call_index != len(comparison_names):
        raise RuntimeError(
            "evaluation.py did not call the shuffled-label gate once per "
            "configured comparison"
        )

    aggregate["shuffled_label_gate"] = gate_details
    eval_runner.export_aggregate_results(
        aggregate, Path(config["results_dir"])
    )
    return aggregate


# --------------------------------------------------------------------------
# 3. Registration & Evaluation Runner Integration
# --------------------------------------------------------------------------
def make_ft_transformer(seed: int = RANDOM_SEEDS[0]) -> CognitiveFTTransformer:
    """Factory returning an unfitted CognitiveFTTransformer with a given seed."""
    return CognitiveFTTransformer(random_state=seed)


def fit_final_ft_transformer(config: dict[str, Any]) -> Path:
    """Tune on the full cognition cohort and save the fitted pipeline."""
    ft_specs = [
        spec
        for comparison in eval_runner.define_comparisons(config)
        for spec in (comparison["baseline"], comparison["candidate"])
        if spec.get("model") == MODEL_NAME and "predictions" not in spec
    ]
    if not ft_specs:
        raise ValueError("No trainable FT-Transformer specification found")

    modalities = {tuple(spec["modalities"]) for spec in ft_specs}
    if len(modalities) != 1:
        raise ValueError(
            "Cannot save one final FT-Transformer for different modality sets"
        )
    spec = ft_specs[0]

    eval_runner._ACTIVE_CONFIG = config
    tables = eval_runner.load_feature_tables(config)
    subjects = eval_runner.build_subject_table(config, tables)
    eval_runner.validate_subject_table(subjects)
    eval_runner.validate_feature_joins(subjects, tables)
    cohort = eval_runner.freeze_cohort(subjects, spec["modalities"])
    people = pd.Index(cohort[eval_runner.ID])
    matrix = eval_runner._feature_matrix(spec, people, tables)
    labels = cohort.set_index(eval_runner.ID)["label"].astype(int)

    fitted, threshold, tuning = eval_runner.fit_outer_fold(
        spec,
        people,
        matrix,
        labels,
        config,
        seed=int(config["seeds"][0]),
    )
    fitted.set_params(model__validation_fraction=None)
    fitted.fit(matrix, labels)
    fitted.named_steps["model"].threshold_ = threshold

    model_path = (
        Path(config["results_dir"]) / "CognitiveFTTransformerModel.joblib"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, model_path)
    log.info(
        "Saved final full-cohort FT-Transformer to %s | "
        "inner ROC-AUC=%.4f | params=%s",
        model_path,
        tuning["inner_best_auc"],
        tuning["best_params"],
    )
    return model_path


def register(name: str = MODEL_NAME) -> None:
    """Make `model: ft_transformer` available to evaluation.py (idempotent)."""
    if name in eval_runner.MODEL_FACTORIES:
        return
    eval_runner.register_model(name, make_ft_transformer, SEARCH_SPACE)


def main(argv: list[str] | None = None) -> None:
    """Validate inputs, register FT-Transformer, and run evaluation.py."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Run evaluation.py with CognitiveFTTransformer registered."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cognition_ft.yaml"),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate config, subjects, and 52 cognitive features without training.",
    )
    args = parser.parse_args(argv)

    log.info("Validating configuration and input schemas: %s", args.config)
    config = validate_pipeline_inputs(args.config)
    register()

    fit_plan = _estimate_total_ft_fits(config)
    log.info(
        "FT-Transformer config ready | device=%s | torch_threads=%s | "
        "seeds=%s | ema_alpha=%.2f | n_jobs=%s",
        DEVICE,
        TORCH_NUM_THREADS,
        RANDOM_SEEDS,
        VAL_LOSS_EMA_ALPHA,
        config.get("n_jobs", 1),
    )
    log.info(
        "Scheduled FT-Transformer fits: %d total "
        "(shuffled-label gate: %d, nested CV: %d, cross-study: %d, "
        "final full-cohort model: %d)",
        fit_plan["total"],
        fit_plan["gate"],
        fit_plan["cv"],
        fit_plan["cross_study"],
        fit_plan["final_model"],
    )

    if args.validate_only:
        log.info("Validation passed; skipping training (--validate-only).")
        return

    private_dir = Path(config["private_dir"])
    private_dir.mkdir(parents=True, exist_ok=True)
    fd, progress_path = tempfile.mkstemp(
        prefix=".ft_progress_", dir=str(private_dir)
    )
    os.close(fd)

    run_start = time.time()
    os.environ[_ENV_PROGRESS_FILE] = progress_path
    os.environ[_ENV_TOTAL_FITS] = str(fit_plan["total"])
    os.environ[_ENV_START_TIME] = f"{run_start:.6f}"

    try:
        aggregate = _run_evaluation_with_nonfatal_gate(args.config, config)
        model_path = fit_final_ft_transformer(config)
        total_elapsed = time.time() - run_start
        log_evaluation_summary(aggregate, config, total_elapsed)
        log.info("Reusable final model saved to: %s", model_path)
    finally:
        for key in (_ENV_PROGRESS_FILE, _ENV_TOTAL_FITS, _ENV_START_TIME):
            os.environ.pop(key, None)
        try:
            Path(progress_path).unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    main()