"""
Late fusion: one model per data type, combined at the probability level.

evaluation.py builds each person's features as "<modality>::<feature>" columns
(cognition::..., connectivity::..., structure::...). LateFusion splits the columns by
modality, fits a logistic regression per modality (its C chosen by internal
cross-validation), and combines the per-modality probabilities:

    combine="mean"   average of the probabilities (no extra parameters)
    combine="stack"  logistic regression on the per-modality log-odds, fitted on
                     out-of-fold probabilities so the weights reflect held-out
                     performance (a strong modality gets more weight)

Everything happens inside fit(), i.e. inside evaluation.py's outer training fold, so
the fused model never sees test people. evaluation.py's inner search chooses between
"mean" and "stack" (SEARCH_SPACE).

Compared with early fusion (one model on all features concatenated), late fusion
stops 19,900 connectivity edges from swamping 52 cognitive scores.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.utils.validation import check_is_fitted

SEARCH_SPACE = {"model__combine": ["mean", "stack"]}
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class LateFusion(ClassifierMixin, BaseEstimator):
    """Per-modality logistic regressions combined by averaging or stacking."""

    # evaluation.fit_outer_fold keeps column names (pandas output) for models with
    # this flag, so fit() can tell which columns belong to which modality.
    requires_feature_names = True

    def __init__(self, combine: str = "stack", Cs=(1e-3, 1e-2, 1e-1, 1.0, 10.0),
                 inner_folds: int = 3, random_state: int = 0):
        self.combine = combine
        self.Cs = Cs
        self.inner_folds = inner_folds
        self.random_state = random_state

    def _blocks(self, X) -> dict[str, list[str]]:
        if not hasattr(X, "columns"):
            raise TypeError("LateFusion needs a DataFrame with '<modality>::<feature>' columns")
        blocks: dict[str, list[str]] = {}
        for column in X.columns:
            modality, sep, _ = str(column).partition("::")
            if not sep:
                raise ValueError(f"Column {column!r} lacks a '<modality>::' prefix")
            blocks.setdefault(modality, []).append(column)
        return blocks

    def fit(self, X, y):
        if self.combine not in ("mean", "stack"):
            raise ValueError("combine must be 'mean' or 'stack'")
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("LateFusion is a binary classifier")
        target = (y == self.classes_[1]).astype(int)
        self.blocks_ = self._blocks(X)
        self.n_features_in_ = X.shape[1]
        cv = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.random_state)

        self.models_ = {}
        oof = []
        for modality, columns in self.blocks_.items():
            base = LogisticRegressionCV(Cs=list(self.Cs), cv=cv, scoring="roc_auc",
                                        max_iter=3000, random_state=self.random_state)
            base.fit(X[columns].to_numpy(), target)
            self.models_[modality] = base
            if self.combine == "stack":
                # Held-out probabilities at the chosen C train the combiner.
                fixed = LogisticRegression(C=float(base.C_[0]), max_iter=3000,
                                           random_state=self.random_state)
                oof.append(cross_val_predict(fixed, X[columns].to_numpy(), target, cv=cv,
                                             method="predict_proba")[:, 1])
        if self.combine == "stack":
            self.stacker_ = LogisticRegression(max_iter=1000).fit(
                _logit(np.column_stack(oof)), target)
        return self

    def modality_probabilities(self, X) -> np.ndarray:
        """(n_people, n_modalities) positive-class probability from each modality."""
        check_is_fitted(self, "models_")
        if list(self._blocks(X)) != list(self.blocks_):
            raise ValueError("Modalities differ from those seen in fit")
        return np.column_stack([self.models_[m].predict_proba(X[cols].to_numpy())[:, 1]
                                for m, cols in self.blocks_.items()])

    def predict_proba(self, X):
        per_modality = self.modality_probabilities(X)
        if self.combine == "mean":
            positive = per_modality.mean(axis=1)
        else:
            positive = self.stacker_.predict_proba(_logit(per_modality))[:, 1]
        return np.c_[1 - positive, positive]

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
