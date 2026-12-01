"""Late fusion on synthetic data. Run:  python -m unittest tests.test_late_fusion"""
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src.models.late_fusion import LateFusion


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)
    strong = rng.normal(size=(n, 5)) + 1.5 * y[:, None]    # informative modality
    noise = rng.normal(size=(n, 50))                        # uninformative modality
    X = pd.DataFrame(np.c_[strong, noise],
                     columns=[f"cognition::c{i}" for i in range(5)]
                     + [f"connectivity::e{i}" for i in range(50)])
    return X, y


class LateFusionTest(unittest.TestCase):
    def test_splits_columns_by_modality(self):
        X, y = _data()
        model = LateFusion().fit(X, y)
        self.assertEqual({k: len(v) for k, v in model.blocks_.items()},
                         {"cognition": 5, "connectivity": 50})
        self.assertEqual(model.modality_probabilities(X).shape, (len(X), 2))

    def test_stacking_weights_the_informative_modality(self):
        X, y = _data()
        model = LateFusion(combine="stack").fit(X, y)
        weight_cognition, weight_noise = model.stacker_.coef_[0]
        self.assertGreater(weight_cognition, 3 * abs(weight_noise))
        X_test, y_test = _data(seed=1)
        self.assertGreater(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 0.9)

    def test_mean_averages_modality_probabilities(self):
        X, y = _data()
        model = LateFusion(combine="mean").fit(X, y)
        expected = model.modality_probabilities(X).mean(axis=1)
        self.assertTrue(np.allclose(model.predict_proba(X)[:, 1], expected))

    def test_rejects_unprefixed_or_unnamed_features(self):
        X, y = _data()
        with self.assertRaises(TypeError):
            LateFusion().fit(X.to_numpy(), y)
        with self.assertRaises(ValueError):
            LateFusion().fit(X.rename(columns={"cognition::c0": "c0"}), y)

    def test_clone_keeps_parameters(self):
        self.assertEqual(clone(LateFusion(combine="mean")).combine, "mean")


if __name__ == "__main__":
    unittest.main()
