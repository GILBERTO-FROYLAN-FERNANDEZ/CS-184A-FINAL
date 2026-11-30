import unittest

import torch
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.models.model import (
    MODEL_CLASSES,
    BrainNetworkTransformer,
    CognitionFTTransformer,
    CognitionLogisticRegression,
    CognitionXGBoost,
    CombinedXGBoost,
    ConnectivityBrainNetworkTransformer,
    ConnectivityLogisticRegression,
    ConnectivityXGBoost,
    LateFusion,
    LogisticRegressionModel,
    StructureFTTransformer,
    StructureLogisticRegression,
    StructureXGBoost,
    XGBoostModel,
)


class ModelInitializationTests(unittest.TestCase):
    def test_per_type_classifiers_configure_sklearn_models(self):
        logistic_models = (
            LogisticRegressionModel(C=0.25, max_iter=500),
            CognitionLogisticRegression(C=0.5),
            StructureLogisticRegression(C=2.0),
            ConnectivityLogisticRegression(C=4.0),
        )
        for model in logistic_models:
            with self.subTest(model=type(model).__name__):
                self.assertIsInstance(model, LogisticRegression)
                self.assertEqual(model.max_iter, 500 if model is logistic_models[0] else 3000)

        xgboost_models = (
            XGBoostModel(n_estimators=50),
            CognitionXGBoost(max_depth=2),
            StructureXGBoost(learning_rate=0.1),
            ConnectivityXGBoost(subsample=0.8),
            CombinedXGBoost(colsample_bytree=0.7),
        )
        for model in xgboost_models:
            with self.subTest(model=type(model).__name__):
                self.assertIsInstance(model, XGBClassifier)
                self.assertEqual(model.objective, "binary:logistic")

    def test_transformer_initializers_produce_logits(self):
        features = torch.randn(3, 5)
        for model_type in (CognitionFTTransformer, StructureFTTransformer):
            model = model_type(
                n_features=5,
                n_layers=1,
                d_model=8,
                n_heads=2,
                dim_feedforward=16,
            )
            self.assertFalse(hasattr(model, "fit"))
            self.assertEqual(model(features).shape, (3, 1))

        connectomes = torch.randn(3, 2, 2)
        for model_type in (BrainNetworkTransformer, ConnectivityBrainNetworkTransformer):
            model = model_type(
                n_nodes=2,
                n_layers=1,
                d_model=8,
                n_heads=2,
                dim_feedforward=16,
            )
            self.assertFalse(hasattr(model, "fit"))
            self.assertEqual(model(connectomes).shape, (3, 1))

    def test_late_fusion_averages_per_type_probabilities(self):
        per_type = torch.tensor([[0.2, 0.6, 0.4], [0.8, 0.4, 0.6]])
        fused = LateFusion()(per_type)
        torch.testing.assert_close(
            fused,
            torch.tensor([[0.6, 0.4], [0.4, 0.6]]),
        )

    def test_model_class_lookup(self):
        self.assertIs(MODEL_CLASSES["cognition_ft_transformer"], CognitionFTTransformer)
        self.assertIs(
            MODEL_CLASSES["connectivity_brain_network_transformer"],
            ConnectivityBrainNetworkTransformer,
        )


if __name__ == "__main__":
    unittest.main()
