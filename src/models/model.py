"""Initialize the project's per-modality classifiers and simple late fusion.

The module provides Logistic Regression and XGBoost constructors for cognition,
structural MRI, connectivity, and concatenated features; FT-Transformer modules
for cognition and structure; and a Brain Network Transformer for connectivity
matrices. ``LateFusion`` averages positive-class probabilities from per-type
models.

This file defines model architectures and defaults only. It does not preprocess
data, fit models, or implement a training loop. The Transformer ``forward``
methods return logits; ``LateFusion`` expects a 2D tensor of probabilities in
the range [0, 1], with one column per per-type model.
"""

from __future__ import annotations

import torch
from rtdl_revisiting_models import FTTransformer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


class LogisticRegressionModel(LogisticRegression):
    """Logistic regression constructor with project defaults."""

    def __init__(
        self,
        C: float = 1.0,
        solver: str = "lbfgs",
        class_weight: str | dict[int, float] | None = None,
        max_iter: int = 3000,
        random_state: int = 0,
    ) -> None:
        super().__init__(
            C=C,
            solver=solver,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=random_state,
        )


class CognitionLogisticRegression(LogisticRegressionModel):
    """Logistic regression initialized for cognitive-test features."""


class StructureLogisticRegression(LogisticRegressionModel):
    """Logistic regression initialized for structural MRI features."""


class ConnectivityLogisticRegression(LogisticRegressionModel):
    """Logistic regression initialized for connectivity features."""


class XGBoostModel(XGBClassifier):
    """XGBoost constructor with project defaults."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_lambda: float = 1.0,
        random_state: int = 0,
        n_jobs: int = 1,
        tree_method: str = "hist",
    ) -> None:
        super().__init__(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method=tree_method,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
        )


class CognitionXGBoost(XGBoostModel):
    """XGBoost initialized for cognitive-test features."""


class StructureXGBoost(XGBoostModel):
    """XGBoost initialized for structural MRI features."""


class ConnectivityXGBoost(XGBoostModel):
    """XGBoost initialized for connectivity features."""


class CombinedXGBoost(XGBoostModel):
    """XGBoost initialized for concatenated modality features."""


class CognitionFTTransformer(torch.nn.Module):
    """FT-Transformer architecture initialized for cognitive-test features."""

    def __init__(
        self,
        n_features: int,
        n_layers: int = 2,
        d_model: int = 64,
        n_heads: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.network = FTTransformer(
            n_cont_features=n_features,
            cat_cardinalities=[],
            d_out=1,
            n_blocks=n_layers,
            d_block=d_model,
            attention_n_heads=n_heads,
            attention_dropout=dropout,
            ffn_d_hidden=dim_feedforward,
            ffn_d_hidden_multiplier=None,
            ffn_dropout=dropout,
            residual_dropout=dropout,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features, None)


class StructureFTTransformer(CognitionFTTransformer):
    """FT-Transformer architecture initialized for structural MRI features."""


class BrainNetworkTransformer(torch.nn.Module):
    """Transformer encoder initialized over connectivity-matrix rows."""

    def __init__(
        self,
        n_nodes: int = 200,
        n_layers: int = 2,
        d_model: int = 64,
        n_heads: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_nodes < 1:
            raise ValueError("n_nodes must be positive")
        if d_model < 1 or n_heads < 1 or d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if n_layers < 1 or dim_feedforward < 1:
            raise ValueError("n_layers and dim_feedforward must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.n_nodes = n_nodes
        self.node_projection = torch.nn.Linear(n_nodes, d_model)
        self.node_embedding = torch.nn.Parameter(torch.empty(1, n_nodes, d_model))
        self.cls_token = torch.nn.Parameter(torch.empty(1, 1, d_model))
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )
        self.output = torch.nn.Linear(d_model, 1)
        torch.nn.init.normal_(self.node_embedding, std=0.02)
        torch.nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, connectomes: torch.Tensor) -> torch.Tensor:
        if connectomes.ndim != 3 or connectomes.shape[1:] != (
            self.n_nodes,
            self.n_nodes,
        ):
            raise ValueError(
                f"Expected connectivity tensors shaped (batch, {self.n_nodes}, "
                f"{self.n_nodes})"
            )
        node_tokens = self.node_projection(connectomes) + self.node_embedding
        cls_token = self.cls_token.expand(connectomes.shape[0], -1, -1)
        encoded = self.encoder(torch.cat((cls_token, node_tokens), dim=1))
        return self.output(encoded[:, 0])


class ConnectivityBrainNetworkTransformer(BrainNetworkTransformer):
    """Brain Network Transformer architecture for resting-state connectivity."""


class LateFusion(torch.nn.Module):
    """Average positive-class probabilities from per-type models."""

    def forward(self, probabilities: torch.Tensor) -> torch.Tensor:
        if probabilities.ndim != 2 or probabilities.shape[1] < 1:
            raise ValueError(
                "Expected a (batch, models) tensor of positive-class probabilities"
            )
        if not torch.isfinite(probabilities).all() or (
            (probabilities < 0) | (probabilities > 1)
        ).any():
            raise ValueError("Probabilities must be finite values in [0, 1]")
        positive = probabilities.mean(dim=1)
        return torch.stack((1 - positive, positive), dim=1)


MODEL_CLASSES = {
    "logistic_regression": LogisticRegressionModel,
    "xgboost": XGBoostModel,
    "cognition_logistic_regression": CognitionLogisticRegression,
    "structure_logistic_regression": StructureLogisticRegression,
    "connectivity_logistic_regression": ConnectivityLogisticRegression,
    "cognition_xgboost": CognitionXGBoost,
    "structure_xgboost": StructureXGBoost,
    "connectivity_xgboost": ConnectivityXGBoost,
    "combined_xgboost": CombinedXGBoost,
    "cognition_ft_transformer": CognitionFTTransformer,
    "structure_ft_transformer": StructureFTTransformer,
    "connectivity_brain_network_transformer": ConnectivityBrainNetworkTransformer,
    "late_fusion": LateFusion,
}
