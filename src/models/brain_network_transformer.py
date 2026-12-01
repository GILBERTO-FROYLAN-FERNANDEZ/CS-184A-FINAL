"""
Brain Network Transformer (BNT) for resting-state functional connectivity.

After Kan et al. (2022), "Brain Network Transformer", NeurIPS. Each brain
region is one token; its features are its row of the connectivity matrix
(how strongly it connects to every other region). Self-attention across the
200 regions learns which regions and connection patterns matter, and an
orthonormal clustering readout (OCRead) pools regions into a few learned
clusters before the classifier head.

Sklearn-compatible so evaluation.py can tune, threshold and score it exactly
like logistic regression and XGBoost. Input is the flattened upper triangle
written by src/preprocessing/functional_mri.py (connectivity.csv, 19,900
edges for Schaefer-200), after evaluation.py's train-only imputer and scaler;
the full symmetric matrix is rebuilt inside the model.

Kept small and heavily regularized: there are only ~190 people.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted

# Tuning space for evaluation.py (Pipeline parameter names). The budget in
# configs/*.yaml (models.brain_network_transformer.tuning_budget) caps trials.
SEARCH_SPACE = {
    "model__d_model": [32, 64],
    "model__n_layers": [1, 2],
    "model__n_clusters": [4, 8],
    "model__dropout": [0.2, 0.4],
    "model__lr": [3e-4, 1e-3],
    "model__weight_decay": [1e-3, 1e-2, 1e-1],
    "model__epochs": [30, 60, 100],   # more only overfits ~150 training people
}


def _module(n_nodes: int, d_model: int, n_heads: int, n_layers: int,
            n_clusters: int, dropout: float):
    import torch
    from torch import nn

    class BNT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Sequential(nn.Linear(n_nodes, d_model), nn.LayerNorm(d_model))
            layer = nn.TransformerEncoderLayer(
                d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            # OCRead: cluster centres start orthonormal, then are learned.
            centres = torch.empty(n_clusters, d_model)
            nn.init.orthogonal_(centres)
            self.centres = nn.Parameter(centres)
            self.head = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(n_clusters * d_model, 32), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(32, 1))

        def forward(self, matrices: torch.Tensor) -> torch.Tensor:  # (B, N, N)
            nodes = self.encoder(self.embed(matrices))                # (B, N, d)
            assign = torch.softmax(nodes @ self.centres.T, dim=-1)    # (B, N, K)
            clusters = assign.transpose(1, 2) @ nodes                 # (B, K, d)
            return self.head(clusters.flatten(1)).squeeze(-1)         # (B,) logits

    return BNT()


class BrainNetworkTransformer(ClassifierMixin, BaseEstimator):
    """Binary classifier on flattened connectivity matrices (upper triangle, no diagonal)."""

    def __init__(self, n_nodes: int = 200, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, n_clusters: int = 8, dropout: float = 0.3,
                 lr: float = 1e-3, weight_decay: float = 1e-2, epochs: int = 100,
                 batch_size: int = 64, device: str = "auto", random_state: int = 0):
        # batch_size 64: per-step overhead dominates on ~150 people, so 32 is
        # ~3x slower with no clear benefit.
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_clusters = n_clusters
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device
        self.random_state = random_state

    # -- helpers -----------------------------------------------------------
    def _device(self):
        import torch
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _matrices(self, X, device):
        """(n, edges) -> (n, N, N) symmetric tensors with a zero diagonal."""
        import torch
        X = check_array(X, dtype=np.float32)
        expected = self.n_nodes * (self.n_nodes - 1) // 2
        if X.shape[1] != expected:
            raise ValueError(
                f"BrainNetworkTransformer expects {expected} edges for {self.n_nodes} regions "
                f"(connectivity.csv), got {X.shape[1]} features. The 28 network averages "
                "are not a matrix the model can use.")
        rows, cols = np.triu_indices(self.n_nodes, k=1)
        full = np.zeros((len(X), self.n_nodes, self.n_nodes), dtype=np.float32)
        full[:, rows, cols] = X
        full[:, cols, rows] = X
        return torch.from_numpy(full).to(device)

    # -- sklearn API ---------------------------------------------------------
    def fit(self, X, y):
        import torch
        from torch import nn

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("BrainNetworkTransformer is a binary classifier")
        self.n_features_in_ = np.asarray(X).shape[1]
        device = self._device()

        torch.manual_seed(self.random_state)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(self.random_state)
        generator = torch.Generator().manual_seed(self.random_state)

        matrices = self._matrices(X, device)
        target = torch.as_tensor(y == self.classes_[1], dtype=torch.float32, device=device)
        model = _module(self.n_nodes, self.d_model, self.n_heads, self.n_layers,
                        self.n_clusters, self.dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr,
                                      weight_decay=self.weight_decay)
        # Weight the loss so an unbalanced training fold doesn't push toward one class.
        positive = float(target.mean())
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor((1 - positive) / max(positive, 1e-6), device=device))

        model.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(matrices), generator=generator).to(device)
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(matrices[batch]), target[batch])
                loss.backward()
                optimizer.step()

        # Keep the fitted network on the CPU: cheap to pickle/clone, frees GPU memory.
        self.model_ = model.cpu().eval()
        return self

    def predict_proba(self, X):
        import torch
        check_is_fitted(self, "model_")
        device = self._device()
        model = self.model_.to(device)
        matrices = self._matrices(X, device)
        with torch.no_grad():
            logits = torch.cat([model(matrices[i:i + 64]) for i in range(0, len(matrices), 64)])
        self.model_ = model.cpu()
        positive = torch.sigmoid(logits).cpu().numpy().astype(float)
        return np.c_[1 - positive, positive]

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

    # -- saving (joblib/pickle) ------------------------------------------------
    # The network class is built inside _module(), which pickle can't reference, so
    # save only its weights and rebuild the network from the hyperparameters on load.
    def __getstate__(self):
        state = super().__getstate__()
        if "model_" in state:
            state = dict(state)
            state["model_"] = {k: v.detach().cpu() for k, v in state["model_"].state_dict().items()}
        return state

    def __setstate__(self, state):
        weights = state.get("model_")
        super().__setstate__(state)
        if isinstance(weights, dict):
            model = _module(self.n_nodes, self.d_model, self.n_heads, self.n_layers,
                            self.n_clusters, self.dropout)
            model.load_state_dict(weights)
            self.model_ = model.eval()
