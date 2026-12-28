"""Supervised, Calibrated, GPU Deep Learning, and Unsupervised PdM Models.

Includes:
  - ClipToTrainRange (leakage-safe sklearn transformer)
  - Calibrated LogReg, RandomForest, XGBoost (auto CUDA GPU `device="cuda"`)
  - Platt / Isotonic Probability Calibrator (fixes LogReg/XGB 0-1 saturation)
  - PyTorch `TransformerFusionLiteClassifier` (GPU AMP mixed precision)
  - Unsupervised `IsolationForestDetector` & PyTorch `LSTMAutoencoderDetector`
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover
    HAS_TORCH = False
    HAS_CUDA = False


class ClipToTrainRange(BaseEstimator, TransformerMixin):
    """Clip feature columns to percentile training bounds to prevent LogReg blowups."""

    def __init__(self, low_q: float = 0.001, high_q: float = 0.999):
        self.low_q = low_q
        self.high_q = high_q

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64)
        self.low_ = np.nanquantile(arr, self.low_q, axis=0)
        self.high_ = np.nanquantile(arr, self.high_q, axis=0)
        self.low_ = np.nan_to_num(self.low_, nan=-1e6)
        self.high_ = np.nan_to_num(self.high_, nan=1e6)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.low_, self.high_)


class PostHocCalibrator(BaseEstimator, ClassifierMixin):
    """Wraps a fitted binary classifier with Platt (sigmoid) or Isotonic calibration.

    Calibrates raw scores strictly on held-out validation data so class_weight='balanced'
    and scale_pos_weight do not distort operational risk probabilities or destabilize
    alarm thresholds across unseen pumps.
    """

    def __init__(self, base_estimator: Any, method: str = "sigmoid"):
        self.base_estimator = base_estimator
        self.method = method
        self.calibrator_ = None
        self.classes_ = np.array([0, 1])

    def fit_calibrator(self, X_val: np.ndarray, y_val: np.ndarray) -> "PostHocCalibrator":
        raw_probs = np.clip(self.base_estimator.predict_proba(X_val)[:, 1], 1e-6, 1.0 - 1e-6)
        if len(np.unique(y_val)) < 2 or int(np.sum(y_val)) < 5:
            self.calibrator_ = None
            return self

        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(raw_probs, y_val)
            self.calibrator_ = iso
        else:
            # Platt scaling in log-odds space
            logits = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(logits, y_val)
            self.calibrator_ = lr
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_probs = np.clip(self.base_estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        if self.calibrator_ is None:
            cal = raw_probs
        elif self.method == "isotonic":
            cal = np.clip(self.calibrator_.predict(raw_probs), 0.0, 1.0)
        else:
            logits = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
            cal = self.calibrator_.predict_proba(logits)[:, 1]
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def build_tabular_model(
    name: str,
    y_train: np.ndarray,
    params: dict[str, Any] | None = None,
    clip_logreg: bool = True,
    use_gpu: bool = False,
):
    """Build an untrained tabular model with optional Optuna hyperparameters & CUDA GPU."""
    p = params or {}

    if name == "LogReg":
        steps = [("impute", SimpleImputer(strategy="median"))]
        if clip_logreg:
            steps.append(("clip", ClipToTrainRange()))
        steps.append(("scale", StandardScaler()))
        steps.append(
            (
                "model",
                LogisticRegression(
                    C=float(p.get("C", config.LOGREG_C)),
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=config.RANDOM_STATE,
                ),
            )
        )
        return Pipeline(steps)

    if name == "RF":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=int(p.get("n_estimators", 250)),
                        max_depth=p.get("max_depth", 12),
                        min_samples_leaf=int(p.get("min_samples_leaf", 5)),
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=config.RANDOM_STATE,
                    ),
                ),
            ]
        )

    if name == "XGB":
        neg = int((y_train == 0).sum())
        pos = int((y_train == 1).sum())
        spw = float(neg / max(pos, 1))
        device = "cuda" if (use_gpu and HAS_CUDA) else "cpu"
        return XGBClassifier(
            n_estimators=int(p.get("n_estimators", 250)),
            max_depth=int(p.get("max_depth", 4)),
            learning_rate=float(p.get("learning_rate", 0.08)),
            subsample=float(p.get("subsample", 0.85)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 2.0)),
            scale_pos_weight=spw,
            tree_method="hist",
            device=device,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )

    raise ValueError(f"Unknown tabular model '{name}'")


class IsolationForestDetector:
    """Unsupervised tabular anomaly detector trained strictly on normal pump operation.

    Designed as the zero-label fallback for Programmed's real flow-only SCADA feeds.
    """

    def __init__(self, contamination: float = 0.02, random_state: int = config.RANDOM_STATE):
        self.contamination = contamination
        self.random_state = random_state
        self.pipe_ = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=200,
                        contamination=contamination,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.score_min_ = -0.5
        self.score_max_ = 0.5

    def fit(self, X_normal: np.ndarray) -> "IsolationForestDetector":
        self.pipe_.fit(X_normal)
        raw = -self.pipe_.named_steps["iforest"].decision_function(
            self.pipe_.named_steps["scale"].transform(
                self.pipe_.named_steps["impute"].transform(X_normal)
            )
        )
        self.score_min_ = float(np.percentile(raw, 5))
        self.score_max_ = float(np.percentile(raw, 99.5))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xt = self.pipe_.named_steps["scale"].transform(
            self.pipe_.named_steps["impute"].transform(X)
        )
        anomaly_raw = -self.pipe_.named_steps["iforest"].decision_function(Xt)
        denom = max(self.score_max_ - self.score_min_, 1e-6)
        risk = np.clip((anomaly_raw - self.score_min_) / denom, 0.0, 1.0)
        return np.column_stack([1.0 - risk, risk])


# ---------------------------------------------------------------------------
# PyTorch GPU Deep Learning Models (TransformerFusionLite & LSTMAutoencoder)
# ---------------------------------------------------------------------------
if HAS_TORCH:

    class _TransformerFusionLiteNet(nn.Module):
        """Compact temporal Transformer encoder for (Batch, SeqLen, N_Sensors) windows."""

        def __init__(self, n_channels: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.15):
            super().__init__()
            self.in_proj = nn.Sequential(
                nn.Conv1d(n_channels, d_model, kernel_size=3, padding=1),
                nn.GELU(),
                nn.BatchNorm1d(d_model),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.head = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, C) -> Conv1d expects (B, C, T)
            h = self.in_proj(x.transpose(1, 2)).transpose(1, 2)
            h = self.encoder(h)
            pooled = torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1)
            return self.head(pooled).squeeze(-1)

    class TransformerFusionLiteClassifier:
        """Sklearn-style GPU-accelerated PyTorch Transformer classifier with AMP."""

        def __init__(
            self,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            lr: float = 1e-3,
            epochs: int = 12,
            batch_size: int = 128,
            use_gpu: bool = True,
        ):
            self.d_model = d_model
            self.nhead = nhead
            self.num_layers = num_layers
            self.lr = lr
            self.epochs = epochs
            self.batch_size = batch_size
            self.device = torch.device("cuda" if (use_gpu and HAS_CUDA) else "cpu")
            self.net_: _TransformerFusionLiteNet | None = None
            self.mean_: np.ndarray | None = None
            self.std_: np.ndarray | None = None

        def _scale(self, X_seq: np.ndarray, fit: bool = False) -> np.ndarray:
            if fit:
                flat = X_seq.reshape(-1, X_seq.shape[-1])
                self.mean_ = np.mean(flat, axis=0, keepdims=True)
                self.std_ = np.maximum(np.std(flat, axis=0, keepdims=True), 1e-4)
            return ((X_seq - self.mean_) / self.std_).astype(np.float32)

        def fit(self, X_seq: np.ndarray, y: np.ndarray) -> "TransformerFusionLiteClassifier":
            torch.manual_seed(config.RANDOM_STATE)
            Xs = self._scale(X_seq, fit=True)
            n_ch = Xs.shape[-1]
            self.net_ = _TransformerFusionLiteNet(
                n_channels=n_ch, d_model=self.d_model, nhead=self.nhead, num_layers=self.num_layers
            ).to(self.device)

            pos = float(np.sum(y == 1))
            neg = float(np.sum(y == 0))
            pos_weight = torch.tensor([min(neg / max(pos, 1.0), 50.0)], device=self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
            use_amp = self.device.type == "cuda"
            amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            ds = TensorDataset(torch.from_numpy(Xs), torch.from_numpy(y.astype(np.float32)))
            loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

            self.net_.train()
            for _ in range(self.epochs):
                for xb, yb in loader:
                    xb = xb.to(self.device, non_blocking=True)
                    yb = yb.to(self.device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = self.net_(xb)
                        loss = criterion(logits, yb)
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
            return self

        @torch.no_grad()
        def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
            assert self.net_ is not None
            Xs = self._scale(X_seq, fit=False)
            self.net_.eval()
            probs = []
            for start in range(0, len(Xs), self.batch_size * 2):
                xb = torch.from_numpy(Xs[start : start + self.batch_size * 2]).to(self.device)
                p = torch.sigmoid(self.net_(xb)).cpu().numpy()
                probs.append(p)
            p_all = np.concatenate(probs) if probs else np.array([], dtype=np.float32)
            return np.column_stack([1.0 - p_all, p_all])

    class _LSTMAutoencoderNet(nn.Module):
        def __init__(self, n_channels: int, hidden_dim: int = 32):
            super().__init__()
            self.encoder = nn.LSTM(n_channels, hidden_dim, batch_first=True)
            self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
            self.out_proj = nn.Linear(hidden_dim, n_channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, (h, _) = self.encoder(x)
            repeated = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
            dec, _ = self.decoder(repeated)
            return self.out_proj(dec)

    class LSTMAutoencoderDetector:
        """Unsupervised PyTorch GPU LSTM-Autoencoder trained on normal operation only."""

        def __init__(self, hidden_dim: int = 32, lr: float = 2e-3, epochs: int = 10, batch_size: int = 128, use_gpu: bool = True):
            self.hidden_dim = hidden_dim
            self.lr = lr
            self.epochs = epochs
            self.batch_size = batch_size
            self.device = torch.device("cuda" if (use_gpu and HAS_CUDA) else "cpu")
            self.net_: _LSTMAutoencoderNet | None = None
            self.mean_: np.ndarray | None = None
            self.std_: np.ndarray | None = None
            self.err_p50_ = 0.05
            self.err_p99_ = 1.0

        def _scale(self, X_seq: np.ndarray, fit: bool = False) -> np.ndarray:
            if fit:
                flat = X_seq.reshape(-1, X_seq.shape[-1])
                self.mean_ = np.mean(flat, axis=0, keepdims=True)
                self.std_ = np.maximum(np.std(flat, axis=0, keepdims=True), 1e-4)
            return ((X_seq - self.mean_) / self.std_).astype(np.float32)

        def fit(self, X_normal_seq: np.ndarray) -> "LSTMAutoencoderDetector":
            torch.manual_seed(config.RANDOM_STATE)
            Xs = self._scale(X_normal_seq, fit=True)
            self.net_ = _LSTMAutoencoderNet(Xs.shape[-1], self.hidden_dim).to(self.device)
            opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
            ds = TensorDataset(torch.from_numpy(Xs))
            loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

            self.net_.train()
            for _ in range(self.epochs):
                for (xb,) in loader:
                    xb = xb.to(self.device)
                    opt.zero_grad(set_to_none=True)
                    recon = self.net_(xb)
                    loss = torch.mean((recon - xb) ** 2)
                    loss.backward()
                    opt.step()

            train_err = self._recon_error(Xs)
            self.err_p50_ = float(np.percentile(train_err, 50))
            self.err_p99_ = float(np.percentile(train_err, 99.5))
            return self

        @torch.no_grad()
        def _recon_error(self, Xs: np.ndarray) -> np.ndarray:
            assert self.net_ is not None
            self.net_.eval()
            errs = []
            for start in range(0, len(Xs), self.batch_size * 2):
                xb = torch.from_numpy(Xs[start : start + self.batch_size * 2]).to(self.device)
                recon = self.net_(xb)
                mse = torch.mean((recon - xb) ** 2, dim=(1, 2)).cpu().numpy()
                errs.append(mse)
            return np.concatenate(errs) if errs else np.array([], dtype=np.float32)

        def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
            Xs = self._scale(X_seq, fit=False)
            errs = self._recon_error(Xs)
            denom = max(self.err_p99_ - self.err_p50_, 1e-6)
            risk = np.clip((errs - self.err_p50_) / (denom * 2.0), 0.0, 1.0)
            return np.column_stack([1.0 - risk, risk])
