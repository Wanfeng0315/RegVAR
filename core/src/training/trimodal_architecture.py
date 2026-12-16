"""Frozen three-modal branch architecture and prediction functions."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def fit_compressed_expert(
    matrix: np.ndarray,
    labels: np.ndarray,
    *,
    n_components: int,
    c_value: float,
    seed: int,
    iterated_power: int,
) -> dict:
    if n_components < 1 or n_components >= min(matrix.shape):
        raise ValueError(
            f"n_components={n_components} must be below min(shape)={min(matrix.shape)}"
        )
    # Fit even on complete training data: an external cohort can introduce NaNs.
    # Preserve the column count when an entire training column is unavailable.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    values = np.where(np.isfinite(matrix), matrix, np.nan)
    values = imputer.fit_transform(values).astype(np.float32, copy=False)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values).astype(np.float32, copy=False)
    compressor = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=seed,
        iterated_power=iterated_power,
    )
    compressed = compressor.fit_transform(scaled)
    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=3000,
        random_state=seed,
        solver="lbfgs",
    )
    classifier.fit(compressed, labels)
    return {
        "imputer": imputer,
        "scaler": scaler,
        "compressor": compressor,
        "classifier": classifier,
        "input_dim": int(matrix.shape[1]),
        "output_dim": int(n_components),
        "explained_variance": float(compressor.explained_variance_ratio_.sum()),
        "C": float(c_value),
    }


def predict_compressed_expert(expert: dict, matrix: np.ndarray) -> np.ndarray:
    values = np.where(np.isfinite(matrix), matrix, np.nan)
    if expert["imputer"] is not None:
        values = expert["imputer"].transform(values).astype(np.float32, copy=False)
    scaled = expert["scaler"].transform(values).astype(np.float32, copy=False)
    compressed = expert["compressor"].transform(scaled)
    return expert["classifier"].predict_proba(compressed)[:, 1]
