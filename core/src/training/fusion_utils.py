"""Current anchor feature selection; fitted class names retained for serialization."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.training.feature_inputs import COMPONENT_PREFIXES,columns_with_prefixes

@dataclass(frozen=True)
class SelectedFeature:
    column: str
    train_auroc: float
    effect_size: float
    direction: int
    median: float


@dataclass
class AlphaRankExpert:
    selected: list[SelectedFeature]


def rank_univariate_features(
    frame: pd.DataFrame,
    labels: np.ndarray,
    columns: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        median = float(np.nanmedian(values)) if finite.any() else 0.0
        values = np.where(finite, values, median)
        if not np.isfinite(values).all() or np.ptp(values) == 0:
            auc = 0.5
        else:
            auc = float(roc_auc_score(labels, values))
        direction = 1 if auc >= 0.5 else -1
        rows.append(
            {
                "column": str(column),
                "train_auroc": auc,
                "effect_size": abs(auc - 0.5),
                "direction": direction,
                "median": median,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["effect_size", "column"], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )


def select_alpha_expert(
    frame: pd.DataFrame,
    labels: np.ndarray,
    top_k: int,
) -> tuple[AlphaRankExpert, pd.DataFrame]:
    alpha_columns = columns_with_prefixes(frame.columns, COMPONENT_PREFIXES["alphagenome"])
    ranking = rank_univariate_features(frame, labels, alpha_columns)
    if top_k < 1 or top_k > len(ranking):
        raise ValueError(f"alpha_top_k must be between 1 and {len(ranking)}, got {top_k}")
    selected = [SelectedFeature(**row) for row in ranking.head(top_k).to_dict(orient="records")]
    return AlphaRankExpert(selected=selected), ranking
