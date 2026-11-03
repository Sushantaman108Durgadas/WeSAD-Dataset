"""Permutation importance and plot generation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance


def save_permutation_importance(
    model,
    features: pd.DataFrame,
    labels,
    output: Path,
    random_state: int = 42,
    repeats: int = 10,
) -> pd.DataFrame:
    result = permutation_importance(
        model,
        features,
        labels,
        scoring="f1_macro",
        n_repeats=repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    ranking = pd.DataFrame(
        {
            "feature": features.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, kind="stable")
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    ranking.to_csv(output / "feature_importance.csv", index=False)

    ordered = ranking.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 11))
    ax.barh(ordered["feature"], ordered["importance_mean"], xerr=ordered["importance_std"])
    ax.set_xlabel("Macro-F1 decrease after permutation")
    ax.set_title("Permutation feature importance (validation set)")
    fig.tight_layout()
    fig.savefig(output / "feature_importance.png", dpi=180)
    plt.close(fig)
    return ranking
