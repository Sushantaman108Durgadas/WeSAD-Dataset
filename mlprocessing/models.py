"""WearTwin classifier definitions."""

from sklearn.ensemble import HistGradientBoostingClassifier


def make_hgb(random_state: int = 42) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=24,
        min_samples_leaf=80,
        l2_regularization=1.0,
        early_stopping=False,
        class_weight="balanced",
        random_state=random_state,
    )
