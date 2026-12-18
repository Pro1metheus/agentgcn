"""Cross-validation splitters and YAML config loader for ABIDE I."""

from pathlib import Path
import numpy as np
import yaml
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path = PROJECT_ROOT / "configs" / "abide.yaml") -> dict:
    """Load experiment settings (CV seed, fold count, small-site policy) from YAML."""
    with open(config_path, "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def get_kfold_splits(
    asd_labels: np.ndarray,
    n_splits: int = 10,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return stratified k-fold (train_indices, test_indices) splits with a fixed seed.

    Note: 10-fold CV mixes subjects from all imaging sites into both train and test folds,
    so it measures pooled accuracy rather than generalization to an unseen hospital/scanner.
    """
    stratified_kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy_features = np.zeros(len(asd_labels))
    return list(stratified_kfold.split(dummy_features, asd_labels))


def get_loso_splits(sites: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return leave-one-site-out (held_out_site, train_indices, test_indices) splits.

    Each fold trains on 19 sites and tests on 1 completely unseen site, preventing any
    scanner or site-specific signature from helping test predictions.
    """
    leave_one_site_out = LeaveOneGroupOut()
    dummy_features = np.zeros(len(sites))
    return [
        (str(sites[test_indices[0]]), train_indices, test_indices)
        for train_indices, test_indices in leave_one_site_out.split(dummy_features, groups=sites)
    ]
