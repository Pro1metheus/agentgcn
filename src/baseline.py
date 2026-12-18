"""Leak-free scikit-learn baselines (10-fold & LOSO) and site-confound check."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_abide_aal
from src.splits import get_kfold_splits, get_loso_splits, load_config


def compute_classification_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    decision_scores: np.ndarray,
) -> dict[str, float]:
    """Compute accuracy, ROC-AUC, sensitivity (ASD recall), and specificity (Control recall)."""
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "roc_auc": float(roc_auc_score(true_labels, decision_scores)),
        "sensitivity": float(recall_score(true_labels, predicted_labels, pos_label=1)),
        "specificity": float(recall_score(true_labels, predicted_labels, pos_label=0)),
    }


def build_leak_free_pipeline(
    model_name: str,
    seed: int,
    num_selected_features: int = 1000,
) -> Pipeline:
    """Build a Pipeline where scaling and ANOVA feature selection fit on training folds only."""
    classifier = (
        LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
        if model_name == "LogReg"
        else LinearSVC(max_iter=5000, C=0.1, random_state=seed)
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("feature_selector", SelectKBest(f_classif, k=num_selected_features)),
        ("classifier", classifier),
    ])


def predict_class_and_score(
    fitted_pipeline: Pipeline,
    test_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted binary labels and continuous confidence scores for ROC-AUC."""
    predicted_labels = fitted_pipeline.predict(test_features)
    if hasattr(fitted_pipeline, "predict_proba"):
        decision_scores = fitted_pipeline.predict_proba(test_features)[:, 1]
    else:
        # LinearSVC outputs signed margin distances rather than probabilities.
        decision_scores = fitted_pipeline.decision_function(test_features)
    return predicted_labels, decision_scores


def evaluate_splits(
    connectivity_features: np.ndarray,
    asd_labels: np.ndarray,
    splits: list,
    model_name: str,
    seed: int,
    num_selected_features: int = 1000,
    is_loso: bool = False,
) -> tuple[dict[str, float], list[dict]]:
    """Run leak-free CV over splits; return pooled OOF metrics and per-fold/per-site metrics."""
    num_subjects = len(asd_labels)
    oof_predictions = np.empty(num_subjects, dtype=np.int64)
    oof_decision_scores = np.empty(num_subjects, dtype=np.float64)
    fold_metrics_rows = []

    for fold_idx, split_entry in enumerate(splits):
        if is_loso:
            held_out_name, train_indices, test_indices = split_entry
        else:
            held_out_name = f"fold_{fold_idx}"
            train_indices, test_indices = split_entry

        pipeline = build_leak_free_pipeline(model_name, seed=seed, num_selected_features=num_selected_features)
        pipeline.fit(connectivity_features[train_indices], asd_labels[train_indices])

        test_predictions, test_scores = predict_class_and_score(pipeline, connectivity_features[test_indices])
        oof_predictions[test_indices] = test_predictions
        oof_decision_scores[test_indices] = test_scores

        fold_metrics = compute_classification_metrics(asd_labels[test_indices], test_predictions, test_scores)
        fold_metrics_rows.append({
            "model": model_name,
            "fold": held_out_name,
            "n_subjects": int(len(test_indices)),
            "n_asd": int((asd_labels[test_indices] == 1).sum()),
            "n_ctrl": int((asd_labels[test_indices] == 0).sum()),
            **fold_metrics,
        })

    # Pool every subject's out-of-fold prediction so small sites do not dominate the overall score.
    pooled_metrics = compute_classification_metrics(asd_labels, oof_predictions, oof_decision_scores)
    return pooled_metrics, fold_metrics_rows


def evaluate_site_confound(
    connectivity_features: np.ndarray,
    sites: np.ndarray,
    n_splits: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Check how easily a linear classifier predicts imaging site (SITE_ID) from connectivity."""
    site_kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_site_predictions = np.empty(len(sites), dtype=sites.dtype)

    for train_indices, test_indices in site_kfold.split(connectivity_features, sites):
        site_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, C=0.1, random_state=seed)),
        ])
        site_pipeline.fit(connectivity_features[train_indices], sites[train_indices])
        oof_site_predictions[test_indices] = site_pipeline.predict(connectivity_features[test_indices])

    _, site_counts = np.unique(sites, return_counts=True)
    return {
        "site_pred_accuracy": float(accuracy_score(sites, oof_site_predictions)),
        "site_pred_balanced_acc": float(balanced_accuracy_score(sites, oof_site_predictions)),
        "majority_site_baseline": float(site_counts.max() / len(sites)),
        "uniform_chance": float(1.0 / len(site_counts)),
    }


def main() -> None:
    config = load_config()
    random_seed = config["cv"]["seed"]
    num_folds = config["cv"]["n_splits"]
    min_site_subjects = config["small_sites"]["min_subjects"]

    dataset = load_abide_aal(config["dataset"]["cache_path"])
    connectivity_features = dataset["X"]
    asd_labels = dataset["y"]
    sites = dataset["site"]

    kfold_splits = get_kfold_splits(asd_labels, n_splits=num_folds, seed=random_seed)
    loso_splits = get_loso_splits(sites)

    summary_rows = []
    loso_per_site_rows = []

    for model_name in ("LogReg", "LinearSVC"):
        kfold_pooled, kfold_rows = evaluate_splits(
            connectivity_features, asd_labels, kfold_splits, model_name, seed=random_seed, is_loso=False
        )
        loso_pooled, loso_rows = evaluate_splits(
            connectivity_features, asd_labels, loso_splits, model_name, seed=random_seed, is_loso=True
        )

        summary_rows.append({
            "model": model_name,
            "eval": f"{num_folds}-fold_pooled",
            **kfold_pooled,
            "fold_acc_std": float(pd.DataFrame(kfold_rows)["accuracy"].std()),
        })
        summary_rows.append({
            "model": model_name,
            "eval": "LOSO_pooled",
            **loso_pooled,
            "fold_acc_std": float(pd.DataFrame(loso_rows)["accuracy"].std()),
        })

        for site_row in loso_rows:
            site_row["small_site"] = site_row["n_subjects"] < min_site_subjects
            loso_per_site_rows.append(site_row)

    site_confound_metrics = evaluate_site_confound(
        connectivity_features, sites, n_splits=num_folds, seed=random_seed
    )

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)
    loso_per_site_df = pd.DataFrame(loso_per_site_rows)
    site_confound_df = pd.DataFrame([site_confound_metrics])

    summary_df.to_csv(results_dir / "baseline_summary.csv", index=False)
    loso_per_site_df.to_csv(results_dir / "baseline_loso_per_site.csv", index=False)
    site_confound_df.to_csv(results_dir / "site_confound_check.csv", index=False)

    print("\n=== Baseline Summary (10-fold vs LOSO pooled) ===")
    print(summary_df.to_string(index=False, float_format=lambda val: f"{val:.4f}"))
    print("\n=== Site Confound Check (predicting SITE_ID from connectivity) ===")
    print(site_confound_df.to_string(index=False, float_format=lambda val: f"{val:.4f}"))
    print("\n=== Per-Site LOSO (LogReg) ===")
    logreg_sites_df = loso_per_site_df[loso_per_site_df["model"] == "LogReg"].drop(columns=["model"])
    print(logreg_sites_df.to_string(index=False, float_format=lambda val: f"{val:.4f}"))


if __name__ == "__main__":
    main()
