from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    hinge_loss,
    log_loss,
    normalized_mutual_info_score,
)

from .config import N_CLASSES


def build_sgd_classifier(
    family: str,
    *,
    alpha: float,
    eta0: float,
    average: bool,
    seed: int,
) -> SGDClassifier:
    if family == "logistic_regression":
        loss = "log_loss"
    elif family == "linear_svm":
        loss = "hinge"
    else:
        raise ValueError(f"未知的 SGD 模型类型: {family}")
    return SGDClassifier(
        loss=loss,
        penalty="l2",
        alpha=float(alpha),
        fit_intercept=True,
        learning_rate="invscaling",
        eta0=float(eta0),
        power_t=0.25,
        max_iter=1,
        tol=None,
        shuffle=False,
        random_state=seed,
        average=bool(average),
    )


def family_loss_name(family: str) -> str:
    return "log_loss" if family == "logistic_regression" else "hinge_loss"


def _evaluate_loss(
    model: SGDClassifier,
    X: np.ndarray,
    y: np.ndarray,
    family: str,
) -> float:
    if family == "logistic_regression":
        # Stable OvR probability normalization. Clipping prevents overflow when
        # a few samples have large margins after many SGD updates.
        scores = np.clip(model.decision_function(X), -30.0, 30.0)
        probabilities = expit(scores)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        return float(
            log_loss(
                y,
                probabilities,
                labels=np.arange(N_CLASSES),
            )
        )
    scores = model.decision_function(X)
    return float(hinge_loss(y, scores, labels=np.arange(N_CLASSES)))


def fit_sgd(
    family: str,
    *,
    alpha: float,
    eta0: float,
    average: bool,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    seed: int,
) -> tuple[SGDClassifier, float]:
    """Shuffle manually because partial_fit does not shuffle the input."""
    model = build_sgd_classifier(
        family, alpha=alpha, eta0=eta0, average=average, seed=seed
    )
    classes = np.arange(N_CLASSES, dtype=np.int64)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for _ in range(int(epochs)):
        order = rng.permutation(len(y_train))
        model.partial_fit(X_train[order], y_train[order], classes=classes)
    return model, time.perf_counter() - start


def fit_sgd_with_curve(
    family: str,
    *,
    alpha: float,
    eta0: float,
    average: float | bool,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    seed: int,
) -> tuple[SGDClassifier, pd.DataFrame, float]:
    """Train one epoch at a time and log train/validation accuracy and loss."""
    model = build_sgd_classifier(
        family, alpha=alpha, eta0=eta0, average=bool(average), seed=seed
    )
    classes = np.arange(N_CLASSES, dtype=np.int64)
    rng = np.random.default_rng(seed)
    records: list[dict[str, float | int | str]] = []
    start = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        epoch_start = time.perf_counter()
        order = rng.permutation(len(y_train))
        model.partial_fit(X_train[order], y_train[order], classes=classes)
        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)
        train_loss = _evaluate_loss(model, X_train, y_train, family)
        val_loss = _evaluate_loss(model, X_val, y_val, family)
        records.append(
            {
                "epoch": epoch,
                "train_accuracy": float(
                    accuracy_score(y_train, train_predictions)
                ),
                "val_accuracy": float(accuracy_score(y_val, val_predictions)),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "loss_name": family_loss_name(family),
                "epoch_seconds": time.perf_counter() - epoch_start,
            }
        )
    total_seconds = time.perf_counter() - start
    return model, pd.DataFrame(records), total_seconds


def train_random_forest_with_curve(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    n_jobs: int = -1,
    tree_stages: tuple[int, ...] = (20, 40, 60, 80, 100, 120, 150, 180),
) -> dict[str, Any]:
    """Use warm_start to record accuracy as the number of trees grows."""
    model = RandomForestClassifier(
        n_estimators=tree_stages[0],
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        warm_start=True,
        n_jobs=n_jobs,
        random_state=seed,
    )
    records: list[dict[str, float | int]] = []
    start = time.perf_counter()
    for n_trees in tree_stages:
        stage_start = time.perf_counter()
        model.n_estimators = int(n_trees)
        model.fit(X_train, y_train)
        records.append(
            {
                "n_estimators": int(n_trees),
                "train_accuracy": float(model.score(X_train, y_train)),
                "val_accuracy": float(model.score(X_val, y_val)),
                "stage_seconds": time.perf_counter() - stage_start,
            }
        )
    total_seconds = time.perf_counter() - start
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    params = {
        "n_estimators": int(model.n_estimators),
        "max_features": "sqrt",
        "min_samples_leaf": 1,
        "max_depth": None,
        "warm_start": True,
    }
    return {
        "curve": pd.DataFrame(records),
        "y_val_pred": y_val_pred,
        "y_test_pred": y_test_pred,
        "train_seconds": total_seconds,
        "params": params,
    }


def _cluster_to_label_mapping(
    y_true: np.ndarray, clusters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    matrix = confusion_matrix(
        y_true, clusters, labels=np.arange(N_CLASSES)
    )
    row_ind, col_ind = linear_sum_assignment(-matrix)
    mapping = np.zeros(N_CLASSES, dtype=np.int64)
    mapping[col_ind] = row_ind
    return mapping, matrix


def train_kmeans(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Cluster without labels, then align clusters to classes for evaluation."""
    model = MiniBatchKMeans(
        n_clusters=N_CLASSES,
        init="k-means++",
        n_init=5,
        batch_size=2048,
        max_iter=200,
        tol=1e-4,
        reassignment_ratio=0.01,
        random_state=seed,
    )
    start = time.perf_counter()
    train_clusters = model.fit_predict(X_train)
    train_seconds = time.perf_counter() - start
    mapping, train_confusion = _cluster_to_label_mapping(
        y_train, train_clusters
    )
    val_clusters = model.predict(X_val)
    test_clusters = model.predict(X_test)
    y_val_pred = mapping[val_clusters]
    y_test_pred = mapping[test_clusters]
    train_purity = float(train_confusion.max(axis=0).sum() / len(y_train))
    extra = {
        "adjusted_rand_index": float(
            adjusted_rand_score(y_test, test_clusters)
        ),
        "normalized_mutual_info": float(
            normalized_mutual_info_score(y_test, test_clusters)
        ),
        "train_cluster_purity": train_purity,
        "inertia": float(model.inertia_),
        "mini_batches_seen": int(model.n_iter_),
        "cluster_to_label": {
            str(cluster): int(label)
            for cluster, label in enumerate(mapping.tolist())
        },
        "test_cluster_counts": {
            str(cluster): int(count)
            for cluster, count in zip(*np.unique(test_clusters, return_counts=True))
        },
    }
    return {
        "y_val_pred": y_val_pred,
        "y_test_pred": y_test_pred,
        "train_seconds": train_seconds,
        "params": {
            "n_clusters": N_CLASSES,
            "init": "k-means++",
            "n_init": 5,
            "batch_size": 2048,
            "max_iter": 200,
        },
        "extra": extra,
    }


def _validation_summary(
    y_val: np.ndarray, predictions: np.ndarray
) -> tuple[float, float]:
    return (
        float(accuracy_score(y_val, predictions)),
        float(
            f1_score(
                y_val,
                predictions,
                labels=np.arange(N_CLASSES),
                average="macro",
                zero_division=0,
            )
        ),
    )


def optimize_sgd_model(
    *,
    family: str,
    eta0_grid: tuple[float, ...],
    alpha_grid: tuple[float, ...],
    average_options: tuple[bool, ...],
    search_epochs: int,
    final_epochs: int,
    seed: int,
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    X_test_scaled: np.ndarray,
    scaler: Any,
    feature_config: dict[str, Any],
    class_names: list[str],
    logger=None,
) -> dict[str, Any]:
    """Tune parameters and compare PCA / SelectKBest variants on validation."""
    loss_name = family_loss_name(family)

    tuning_records: list[dict[str, Any]] = []
    # Stage 1: learning-rate scale and Polyak-Ruppert averaging.
    for eta0 in eta0_grid:
        for average in average_options:
            model, fit_seconds = fit_sgd(
                family,
                alpha=1e-3,
                eta0=eta0,
                average=average,
                X_train=X_train_scaled,
                y_train=y_train,
                epochs=search_epochs,
                seed=seed,
            )
            predictions = model.predict(X_val_scaled)
            val_accuracy, val_macro_f1 = _validation_summary(
                y_val, predictions
            )
            val_loss = _evaluate_loss(model, X_val_scaled, y_val, family)
            tuning_records.append(
                {
                    "phase": "eta0与average",
                    "eta0": float(eta0),
                    "alpha": 1e-3,
                    "average": bool(average),
                    "val_accuracy": val_accuracy,
                    "val_macro_f1": val_macro_f1,
                    "val_loss": val_loss,
                    "loss_name": loss_name,
                    "fit_seconds": fit_seconds,
                }
            )
            if logger:
                logger.info(
                    "  [搜索 1/2] eta0=%g, average=%s -> val_acc=%.4f",
                    eta0,
                    average,
                    val_accuracy,
                )
    first_stage = pd.DataFrame(tuning_records).sort_values(
        ["val_accuracy", "val_macro_f1", "val_loss"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    best_first = first_stage.iloc[0]
    best_eta0 = float(best_first["eta0"])
    best_average = bool(best_first["average"])

    # Stage 2: regularization strength around the selected schedule.
    for alpha in alpha_grid:
        model, fit_seconds = fit_sgd(
            family,
            alpha=alpha,
            eta0=best_eta0,
            average=best_average,
            X_train=X_train_scaled,
            y_train=y_train,
            epochs=search_epochs,
            seed=seed,
        )
        predictions = model.predict(X_val_scaled)
        val_accuracy, val_macro_f1 = _validation_summary(y_val, predictions)
        val_loss = _evaluate_loss(model, X_val_scaled, y_val, family)
        tuning_records.append(
            {
                "phase": "alpha",
                "eta0": best_eta0,
                "alpha": float(alpha),
                "average": best_average,
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_macro_f1,
                "val_loss": val_loss,
                "loss_name": loss_name,
                "fit_seconds": fit_seconds,
            }
        )
        if logger:
            logger.info(
                "  [搜索 2/2] alpha=%g -> val_acc=%.4f",
                alpha,
                val_accuracy,
            )
    tuning_df = pd.DataFrame(tuning_records)
    tuning_sorted = tuning_df.sort_values(
        ["val_accuracy", "val_macro_f1", "val_loss"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    best_tuning = tuning_sorted.iloc[0]
    best_alpha = float(best_tuning["alpha"])
    best_average = bool(best_tuning["average"])
    best_eta0 = float(best_tuning["eta0"])

    candidates: list[dict[str, Any]] = [
        {
            "strategy": "full_features",
            "detail": "全部特征 + 调参",
            "n_features": int(X_train_scaled.shape[1]),
            "selection_k": np.nan,
            "val_accuracy": float(best_tuning["val_accuracy"]),
            "val_macro_f1": float(best_tuning["val_macro_f1"]),
            "val_loss": float(best_tuning["val_loss"]),
            "fit_seconds": float(best_tuning["fit_seconds"]),
        }
    ]

    # Univariate ANOVA F-score feature selection. Only training data is used.
    f_scores, _ = f_classif(X_train_scaled, y_train)
    f_scores = np.nan_to_num(
        np.asarray(f_scores, dtype=np.float64),
        nan=0.0,
        posinf=np.finfo(np.float64).max,
        neginf=0.0,
    )
    ranked_indices = np.argsort(f_scores)[::-1]
    selection_scores = pd.DataFrame(
        {
            "feature_index": np.arange(len(f_scores), dtype=np.int64),
            "f_score": f_scores,
            "rank": np.empty_like(f_scores, dtype=np.int64),
        }
    )
    selection_scores.iloc[ranked_indices, selection_scores.columns.get_loc("rank")] = (
        np.arange(1, len(f_scores) + 1, dtype=np.int64)
    )
    selection_scores = selection_scores.sort_values("rank").reset_index(drop=True)

    max_features = X_train_scaled.shape[1]
    selection_k_values = [
        k for k in (128, 256, 384, 512, 640) if k <= max_features
    ]
    for k in selection_k_values:
        selected_indices = ranked_indices[:k]
        model, fit_seconds = fit_sgd(
            family,
            alpha=best_alpha,
            eta0=best_eta0,
            average=best_average,
            X_train=X_train_scaled[:, selected_indices],
            y_train=y_train,
            epochs=search_epochs,
            seed=seed,
        )
        predictions = model.predict(X_val_scaled[:, selected_indices])
        val_accuracy, val_macro_f1 = _validation_summary(y_val, predictions)
        val_loss = _evaluate_loss(
            model, X_val_scaled[:, selected_indices], y_val, family
        )
        candidates.append(
            {
                "strategy": "select_k_best",
                "detail": f"SelectKBest (k={k})",
                "n_features": int(k),
                "selection_k": int(k),
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_macro_f1,
                "val_loss": val_loss,
                "fit_seconds": fit_seconds,
            }
        )
        if logger:
            logger.info(
                "  [特征选择] SelectKBest k=%d -> val_acc=%.4f",
                k,
                val_accuracy,
            )

    # PCA is fitted on the standardized training set only.
    pca_k_values = [k for k in (64, 128, 256, 400) if k <= max_features]
    pca = PCA(
        n_components=max(pca_k_values),
        svd_solver="randomized",
        random_state=seed,
    )
    pca_start = time.perf_counter()
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)
    pca_fit_seconds = time.perf_counter() - pca_start
    for k in pca_k_values:
        model, fit_seconds = fit_sgd(
            family,
            alpha=best_alpha,
            eta0=best_eta0,
            average=best_average,
            X_train=X_train_pca[:, :k],
            y_train=y_train,
            epochs=search_epochs,
            seed=seed,
        )
        predictions = model.predict(X_val_pca[:, :k])
        val_accuracy, val_macro_f1 = _validation_summary(y_val, predictions)
        val_loss = _evaluate_loss(model, X_val_pca[:, :k], y_val, family)
        candidates.append(
            {
                "strategy": "pca",
                "detail": f"PCA (n_components={k})",
                "n_features": int(k),
                "selection_k": int(k),
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_macro_f1,
                "val_loss": val_loss,
                "fit_seconds": fit_seconds + pca_fit_seconds / len(pca_k_values),
            }
        )
        if logger:
            logger.info(
                "  [PCA 降维] n_components=%d -> val_acc=%.4f",
                k,
                val_accuracy,
            )

    candidates_df = pd.DataFrame(candidates)
    candidates_df["selected"] = False
    best_index = int(
        candidates_df.sort_values(
            ["val_accuracy", "val_macro_f1", "val_loss"],
            ascending=[False, False, True],
            kind="mergesort",
        ).index[0]
    )
    candidates_df.loc[best_index, "selected"] = True
    best_candidate = candidates_df.loc[best_index].to_dict()
    strategy = str(best_candidate["strategy"])

    selected_indices: np.ndarray | None = None
    pca_components: int | None = None
    if strategy == "full_features":
        X_train_final = X_train_scaled
        X_val_final = X_val_scaled
        X_test_final = X_test_scaled
        n_features_final = int(X_train_scaled.shape[1])
    elif strategy == "select_k_best":
        k = int(best_candidate["selection_k"])
        selected_indices = ranked_indices[:k].astype(np.int64)
        X_train_final = X_train_scaled[:, selected_indices]
        X_val_final = X_val_scaled[:, selected_indices]
        X_test_final = X_test_scaled[:, selected_indices]
        n_features_final = k
    elif strategy == "pca":
        k = int(best_candidate["selection_k"])
        pca_components = k
        X_train_final = X_train_pca[:, :k]
        X_val_final = X_val_pca[:, :k]
        X_test_final = pca.transform(X_test_scaled)[:, :k]
        n_features_final = k
    else:
        raise RuntimeError(f"未知优化策略: {strategy}")

    final_model, final_curve, final_train_seconds = fit_sgd_with_curve(
        family,
        alpha=best_alpha,
        eta0=best_eta0,
        average=best_average,
        X_train=X_train_final,
        y_train=y_train,
        X_val=X_val_final,
        y_val=y_val,
        epochs=final_epochs,
        seed=seed,
    )
    y_val_pred = final_model.predict(X_val_final)
    y_test_pred = final_model.predict(X_test_final)
    val_accuracy, val_macro_f1 = _validation_summary(y_val, y_val_pred)
    model_key = f"optimized_{family}"

    explained = pca.explained_variance_ratio_.astype(np.float64)
    explained_df = pd.DataFrame(
        {
            "component": np.arange(1, len(explained) + 1),
            "explained_variance_ratio": explained,
            "cumulative_explained_variance": np.cumsum(explained),
        }
    )

    bundle = {
        "model_key": model_key,
        "family": family,
        "loss": "log_loss" if family == "logistic_regression" else "hinge",
        "strategy": strategy,
        "n_features": n_features_final,
        "alpha": best_alpha,
        "eta0": best_eta0,
        "average": best_average,
        "epochs": int(final_epochs),
        "scaler": scaler,
        "pca": pca if strategy == "pca" else None,
        "pca_components": pca_components,
        "selected_indices": selected_indices,
        "classifier": final_model,
        "feature_config": feature_config,
        "class_names": class_names,
    }
    return {
        "model_key": model_key,
        "family": family,
        "strategy": strategy,
        "detail": str(best_candidate["detail"]),
        "n_features": n_features_final,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_macro_f1,
        "alpha": best_alpha,
        "eta0": best_eta0,
        "average": best_average,
        "curve": final_curve,
        "y_val_pred": y_val_pred,
        "y_test_pred": y_test_pred,
        "train_seconds": final_train_seconds,
        "params": {
            "alpha": best_alpha,
            "eta0": best_eta0,
            "average": best_average,
            "epochs": int(final_epochs),
            "feature_strategy": strategy,
            "n_features": n_features_final,
        },
        "tuning_df": tuning_df,
        "candidates_df": candidates_df,
        "explained_df": explained_df,
        "selection_scores": selection_scores,
        "bundle": bundle,
    }


def predict_from_bundle(
    raw_features: np.ndarray, bundle: dict[str, Any]
) -> np.ndarray:
    """Prediction helper proving the saved preprocessing + model can be reused."""
    transformed = bundle["scaler"].transform(raw_features)
    if bundle["strategy"] == "select_k_best":
        transformed = transformed[:, bundle["selected_indices"]]
    elif bundle["strategy"] == "pca":
        transformed = bundle["pca"].transform(transformed)[
            :, : bundle["pca_components"]
        ]
    return bundle["classifier"].predict(transformed)

