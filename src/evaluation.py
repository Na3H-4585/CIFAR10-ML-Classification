from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from .config import DISPLAY_NAMES, N_CLASSES


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    labels = np.arange(N_CLASSES, dtype=np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "precision_weighted": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
    }


def classification_report_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    labels = np.arange(len(class_names), dtype=np.int64)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    rows: list[dict[str, Any]] = []
    for label in [*class_names, "accuracy", "macro avg", "weighted avg"]:
        values = report[label]
        if label == "accuracy" and not isinstance(values, dict):
            # scikit-learn >= 1.8 stores the overall accuracy as a scalar.
            rows.append(
                {
                    "label": label,
                    "precision": float(values),
                    "recall": float(values),
                    "f1_score": float(values),
                    "support": float(len(y_true)),
                }
            )
            continue
        rows.append(
            {
                "label": label,
                "precision": float(values.get("precision", 0.0)),
                "recall": float(values.get("recall", 0.0)),
                "f1_score": float(values.get("f1-score", 0.0)),
                "support": float(values.get("support", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def make_comparison_row(
    *,
    stage: str,
    model_key: str,
    method_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    val_accuracy: float,
    val_macro_f1: float,
    train_seconds: float,
    params: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "stage": stage,
        "model_key": model_key,
        "method": DISPLAY_NAMES.get(model_key, model_key),
        "method_type": method_type,
        **classification_metrics(y_true, y_pred),
        "val_accuracy": float(val_accuracy),
        "val_macro_f1": float(val_macro_f1),
        "train_seconds": float(train_seconds),
        "params": params or {},
    }
    if extra:
        row.update(extra)
    return row


def per_class_f1_table(
    results: list[dict[str, Any]],
    y_test: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    labels = np.arange(len(class_names), dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for result in results:
        scores = f1_score(
            y_test,
            result["y_test_pred"],
            labels=labels,
            average=None,
            zero_division=0,
        )
        row: dict[str, Any] = {"model_key": result["model_key"]}
        row.update(
            {name: float(score) for name, score in zip(class_names, scores)}
        )
        rows.append(row)
    return pd.DataFrame(rows)


def save_csv(dataframe: pd.DataFrame, path, *, index: bool = False) -> None:
    dataframe.to_csv(path, index=index, encoding="utf-8-sig")

