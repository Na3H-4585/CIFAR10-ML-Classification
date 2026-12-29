from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from .config import (
    CLASS_NAMES,
    CLASS_NAMES_ZH,
    DISPLAY_NAMES,
    FEATURE_CONFIG,
    FIGURE_DIR,
    METRIC_DIR,
    MODEL_DIR,
    N_CLASSES,
    N_EPOCHS,
    N_SEARCH_EPOCHS,
    OUTPUT_DIR,
    PREDICTION_DIR,
    PROCESSED_DIR,
    ROOT_DIR,
    SGD_BASELINE_ETA0,
    SEED,
    ensure_output_dirs,
)
from .data_utils import load_cifar10, prepare_feature_cache
from .evaluation import (
    classification_report_table,
    make_comparison_row,
    per_class_f1_table,
    save_csv,
)
from .modeling import (
    fit_sgd_with_curve,
    optimize_sgd_model,
    predict_from_bundle,
    train_kmeans,
    train_random_forest_with_curve,
)
from .plotting import (
    plot_confusion_grid,
    plot_dataset_samples,
    plot_feature_demo,
    plot_kmeans_summary,
    plot_model_comparison,
    plot_optimization_effect,
    plot_optimization_exploration,
    plot_per_class_f1,
    plot_random_forest_curve,
    plot_sgd_training_curve,
    plot_single_confusion,
)


def _validation_scores(
    y_true: np.ndarray, predictions: np.ndarray
) -> tuple[float, float]:
    return (
        float(accuracy_score(y_true, predictions)),
        float(
            f1_score(
                y_true,
                predictions,
                labels=np.arange(N_CLASSES),
                average="macro",
                zero_division=0,
            )
        ),
    )


def _json_dump(payload: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=lambda value: value.item()
            if hasattr(value, "item")
            else str(value),
        ),
        encoding="utf-8",
    )


def _log_comparison_table(dataframe: pd.DataFrame, logger) -> None:
    columns = [
        "model_key",
        "method_type",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]
    table = dataframe[columns].copy()
    for column in columns[2:]:
        table[column] = table[column].map(lambda value: f"{value:.4f}")
    logger.info("指标汇总:\n%s", table.to_string(index=False))


def run_experiment(
    *,
    raw_dir: str | Path,
    force_features: bool = False,
    n_jobs: int = -1,
    logger=None,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    ensure_output_dirs()
    class_names = list(CLASS_NAMES)
    if logger:
        logger.info("=" * 72)
        logger.info("CIFAR-10 经典机器学习分类实验开始")
        logger.info("随机种子=%d, 类别数=%d, 训练轮数=%d", SEED, N_CLASSES, N_EPOCHS)

    cache = prepare_feature_cache(
        raw_dir,
        PROCESSED_DIR,
        feature_config=FEATURE_CONFIG,
        force=force_features,
        logger=logger,
    )
    raw_train = cache["train"]["X"]
    y_train = cache["train"]["y"]
    raw_val = cache["val"]["X"]
    y_val = cache["val"]["y"]
    raw_test = cache["test"]["X"]
    y_test = cache["test"]["y"]

    if logger:
        logger.info(
            "数据划分: train=%d, validation=%d, test=%d",
            len(y_train),
            len(y_val),
            len(y_test),
        )
        logger.info("生成示例图与特征提取示意图...")

    # Reload only the sample images when plotting; the processed cache stores features.
    raw_dataset = load_cifar10(raw_dir)
    sample_indices = cache["train"]["original_indices"]
    plot_dataset_samples(
        raw_dataset["X_train"][sample_indices],
        y_train,
        class_names,
        CLASS_NAMES_ZH,
        FIGURE_DIR / "01_dataset_samples.png",
    )
    demo_index = int(sample_indices[0])
    plot_feature_demo(
        raw_dataset["X_train"][demo_index],
        FEATURE_CONFIG,
        FIGURE_DIR / "02_feature_extraction_demo.png",
    )
    del raw_dataset

    if logger:
        logger.info("仅在训练集上拟合 StandardScaler，并转换各数据集...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(raw_train)
    X_val = scaler.transform(raw_val)
    X_test = scaler.transform(raw_test)

    results: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    # 1) Logistic regression with SGD and epoch-level curves.
    if logger:
        logger.info("[1/4] 训练逻辑回归（SGD, loss=log_loss）...")
    logistic_model, logistic_curve, logistic_seconds = fit_sgd_with_curve(
        "logistic_regression",
        alpha=1e-3,
        eta0=SGD_BASELINE_ETA0,
        average=False,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=N_EPOCHS,
        seed=SEED,
    )
    logistic_val_pred = logistic_model.predict(X_val)
    logistic_test_pred = logistic_model.predict(X_test)
    logistic_val_acc, logistic_val_f1 = _validation_scores(y_val, logistic_val_pred)
    logistic_result = {
        "model_key": "logistic_regression",
        "method_type": "监督学习",
        "y_val_pred": logistic_val_pred,
        "y_test_pred": logistic_test_pred,
        "val_accuracy": logistic_val_acc,
        "val_macro_f1": logistic_val_f1,
        "train_seconds": logistic_seconds,
        "params": {
            "loss": "log_loss",
            "penalty": "l2",
            "alpha": 1e-3,
            "eta0": SGD_BASELINE_ETA0,
            "average": False,
            "epochs": N_EPOCHS,
            "learning_rate": "invscaling",
            "power_t": 0.25,
        },
        "curve": logistic_curve,
    }
    results.append(logistic_result)
    rows.append(
        make_comparison_row(
            stage="baseline",
            model_key="logistic_regression",
            method_type="监督学习",
            y_true=y_test,
            y_pred=logistic_test_pred,
            val_accuracy=logistic_val_acc,
            val_macro_f1=logistic_val_f1,
            train_seconds=logistic_seconds,
            params=logistic_result["params"],
        )
    )
    save_csv(
        logistic_curve,
        METRIC_DIR / "logistic_regression_training_curve.csv",
    )
    plot_sgd_training_curve(
        logistic_curve,
        title="逻辑回归（SGD）",
        loss_label="交叉熵损失 Log Loss",
        path=FIGURE_DIR / "03_logistic_regression_training.png",
    )
    if logger:
        logger.info(
            "  逻辑回归完成: val_acc=%.4f, test_acc=%.4f, 用时=%.1fs",
            logistic_val_acc,
            rows[-1]["accuracy"],
            logistic_seconds,
        )
    del logistic_model

    # 2) Linear SVM with hinge loss and epoch-level curves.
    if logger:
        logger.info("[2/4] 训练线性 SVM（SGD, loss=hinge）...")
    svm_model, svm_curve, svm_seconds = fit_sgd_with_curve(
        "linear_svm",
        alpha=1e-3,
        eta0=SGD_BASELINE_ETA0,
        average=False,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=N_EPOCHS,
        seed=SEED,
    )
    svm_val_pred = svm_model.predict(X_val)
    svm_test_pred = svm_model.predict(X_test)
    svm_val_acc, svm_val_f1 = _validation_scores(y_val, svm_val_pred)
    svm_result = {
        "model_key": "linear_svm",
        "method_type": "监督学习",
        "y_val_pred": svm_val_pred,
        "y_test_pred": svm_test_pred,
        "val_accuracy": svm_val_acc,
        "val_macro_f1": svm_val_f1,
        "train_seconds": svm_seconds,
        "params": {
            "loss": "hinge",
            "penalty": "l2",
            "alpha": 1e-3,
            "eta0": SGD_BASELINE_ETA0,
            "average": False,
            "epochs": N_EPOCHS,
            "learning_rate": "invscaling",
            "power_t": 0.25,
        },
        "curve": svm_curve,
    }
    results.append(svm_result)
    rows.append(
        make_comparison_row(
            stage="baseline",
            model_key="linear_svm",
            method_type="监督学习",
            y_true=y_test,
            y_pred=svm_test_pred,
            val_accuracy=svm_val_acc,
            val_macro_f1=svm_val_f1,
            train_seconds=svm_seconds,
            params=svm_result["params"],
        )
    )
    save_csv(svm_curve, METRIC_DIR / "linear_svm_training_curve.csv")
    plot_sgd_training_curve(
        svm_curve,
        title="线性 SVM（SGD）",
        loss_label="合页损失 Hinge Loss",
        path=FIGURE_DIR / "04_linear_svm_training.png",
    )
    if logger:
        logger.info(
            "  线性 SVM 完成: val_acc=%.4f, test_acc=%.4f, 用时=%.1fs",
            svm_val_acc,
            rows[-1]["accuracy"],
            svm_seconds,
        )
    del svm_model

    # 3) Random forest, warm-started in stages for a training curve.
    if logger:
        logger.info("[3/4] 训练随机森林（warm_start 分阶段增加决策树）...")
    rf = train_random_forest_with_curve(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        seed=SEED,
        n_jobs=n_jobs,
    )
    rf_val_acc, rf_val_f1 = _validation_scores(y_val, rf["y_val_pred"])
    rf_params = dict(rf["params"])
    rf_params["epochs_or_stages"] = "20→180 trees"
    rf_result = {
        "model_key": "random_forest",
        "method_type": "监督学习",
        "y_val_pred": rf["y_val_pred"],
        "y_test_pred": rf["y_test_pred"],
        "val_accuracy": rf_val_acc,
        "val_macro_f1": rf_val_f1,
        "train_seconds": rf["train_seconds"],
        "params": rf_params,
        "curve": rf["curve"],
    }
    results.append(rf_result)
    rows.append(
        make_comparison_row(
            stage="baseline",
            model_key="random_forest",
            method_type="监督学习",
            y_true=y_test,
            y_pred=rf["y_test_pred"],
            val_accuracy=rf_val_acc,
            val_macro_f1=rf_val_f1,
            train_seconds=rf["train_seconds"],
            params=rf_params,
        )
    )
    save_csv(rf["curve"], METRIC_DIR / "random_forest_training_curve.csv")
    plot_random_forest_curve(
        rf["curve"], FIGURE_DIR / "05_random_forest_training.png"
    )
    if logger:
        logger.info(
            "  随机森林完成: val_acc=%.4f, test_acc=%.4f, 用时=%.1fs",
            rf_val_acc,
            rows[-1]["accuracy"],
            rf["train_seconds"],
        )
    del rf

    # 4) Unsupervised MiniBatchKMeans; labels are only used after clustering
    # to align clusters with semantic classes (Hungarian matching).
    if logger:
        logger.info("[4/4] 训练无监督 K-Means（MiniBatchKMeans，不使用标签）...")
    km = train_kmeans(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        X_test=X_test,
        y_test=y_test,
        seed=SEED,
    )
    km_val_acc, km_val_f1 = _validation_scores(y_val, km["y_val_pred"])
    extra = dict(km["extra"])
    km_result = {
        "model_key": "kmeans",
        "method_type": "无监督学习",
        "y_val_pred": km["y_val_pred"],
        "y_test_pred": km["y_test_pred"],
        "val_accuracy": km_val_acc,
        "val_macro_f1": km_val_f1,
        "train_seconds": km["train_seconds"],
        "params": km["params"],
        "extra": extra,
    }
    results.append(km_result)
    km_row = make_comparison_row(
        stage="baseline",
        model_key="kmeans",
        method_type="无监督学习",
        y_true=y_test,
        y_pred=km["y_test_pred"],
        val_accuracy=km_val_acc,
        val_macro_f1=km_val_f1,
        train_seconds=km["train_seconds"],
        params=km["params"],
        extra={
            "adjusted_rand_index": extra["adjusted_rand_index"],
            "normalized_mutual_info": extra["normalized_mutual_info"],
            "train_cluster_purity": extra["train_cluster_purity"],
            "inertia": extra["inertia"],
        },
    )
    rows.append(km_row)
    plot_kmeans_summary(
        extra,
        aligned_accuracy=float(km_row["accuracy"]),
        path=FIGURE_DIR / "06_kmeans_unsupervised.png",
    )
    _json_dump(
        {
            **extra,
            "aligned_test_accuracy": float(km_row["accuracy"]),
            "aligned_test_macro_f1": float(km_row["f1_macro"]),
            "note": "聚类过程不使用标签；匈牙利映射仅基于训练集，用于评价和赋予簇类别名称。",
        },
        METRIC_DIR / "unsupervised_summary.json",
    )
    if logger:
        logger.info(
            "  K-Means 完成: aligned_test_acc=%.4f, ARI=%.4f, NMI=%.4f, 用时=%.1fs",
            km_row["accuracy"],
            extra["adjusted_rand_index"],
            extra["normalized_mutual_info"],
            km["train_seconds"],
        )

    baseline_df = pd.DataFrame(rows)
    save_csv(baseline_df, METRIC_DIR / "baseline_metrics.csv")
    _log_comparison_table(baseline_df, logger)

    supervised = [item for item in results if item["method_type"] == "监督学习"]
    best_baseline = max(
        supervised,
        key=lambda item: (item["val_accuracy"], item["val_macro_f1"]),
    )
    best_key = str(best_baseline["model_key"])
    if logger:
        logger.info(
            "依据验证集表现选择最优监督模型: %s（val_acc=%.4f, val_macro_f1=%.4f）",
            DISPLAY_NAMES[best_key],
            best_baseline["val_accuracy"],
            best_baseline["val_macro_f1"],
        )
        logger.info("开始对最优模型进行超参数搜索、PCA 降维与特征选择对比...")

    optimized = optimize_sgd_model(
        family=best_key,
        eta0_grid=(0.01, 0.03, 0.1),
        alpha_grid=(3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2),
        average_options=(False, True),
        search_epochs=N_SEARCH_EPOCHS,
        final_epochs=N_EPOCHS,
        seed=SEED,
        X_train_scaled=X_train,
        y_train=y_train,
        X_val_scaled=X_val,
        y_val=y_val,
        X_test_scaled=X_test,
        scaler=scaler,
        feature_config=FEATURE_CONFIG,
        class_names=class_names,
        logger=logger,
    )
    opt_row = make_comparison_row(
        stage="optimized",
        model_key=optimized["model_key"],
        method_type="监督学习",
        y_true=y_test,
        y_pred=optimized["y_test_pred"],
        val_accuracy=optimized["val_accuracy"],
        val_macro_f1=optimized["val_macro_f1"],
        train_seconds=optimized["train_seconds"],
        params=optimized["params"],
    )
    opt_val_acc, opt_val_f1 = _validation_scores(
        y_val, optimized["y_val_pred"]
    )
    opt_result = {
        "model_key": optimized["model_key"],
        "method_type": "监督学习",
        "y_val_pred": optimized["y_val_pred"],
        "y_test_pred": optimized["y_test_pred"],
        "val_accuracy": opt_val_acc,
        "val_macro_f1": opt_val_f1,
        "train_seconds": optimized["train_seconds"],
        "params": optimized["params"],
        "curve": optimized["curve"],
        "extra": {"strategy_detail": optimized["detail"]},
    }
    results.append(opt_result)
    rows.append(opt_row)
    comparison_df = pd.DataFrame(rows)
    save_csv(comparison_df, METRIC_DIR / "model_comparison.csv")

    save_csv(optimized["tuning_df"], METRIC_DIR / "hyperparameter_search.csv")
    save_csv(
        optimized["candidates_df"], METRIC_DIR / "optimization_candidates.csv"
    )
    save_csv(
        optimized["explained_df"], METRIC_DIR / "pca_explained_variance.csv"
    )
    save_csv(
        optimized["selection_scores"],
        METRIC_DIR / "anova_feature_selection_scores.csv",
    )
    save_csv(
        optimized["curve"],
        METRIC_DIR / "optimized_model_training_curve.csv",
    )

    optimized_key = optimized["model_key"]
    optimized_loss_label = (
        "交叉熵损失 Log Loss"
        if optimized["family"] == "logistic_regression"
        else "合页损失 Hinge Loss"
    )
    plot_sgd_training_curve(
        optimized["curve"],
        title=DISPLAY_NAMES[optimized_key],
        loss_label=optimized_loss_label,
        path=FIGURE_DIR / "07_optimized_training.png",
    )
    plot_optimization_exploration(
        tuning_df=optimized["tuning_df"],
        candidates_df=optimized["candidates_df"],
        explained_df=optimized["explained_df"],
        path=FIGURE_DIR / "08_optimization_exploration.png",
    )
    baseline_best_row = next(
        row for row in rows if row["stage"] == "baseline" and row["model_key"] == best_key
    )
    plot_optimization_effect(
        baseline_best_row,
        opt_row,
        FIGURE_DIR / "09_optimization_effect.png",
    )

    # Save and verify that the optimized preprocessing + classifier can be reloaded.
    bundle = optimized["bundle"]
    model_path = MODEL_DIR / "optimized_model.joblib"
    joblib.dump(bundle, model_path, compress=3)
    reloaded = joblib.load(model_path)
    reloaded_predictions = predict_from_bundle(raw_test, reloaded)
    if not np.array_equal(reloaded_predictions, optimized["y_test_pred"]):
        raise RuntimeError("保存后的优化模型重新加载后预测结果不一致")
    if logger:
        logger.info("优化模型已保存并验证可重新加载: %s", model_path)

    # Reports, predictions, and remaining figures.
    report_dir = METRIC_DIR / "classification_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions_frame: dict[str, Any] = {
        "y_true": [class_names[int(label)] for label in y_test]
    }
    for result in results:
        key = str(result["model_key"])
        report = classification_report_table(
            y_test, result["y_test_pred"], class_names
        )
        save_csv(report, report_dir / f"{key}.csv")
        predictions_frame[f"{key}_pred"] = [
            class_names[int(label)] for label in result["y_test_pred"]
        ]
    save_csv(
        pd.DataFrame(predictions_frame),
        PREDICTION_DIR / "test_predictions.csv",
    )

    baseline_visual_results = results[:4]
    plot_model_comparison(
        comparison_df, FIGURE_DIR / "10_model_comparison.png"
    )
    plot_confusion_grid(
        baseline_visual_results,
        y_test,
        class_names,
        FIGURE_DIR / "11_confusion_matrices_baselines.png",
    )
    plot_single_confusion(
        y_test,
        optimized["y_test_pred"],
        optimized_key,
        class_names,
        FIGURE_DIR / "12_confusion_matrix_optimized.png",
    )
    f1_table = per_class_f1_table(results, y_test, class_names)
    save_csv(f1_table, METRIC_DIR / "per_class_f1.csv")
    plot_per_class_f1(
        f1_table, class_names, FIGURE_DIR / "13_per_class_f1.png"
    )

    delta_accuracy = float(opt_row["accuracy"] - baseline_best_row["accuracy"])
    delta_macro_f1 = float(opt_row["f1_macro"] - baseline_best_row["f1_macro"])
    total_seconds = time.perf_counter() - started_at
    summary = {
        "selected_baseline": best_key,
        "optimized_model": optimized_key,
        "optimization_strategy": optimized["strategy"],
        "optimization_detail": optimized["detail"],
        "optimized_parameters": optimized["params"],
        "baseline_test_accuracy": float(baseline_best_row["accuracy"]),
        "optimized_test_accuracy": float(opt_row["accuracy"]),
        "accuracy_improvement": delta_accuracy,
        "baseline_test_macro_f1": float(baseline_best_row["f1_macro"]),
        "optimized_test_macro_f1": float(opt_row["f1_macro"]),
        "macro_f1_improvement": delta_macro_f1,
        "total_runtime_seconds": total_seconds,
        "feature_config": FEATURE_CONFIG,
        "dataset_split": cache["meta"]["split"],
        "feature_cache_hit": bool(cache["cache_hit"]),
        "random_seed": SEED,
        "model_file": model_path.relative_to(ROOT_DIR).as_posix(),
    }
    _json_dump(summary, METRIC_DIR / "experiment_summary.json")
    _json_dump(
        {
            "model_key": optimized_key,
            "family": optimized["family"],
            "strategy": optimized["strategy"],
            "detail": optimized["detail"],
            "params": optimized["params"],
            "feature_config": FEATURE_CONFIG,
            "class_names": class_names,
            "prediction_helper": "src.modeling.predict_from_bundle",
        },
        MODEL_DIR / "optimized_model_metadata.json",
    )
    _log_comparison_table(comparison_df, logger)
    if logger:
        logger.info(
            "优化结果: %s；测试准确率 %.4f -> %.4f（%+.4f），宏平均 F1 %.4f -> %.4f（%+.4f）",
            optimized["detail"],
            baseline_best_row["accuracy"],
            opt_row["accuracy"],
            delta_accuracy,
            baseline_best_row["f1_macro"],
            opt_row["f1_macro"],
            delta_macro_f1,
        )
        logger.info("实验全部完成，总用时 %.1f 秒。", total_seconds)
        logger.info("结果目录: %s", OUTPUT_DIR)
    return {
        "summary": summary,
        "comparison": comparison_df,
        "baseline_metrics": baseline_df,
        "optimized": optimized,
    }

