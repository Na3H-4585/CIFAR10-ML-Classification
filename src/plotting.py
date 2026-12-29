from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from skimage.feature import hog

from .config import DISPLAY_NAMES, N_CLASSES


plt.rcParams.update(
    {
        "font.sans-serif": [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans SC",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 10.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 180,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_dataset_samples(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    class_names_zh: list[str],
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.4))
    for label, ax in enumerate(axes.ravel()):
        index = int(np.flatnonzero(labels == label)[0])
        ax.imshow(images[index])
        ax.set_title(f"{label}: {class_names_zh[label]}\n({class_names[label]})")
        ax.axis("off")
    fig.suptitle("CIFAR-10 各类别样例（32×32 原始图像）", fontsize=15, y=1.02)
    fig.tight_layout()
    _save(fig, path)


def plot_feature_demo(
    image: np.ndarray,
    feature_config: dict[str, Any],
    path: Path,
) -> None:
    image_float = image.astype(np.float32) / 255.0
    gray = (
        0.299 * image_float[..., 0]
        + 0.587 * image_float[..., 1]
        + 0.114 * image_float[..., 2]
    )
    cell = int(feature_config["hog_pixels_per_cell"])
    block = int(feature_config["hog_cells_per_block"])
    orientations = int(feature_config["hog_orientations"])
    _, hog_image = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=(cell, cell),
        cells_per_block=(block, block),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )
    raw_grid = int(feature_config["raw_grid"])
    factor = 32 // raw_grid
    pooled = image_float.reshape(raw_grid, factor, raw_grid, factor, 3).mean(
        axis=(1, 3)
    )

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8))
    axes[0].imshow(image)
    axes[0].set_title("原始 RGB 图像")
    axes[1].imshow(gray, cmap="gray")
    axes[1].set_title("灰度图")
    axes[2].imshow(hog_image, cmap="magma")
    axes[2].set_title("HOG 梯度方向可视化")
    axes[3].imshow(pooled)
    axes[3].set_title(f"{raw_grid}×{raw_grid} 下采样 RGB")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("手工特征提取示意", fontsize=15, y=1.03)
    fig.tight_layout()
    _save(fig, path)


def plot_sgd_training_curve(
    curve: pd.DataFrame,
    *,
    title: str,
    loss_label: str,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    axes[0].plot(
        curve["epoch"],
        curve["train_accuracy"],
        marker="o",
        linewidth=2,
        label="训练集准确率",
    )
    axes[0].plot(
        curve["epoch"],
        curve["val_accuracy"],
        marker="s",
        linewidth=2,
        label="验证集准确率",
    )
    best_epoch = int(curve.loc[curve["val_accuracy"].idxmax(), "epoch"])
    axes[0].axvline(
        best_epoch, color="#999999", linestyle="--", linewidth=1, alpha=0.8
    )
    axes[0].set_title(f"{title}：准确率变化")
    axes[0].set_xlabel("训练轮次 Epoch")
    axes[0].set_ylabel("准确率")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        curve["epoch"],
        curve["train_loss"],
        marker="o",
        linewidth=2,
        label=f"训练集 {loss_label}",
    )
    axes[1].plot(
        curve["epoch"],
        curve["val_loss"],
        marker="s",
        linewidth=2,
        label=f"验证集 {loss_label}",
    )
    axes[1].set_title(f"{title}：损失函数变化")
    axes[1].set_xlabel("训练轮次 Epoch")
    axes[1].set_ylabel(loss_label)
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    _save(fig, path)


def plot_random_forest_curve(curve: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(
        curve["n_estimators"],
        curve["train_accuracy"],
        marker="o",
        linewidth=2,
        label="训练集准确率",
    )
    ax.plot(
        curve["n_estimators"],
        curve["val_accuracy"],
        marker="s",
        linewidth=2,
        label="验证集准确率",
    )
    ax.set_title("随机森林：决策树数量与准确率（warm_start 增量训练）")
    ax.set_xlabel("决策树数量")
    ax.set_ylabel("准确率")
    ax.set_xticks(curve["n_estimators"])
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def plot_kmeans_summary(extra: dict[str, Any], aligned_accuracy: float, path: Path) -> None:
    counts = {
        int(cluster): int(count)
        for cluster, count in extra["test_cluster_counts"].items()
    }
    clusters = sorted(counts)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    axes[0].bar(
        [str(cluster) for cluster in clusters],
        [counts[cluster] for cluster in clusters],
        color="#5B8FF9",
    )
    axes[0].set_title("K-Means：测试集聚类规模")
    axes[0].set_xlabel("聚类簇编号")
    axes[0].set_ylabel("样本数")
    axes[0].grid(axis="y", alpha=0.25)

    metric_names = ["ARI", "NMI", "训练集聚类纯度", "簇映射后测试准确率"]
    metric_values = [
        extra["adjusted_rand_index"],
        extra["normalized_mutual_info"],
        extra["train_cluster_purity"],
        aligned_accuracy,
    ]
    bars = axes[1].bar(
        metric_names,
        metric_values,
        color=["#F6BD16", "#F6BD16", "#61DDAA", "#5B8FF9"],
    )
    for bar, value in zip(bars, metric_values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_title("K-Means：无监督指标")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, path)


def plot_model_comparison(comparison: pd.DataFrame, path: Path) -> None:
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["准确率", "宏平均精确率", "宏平均召回率", "宏平均 F1"]
    colors = ["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6"]
    x = np.arange(len(comparison))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    for offset, metric, label, color in zip(
        np.linspace(-1.5 * width, 1.5 * width, 4),
        metrics,
        labels,
        colors,
    ):
        bars = ax.bar(
            x + offset,
            comparison[metric],
            width,
            label=label,
            color=color,
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(comparison["model_key"].map(DISPLAY_NAMES), rotation=12)
    ax.set_ylim(0.0, 0.86)
    ax.set_ylabel("得分")
    ax.set_title("各方法在测试集上的分类指标对比（K-Means 为簇映射后的结果）")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    _save(fig, path)


def _annotate_confusion(
    ax: plt.Axes,
    matrix: np.ndarray,
    class_names: list[str],
    title: str,
) -> None:
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=7.2,
                color="white" if value > threshold else "#111827",
            )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    return image


def plot_confusion_grid(
    results: list[dict[str, Any]],
    y_test: np.ndarray,
    class_names: list[str],
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 12.4))
    last_image = None
    for result, ax in zip(results, axes.ravel()):
        matrix = confusion_matrix(
            y_test,
            result["y_test_pred"],
            labels=np.arange(N_CLASSES),
        )
        title = DISPLAY_NAMES.get(result["model_key"], result["model_key"])
        last_image = _annotate_confusion(ax, matrix, class_names, title)
    fig.suptitle("四种基线方法的多分类混淆矩阵（测试集，计数）", fontsize=16, y=0.995)
    fig.tight_layout(rect=(0, 0, 0.94, 0.97))
    if last_image is not None:
        colorbar = fig.colorbar(last_image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
        colorbar.set_label("样本数")
    _save(fig, path)


def plot_single_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_key: str,
    class_names: list[str],
    path: Path,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(N_CLASSES))
    fig, ax = plt.subplots(figsize=(9.0, 7.4))
    image = _annotate_confusion(
        ax,
        matrix,
        class_names,
        f"{DISPLAY_NAMES.get(model_key, model_key)}：测试集混淆矩阵",
    )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("样本数")
    fig.tight_layout()
    _save(fig, path)


def plot_per_class_f1(
    table: pd.DataFrame,
    class_names: list[str],
    path: Path,
) -> None:
    matrix = table[class_names].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(12.8, 4.8))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20)
    ax.set_yticks(np.arange(len(table)))
    ax.set_yticklabels(
        [DISPLAY_NAMES.get(key, key) for key in table["model_key"]]
    )
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value >= 0.58 else "#111827",
                fontsize=8.5,
            )
    ax.set_title("各类别 F1 分数对比（测试集）")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("F1 分数")
    fig.tight_layout()
    _save(fig, path)


def plot_optimization_exploration(
    *,
    tuning_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    explained_df: pd.DataFrame,
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))
    ax = axes[0, 0]
    alpha_stage = tuning_df[tuning_df["phase"] == "alpha"].sort_values("alpha")
    if alpha_stage.empty:
        alpha_stage = tuning_df.sort_values("alpha")
    for (average, eta0), group in alpha_stage.groupby(["average", "eta0"]):
        group = group.sort_values("alpha")
        ax.plot(
            group["alpha"],
            group["val_accuracy"],
            marker="o",
            linewidth=2,
            label=(
                f"average={average}, eta0={eta0:g} "
                + ("（阶段一对照）" if alpha_stage["phase"].nunique() > 1 and eta0 != alpha_stage["eta0"].iloc[0] else "")
            ),
        )
    ax.set_xscale("log")
    ax.set_xlabel("L2 正则化系数 alpha（对数坐标）")
    ax.set_ylabel("验证集准确率")
    ax.set_title("超参数搜索：正则化系数 alpha")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    strategy_names = {
        "full_features": "全部特征",
        "select_k_best": "SelectKBest",
        "pca": "PCA",
    }
    strategy_colors = {
        "full_features": "#111827",
        "select_k_best": "#10B981",
        "pca": "#3B82F6",
    }
    for strategy, group in candidates_df.groupby("strategy"):
        group = group.sort_values("n_features")
        ax.plot(
            group["n_features"],
            group["val_accuracy"],
            marker="o",
            linewidth=2,
            label=strategy_names.get(strategy, strategy),
            color=strategy_colors.get(strategy),
        )
    selected = candidates_df[candidates_df["selected"]].iloc[0]
    ax.scatter(
        [selected["n_features"]],
        [selected["val_accuracy"]],
        s=150,
        facecolors="none",
        edgecolors="#DC2626",
        linewidths=2.5,
        zorder=5,
        label="最终选择",
    )
    ax.set_xlabel("输入模型的特征 / 主成分数量")
    ax.set_ylabel("验证集准确率")
    ax.set_title("特征选择与降维方案对比")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(
        explained_df["component"],
        explained_df["cumulative_explained_variance"],
        color="#3B82F6",
        linewidth=2.2,
    )
    ax.fill_between(
        explained_df["component"],
        0,
        explained_df["cumulative_explained_variance"],
        color="#3B82F6",
        alpha=0.12,
    )
    for target in (0.80, 0.90, 0.95):
        ax.axhline(target, color="#9CA3AF", linestyle="--", linewidth=1)
        ax.text(
            explained_df["component"].max(),
            target + 0.008,
            f"{int(target * 100)}%",
            ha="right",
            fontsize=8.5,
            color="#4B5563",
        )
    ax.set_xlabel("主成分数量")
    ax.set_ylabel("累计解释方差比例")
    ax.set_title("PCA 累计解释方差")
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    sorted_candidates = candidates_df.sort_values("val_accuracy", ascending=True)
    colors = [
        "#DC2626" if selected_flag else "#93C5FD"
        for selected_flag in sorted_candidates["selected"]
    ]
    bars = ax.barh(
        sorted_candidates["detail"],
        sorted_candidates["val_accuracy"],
        color=colors,
    )
    for bar in bars:
        ax.text(
            bar.get_width() + 0.001,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.4f}",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlabel("验证集准确率")
    ax.set_title("候选优化方案的验证集表现（红色为最终选择）")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(
        max(0.0, sorted_candidates["val_accuracy"].min() - 0.015),
        sorted_candidates["val_accuracy"].max() + 0.015,
    )
    fig.tight_layout()
    _save(fig, path)


def plot_optimization_effect(
    baseline_row: dict[str, Any],
    optimized_row: dict[str, Any],
    path: Path,
) -> None:
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["准确率", "宏平均精确率", "宏平均召回率", "宏平均 F1"]
    x = np.arange(len(metrics))
    width = 0.34
    baseline_values = [float(baseline_row[metric]) for metric in metrics]
    optimized_values = [float(optimized_row[metric]) for metric in metrics]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars1 = ax.bar(
        x - width / 2,
        baseline_values,
        width,
        label="优化前（基线）",
        color="#94A3B8",
    )
    bars2 = ax.bar(
        x + width / 2,
        optimized_values,
        width,
        label="优化后",
        color="#2563EB",
    )
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 0.86)
    ax.set_ylabel("测试集得分")
    ax.set_title("最优模型优化前后对比")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)

