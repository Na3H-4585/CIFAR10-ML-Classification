from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = ROOT_DIR / "cifar-10-batches-py"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
METRIC_DIR = OUTPUT_DIR / "metrics"
MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
LOG_DIR = OUTPUT_DIR / "logs"

SEED = 42
VALIDATION_RATIO = 0.10
N_CLASSES = 10
N_EPOCHS = 20
N_SEARCH_EPOCHS = 12
SGD_BASELINE_ETA0 = 0.01
SGD_POWER_T = 0.25

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CLASS_NAMES_ZH = [
    "飞机",
    "汽车",
    "鸟",
    "猫",
    "鹿",
    "狗",
    "青蛙",
    "马",
    "船",
    "卡车",
]

DISPLAY_NAMES = {
    "logistic_regression": "逻辑回归 (SGD)",
    "linear_svm": "线性 SVM (SGD)",
    "random_forest": "随机森林",
    "kmeans": "K-Means (无监督)",
    "optimized_logistic_regression": "优化后逻辑回归",
    "optimized_linear_svm": "优化后线性 SVM",
}

FEATURE_CONFIG = {
    "version": 1,
    "image_size": 32,
    "hog_orientations": 9,
    "hog_pixels_per_cell": 8,
    "hog_cells_per_block": 2,
    "color_grid": 2,
    "color_bins": 16,
    "raw_grid": 8,
}


def ensure_output_dirs() -> None:
    for directory in (
        PROCESSED_DIR,
        OUTPUT_DIR,
        FIGURE_DIR,
        METRIC_DIR,
        MODEL_DIR,
        PREDICTION_DIR,
        LOG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

