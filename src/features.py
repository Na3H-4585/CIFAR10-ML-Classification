from __future__ import annotations

import numpy as np
from skimage.feature import hog


def feature_dimension(config: dict) -> int:
    image_size = int(config["image_size"])
    hog_cells = image_size // int(config["hog_pixels_per_cell"])
    hog_blocks = hog_cells - int(config["hog_cells_per_block"]) + 1
    hog_dim = (
        hog_blocks
        * hog_blocks
        * int(config["hog_cells_per_block"]) ** 2
        * int(config["hog_orientations"])
    )
    color_dim = (
        int(config["color_grid"]) ** 2 * 3 * int(config["color_bins"])
    )
    rgb_dim = int(config["raw_grid"]) ** 2 * 3
    return int(hog_dim + color_dim + rgb_dim)


def _hog_features(images: np.ndarray, config: dict) -> np.ndarray:
    images_float = images.astype(np.float32, copy=False) / 255.0
    gray = (
        0.299 * images_float[..., 0]
        + 0.587 * images_float[..., 1]
        + 0.114 * images_float[..., 2]
    ).astype(np.float32, copy=False)
    cell = int(config["hog_pixels_per_cell"])
    block = int(config["hog_cells_per_block"])
    orientations = int(config["hog_orientations"])
    features = [
        hog(
            gray[index],
            orientations=orientations,
            pixels_per_cell=(cell, cell),
            cells_per_block=(block, block),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        for index in range(len(gray))
    ]
    return np.asarray(features, dtype=np.float32)


def _color_histogram_features(images: np.ndarray, config: dict) -> np.ndarray:
    n_samples = len(images)
    image_size = int(config["image_size"])
    grid = int(config["color_grid"])
    n_bins = int(config["color_bins"])
    step = image_size // grid
    pixels_per_cell = step * step
    quantized = images.astype(np.int32, copy=False) * n_bins // 256
    sample_offsets = np.arange(n_samples, dtype=np.int32)[:, None] * n_bins
    parts: list[np.ndarray] = []
    for row in range(grid):
        for col in range(grid):
            block = quantized[
                :,
                row * step : (row + 1) * step,
                col * step : (col + 1) * step,
                :,
            ].reshape(n_samples, pixels_per_cell, 3)
            for channel in range(3):
                codes = (block[:, :, channel] + sample_offsets).ravel()
                hist = np.bincount(codes, minlength=n_samples * n_bins).reshape(
                    n_samples, n_bins
                )
                parts.append((hist / pixels_per_cell).astype(np.float32))
    return np.concatenate(parts, axis=1)


def _downsampled_rgb_features(images: np.ndarray, config: dict) -> np.ndarray:
    n_samples = len(images)
    image_size = int(config["image_size"])
    grid = int(config["raw_grid"])
    factor = image_size // grid
    images_float = images.astype(np.float32, copy=False) / 255.0
    pooled = images_float.reshape(
        n_samples, grid, factor, grid, factor, 3
    ).mean(axis=(2, 4))
    return pooled.reshape(n_samples, -1).astype(np.float32)


def extract_features(
    images: np.ndarray,
    config: dict,
    *,
    logger=None,
    split_name: str = "dataset",
) -> np.ndarray:
    """Extract HOG + spatial color histogram + pooled RGB features."""
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(f"输入图像形状应为 (N, 32, 32, 3)，实际为 {images.shape}")
    n_samples = len(images)
    hog_features = _hog_features(images, config)
    color_features = _color_histogram_features(images, config)
    rgb_features = _downsampled_rgb_features(images, config)
    combined = np.concatenate(
        [hog_features, color_features, rgb_features], axis=1
    ).astype(np.float32, copy=False)
    if logger:
        logger.info(
            "  %s: HOG=%d, 颜色直方图=%d, 下采样RGB=%d -> 合计=%d",
            split_name,
            hog_features.shape[1],
            color_features.shape[1],
            rgb_features.shape[1],
            combined.shape[1],
        )
    return combined

