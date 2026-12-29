from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from .config import FEATURE_CONFIG, SEED, VALIDATION_RATIO
from .features import extract_features, feature_dimension


def resolve_cifar_dir(data_dir: str | Path) -> Path:
    """Accept either the CIFAR batch directory itself or its parent directory."""
    path = Path(data_dir).expanduser().resolve()
    if (path / "data_batch_1").exists():
        return path
    nested = path / "cifar-10-batches-py"
    if (nested / "data_batch_1").exists():
        return nested
    raise FileNotFoundError(
        f"未找到 CIFAR-10 数据批次。已检查: {path} 和 {nested}"
    )


def _read_pickle(path: Path) -> dict[Any, Any]:
    # The official CIFAR pickle files trigger a harmless NumPy 2.x
    # VisibleDeprecationWarning when unpickled with encoding="bytes".
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with path.open("rb") as handle:
            return pickle.load(handle, encoding="bytes")


def _decode_key(key: Any) -> str:
    return key.decode("utf-8") if isinstance(key, bytes) else str(key)


def load_cifar10(data_dir: str | Path) -> dict[str, Any]:
    """Load the official CIFAR-10 python batches from disk."""
    cifar_dir = resolve_cifar_dir(data_dir)

    meta = _read_pickle(cifar_dir / "batches.meta")
    meta = {_decode_key(k): v for k, v in meta.items()}
    label_names = [
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in meta["label_names"]
    ]

    train_images: list[np.ndarray] = []
    train_labels: list[np.ndarray] = []
    for batch_index in range(1, 6):
        batch_path = cifar_dir / f"data_batch_{batch_index}"
        if not batch_path.exists():
            raise FileNotFoundError(f"缺少训练批次文件: {batch_path}")
        batch = _read_pickle(batch_path)
        batch = {_decode_key(k): v for k, v in batch.items()}
        images = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
        images = images.transpose(0, 2, 3, 1)
        labels = np.asarray(batch["labels"], dtype=np.int64)
        if images.shape != (10000, 32, 32, 3) or labels.shape != (10000,):
            raise ValueError(f"{batch_path.name} 形状异常: {images.shape}, {labels.shape}")
        train_images.append(images)
        train_labels.append(labels)

    test_batch = _read_pickle(cifar_dir / "test_batch")
    test_batch = {_decode_key(k): v for k, v in test_batch.items()}
    test_images = np.asarray(test_batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    test_images = test_images.transpose(0, 2, 3, 1)
    test_labels = np.asarray(test_batch["labels"], dtype=np.int64)
    if test_images.shape != (10000, 32, 32, 3) or test_labels.shape != (10000,):
        raise ValueError("test_batch 形状异常")

    result = {
        "X_train": np.concatenate(train_images, axis=0),
        "y_train": np.concatenate(train_labels, axis=0),
        "X_test": test_images,
        "y_test": test_labels,
        "class_names": label_names,
        "source_dir": str(cifar_dir),
    }
    return result


def _cache_is_valid(processed_dir: Path, feature_config: dict[str, Any]) -> bool:
    meta_path = processed_dir / "feature_meta.json"
    required = [
        processed_dir / "train_features.npz",
        processed_dir / "val_features.npz",
        processed_dir / "test_features.npz",
    ]
    if not meta_path.exists() or not all(path.exists() for path in required):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        meta.get("feature_config") == feature_config
        and meta.get("feature_dimension") == feature_dimension(feature_config)
    )


def _save_split(
    path: Path,
    features: np.ndarray,
    labels: np.ndarray,
    original_indices: np.ndarray,
) -> None:
    np.savez(
        path,
        X=features.astype(np.float32, copy=False),
        y=labels.astype(np.int64, copy=False),
        original_indices=original_indices.astype(np.int64, copy=False),
    )


def _load_split(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {
            "X": data["X"],
            "y": data["y"],
            "original_indices": data["original_indices"],
        }


def prepare_feature_cache(
    raw_dir: str | Path,
    processed_dir: Path,
    *,
    feature_config: dict[str, Any] | None = None,
    force: bool = False,
    logger=None,
) -> dict[str, Any]:
    """Create/reuse the processed train, validation and test feature files."""
    config = dict(feature_config or FEATURE_CONFIG)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not force and _cache_is_valid(processed_dir, config):
        if logger:
            logger.info("检测到有效的特征缓存，直接读取: %s", processed_dir)
        data = {
            "train": _load_split(processed_dir / "train_features.npz"),
            "val": _load_split(processed_dir / "val_features.npz"),
            "test": _load_split(processed_dir / "test_features.npz"),
            "meta": json.loads(
                (processed_dir / "feature_meta.json").read_text(encoding="utf-8")
            ),
            "cache_hit": True,
        }
        return data

    if logger:
        logger.info("开始读取官方 CIFAR-10 原始批次: %s", raw_dir)
    raw = load_cifar10(raw_dir)
    y_train_full = raw["y_train"]
    indices = np.arange(len(y_train_full), dtype=np.int64)
    train_idx, val_idx = train_test_split(
        indices,
        test_size=VALIDATION_RATIO,
        random_state=SEED,
        stratify=y_train_full,
    )
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)

    if logger:
        logger.info("开始提取特征（训练集、验证集、测试集）...")
    X_train_full = extract_features(raw["X_train"], config, logger=logger)
    X_test = extract_features(raw["X_test"], config, logger=logger)
    X_train = X_train_full[train_idx]
    X_val = X_train_full[val_idx]
    y_train = y_train_full[train_idx]
    y_val = y_train_full[val_idx]
    y_test = raw["y_test"]

    expected_dim = feature_dimension(config)
    for name, matrix in (("train", X_train), ("val", X_val), ("test", X_test)):
        if matrix.shape[1] != expected_dim or not np.isfinite(matrix).all():
            raise ValueError(f"{name} 特征矩阵异常: shape={matrix.shape}")

    _save_split(processed_dir / "train_features.npz", X_train, y_train, train_idx)
    _save_split(
        processed_dir / "val_features.npz",
        X_val,
        y_val,
        val_idx,
    )
    test_idx = np.arange(len(y_test), dtype=np.int64)
    _save_split(processed_dir / "test_features.npz", X_test, y_test, test_idx)

    meta = {
        "dataset": "CIFAR-10",
        "source_dir": raw["source_dir"],
        "class_names": raw["class_names"],
        "feature_config": config,
        "feature_dimension": int(expected_dim),
        "split": {
            "official_train_total": int(len(y_train_full)),
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "official_test": int(len(y_test)),
            "validation_ratio": VALIDATION_RATIO,
            "seed": SEED,
            "stratified": True,
        },
        "features": {
            "hog_dimension": 324,
            "color_histogram_dimension": 192,
            "downsampled_rgb_dimension": 192,
            "total_dimension": int(expected_dim),
        },
        "files": {
            "train": "train_features.npz",
            "validation": "val_features.npz",
            "test": "test_features.npz",
        },
    }
    (processed_dir / "feature_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if logger:
        logger.info(
            "特征缓存完成: train=%s, val=%s, test=%s, dim=%d",
            X_train.shape,
            X_val.shape,
            X_test.shape,
            expected_dim,
        )
    return {
        "train": {"X": X_train, "y": y_train, "original_indices": train_idx},
        "val": {"X": X_val, "y": y_val, "original_indices": val_idx},
        "test": {"X": X_test, "y": y_test, "original_indices": test_idx},
        "meta": meta,
        "cache_hit": False,
    }

