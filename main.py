from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# On Windows, joblib calls wmic when the limit equals os.cpu_count(). Setting
# it one below also avoids noisy locale/encoding errors from that legacy call.
os.environ.setdefault(
    "LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1))
)

from src.config import DEFAULT_RAW_DIR, LOG_DIR, ensure_output_dirs
from src.experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CIFAR-10 经典机器学习分类实验（3 类监督方法 + 1 类无监督方法）"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"CIFAR-10 原始数据目录（默认: {DEFAULT_RAW_DIR}）",
    )
    parser.add_argument(
        "--force-features",
        action="store_true",
        help="忽略已有缓存，重新提取并保存特征",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="随机森林并行进程数，-1 表示使用全部 CPU 核心（默认: -1）",
    )
    return parser


def configure_logger() -> logging.Logger:
    ensure_output_dirs()
    logger = logging.getLogger("cifar10_experiment")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(
        LOG_DIR / "run.log", mode="w", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = configure_logger()
    try:
        run_experiment(
            raw_dir=args.raw_dir,
            force_features=args.force_features,
            n_jobs=args.n_jobs,
            logger=logger,
        )
    except Exception:
        logger.exception("实验运行失败")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

