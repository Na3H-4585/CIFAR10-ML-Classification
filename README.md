# CIFAR-10 经典机器学习分类实验

本项目是北京化工大学机器学习实践课程期末大作业的完整可运行代码：在官方 CIFAR-10 上提取手工特征，使用 3 类经典监督学习方法和 1 类无监督方法进行对比，并对验证集选出的最优监督模型进行超参数优化、PCA 降维与特征选择对比。

## 项目链接

GitHub 仓库：[https://github.com/Na3H-4585/CIFAR10-ML-Classification](https://github.com/Na3H-4585/CIFAR10-ML-Classification)

> 本仓库包含可公开的实验代码、实验结果、官方 CIFAR-10 原始数据及通过 Git LFS 管理的处理后特征缓存；不包含实验报告、作业题目 PDF 及本机 IDE 配置。

## 一键运行

环境要求：Python 3.10+。本次运行验证环境为 Python 3.13.2。

```powershell
python -m pip install -r requirements.txt
python main.py
```

常用参数：

```powershell
# 忽略已有特征缓存，重新提取特征
python main.py --force-features

# 指定 CIFAR-10 数据目录
python main.py --raw-dir ".\cifar-10-batches-py"

# 指定随机森林并行进程数
python main.py --n-jobs 4
```

原始数据位于 `cifar-10-batches-py/`（已随仓库提供），处理后特征位于 `data/processed/`。首次运行若缓存不存在会自动生成：

- `data/processed/train_features.npz`：45,000 条训练特征
- `data/processed/val_features.npz`：5,000 条验证特征
- `data/processed/test_features.npz`：10,000 条官方测试特征
- `data/processed/feature_meta.json`：划分方式与特征配置

后续运行会自动复用特征缓存。完整实验在本机约需 5.5 分钟（45,000 × 708 特征，纯 CPU），具体时间与硬件有关。

## 数据说明

仓库包含完整的实验数据：

- `cifar-10-batches-py/`：官方 CIFAR-10 Python 版原始数据，共 8 个文件（约 177.6 MiB），使用普通 Git 存储。
- `data/processed/feature_meta.json`：数据划分、特征配置与数据来源元信息。
- `data/processed/train_features.npz`、`val_features.npz`、`test_features.npz`：划分后的 708 维手工特征缓存，共约 163.0 MiB，使用 Git LFS 存储。

克隆仓库后，如 LFS 文件尚未自动下载，请先执行：

```bash
git lfs install
git lfs pull
```

仓库内已包含原始数据与特征缓存，可直接执行 `python main.py` 复现实验。官方原始数据来源：<https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz>。

`outputs/` 下的图表、指标与优化模型已随仓库提供，可不开训练直接查看本次实验结果；`outputs/logs/run.log` 为本地运行日志，含本机绝对路径，已被 `.gitignore` 排除。

## 方法设计

每张 32×32 RGB 图像被转换为 708 维手工特征：

| 特征 | 维度 | 作用 |
|---|---:|---|
| 灰度图 HOG（9 方向、8×8 细胞、2×2 块） | 324 | 描述边缘与局部形状 |
| 2×2 空间网格颜色直方图（每通道 16 箱） | 192 | 描述颜色分布与粗略空间布局 |
| 8×8 面积平均下采样 RGB | 192 | 保留低分辨率全局外观 |

`StandardScaler` 只在训练集上拟合，再用于验证集和测试集，避免数据泄漏。

基线与优化实验：

1. **逻辑回归（监督）**：`SGDClassifier(loss="log_loss")`，逐 epoch 记录训练/验证准确率与交叉熵损失（损失值由多类 decision_function 经 sigmoid 归一化近似得到，只用于观察曲线趋势）。
2. **线性 SVM（监督）**：`SGDClassifier(loss="hinge")`，逐 epoch 记录准确率与 hinge loss。
3. **随机森林（监督）**：`warm_start=True` 从 20 棵树分阶段增加到 180 棵，记录准确率曲线。
4. **K-Means（无监督）**：`MiniBatchKMeans` 聚类时不使用标签；聚类完成后仅用训练集标签通过匈牙利算法把簇映射为类别，再在测试集上评价。同时报告 ARI、NMI 和训练集聚类纯度。
5. **最优模型优化**：按验证集准确率选出逻辑回归，依次搜索 `eta0`、平均策略（`average`）、L2 正则系数 `alpha`，并比较 `SelectKBest`（ANOVA F 值）与 PCA 降维。所有选择只依据验证集，官方测试集只用于最终评价。

## 本次运行结果

测试集指标（10,000 张）：

| 阶段 | 方法 | 准确率 | 宏精确率 | 宏召回率 | 宏 F1 |
|---|---|---:|---:|---:|---:|
| 基线 | 逻辑回归（SGD） | 0.5973 | 0.5934 | 0.5973 | 0.5945 |
| 基线 | 线性 SVM（SGD） | 0.5790 | 0.5717 | 0.5790 | 0.5736 |
| 基线 | 随机森林 | 0.5601 | 0.5544 | 0.5601 | 0.5544 |
| 基线 | K-Means（无监督，簇映射后） | 0.2402 | 0.2322 | 0.2402 | 0.2302 |
| 优化 | 逻辑回归（调参 + average） | **0.5992** | **0.5944** | **0.5992** | **0.5960** |

K-Means 的 ARI 为 0.0722、NMI 为 0.1209、训练集聚类纯度为 0.2351。无监督聚类没有利用标签，因此在细粒度彩色图像上明显弱于监督模型。

验证集选出的逻辑回归优化参数为 `eta0=0.1, average=True, alpha=0.003, epochs=20`。本次对比中：

- 全特征 + 调参：验证准确率 **0.5992**（最终保留；该值是 12 轮搜索阶段的验证准确率，按此配置训练 20 轮后模型验证准确率为 0.5988）
- 最优 SelectKBest：`k=640`，验证准确率 0.5944
- 最优 PCA：400 个主成分，验证准确率 0.5904

PCA 与特征选择在该数据集上会损失部分判别信息，所以最终优化方案是保留 708 维特征并采用调参后的逻辑回归。相对于基线，测试准确率提高 0.19 个百分点，宏 F1 提高 0.0015。

## 输出文件

- `outputs/figures/`：13 张中文可视化图
  - `01` 数据样例、`02` 特征提取示意
  - `03–05` 三种监督模型训练曲线
  - `06` K-Means 聚类规模与无监督指标
  - `07–09` 优化模型训练曲线、优化搜索过程、优化前后对比
  - `10` 全部方法指标对比、`11–12` 混淆矩阵、`13` 各类别 F1
- `outputs/metrics/model_comparison.csv`：所有方法与优化模型的完整测试指标
- `outputs/metrics/classification_reports/<模型>.csv`：5 份分类报告（精确率、召回率、F1、support 与平均指标）
- `outputs/metrics/hyperparameter_search.csv`、`optimization_candidates.csv`：调参与降维/特征选择明细
- `outputs/metrics/*training_curve.csv`：逐轮或逐阶段的训练过程数值
- `outputs/metrics/experiment_summary.json`、`unsupervised_summary.json`：实验摘要
- `outputs/predictions/test_predictions.csv`：10,000 条测试样本的真实标签与各模型预测
- `outputs/models/optimized_model.joblib`：可直接复用的优化模型（含标准化器与分类器）
- `outputs/models/optimized_model_metadata.json`：优化模型的最终参数、特征配置与类别名称
- `outputs/logs/run.log`：本地完整运行日志（运行时生成，不上传 GitHub）

## 代码结构

```text
main.py                    命令行入口与日志
src/config.py              路径、随机种子、类别与实验配置
src/data_utils.py          CIFAR-10 读取、分层划分、特征缓存
src/features.py            HOG、颜色直方图、下采样 RGB 特征
src/modeling.py            监督模型、K-Means、调参与降维/特征选择
src/evaluation.py           Accuracy、Precision、Recall、F1、分类报告
src/plotting.py            全部中文图表
src/experiment.py          实验总流程与结果保存
```

仓库不上传实验报告及报告生成脚本；如需本地重新生成报告，相关依赖需单独安装。

## 复用已保存模型

```python
import joblib

from src.config import FEATURE_CONFIG
from src.features import extract_features
from src.modeling import predict_from_bundle

# images: shape = (N, 32, 32, 3), uint8 RGB
features = extract_features(images, FEATURE_CONFIG)
bundle = joblib.load("outputs/models/optimized_model.joblib")
predicted_labels = predict_from_bundle(features, bundle)
names = [bundle["class_names"][int(i)] for i in predicted_labels]
```

模型包包含 `scaler`、优化后的 `SGDClassifier`、特征配置和类别名称；若最终方案选择 PCA 或特征选择，加载后的预测辅助函数也会自动应用相同的预处理。 

