# MCR-Surv Net

MCR-Surv Net 是一个面向医学影像组学与病理图像融合的生存分析框架。项目采用 **late fusion** 策略，分别从 T2 加权 MRI、H&E 全切片图像（WSI）和临床变量中提取信息：

- **MRI 分支**：对肿瘤体积（Tumor VOI）进行预处理，使用冻结的 3D MedicalNet/ResNet 编码器提取 MRI 表征，并映射为 Rad-score。
- **WSI 分支**：从 H&E 全切片图像中筛选组织区域，切分为 `256 × 256` patch，使用冻结的 UNI（ViT-Large）编码器提取病理表征，并映射为 Path-score。
- **融合与生存分析**：不直接拼接各模态 embedding，而是先将每个模态压缩为风险分数，再与临床变量（当前框架图示例为 ALP）进行 late fusion，最终通过 Cox 模型预测生存风险和 DFS。

## 研究框架

![MCR-Surv Net architecture](image/MCR-Surv-Net-architecture.png)

> 编码器保持冻结；MRI 分支由 2048 维表征映射为 2 个特征，WSI 分支由 1024 维表征映射为 12 个特征。具体训练和融合实现可根据实验配置接入下游 Cox 模型。

## 目录结构

```text
.
├── image/
│   └── MCR-Surv-Net-architecture.png  # 研究框架图
├── models/
│   └── resnet.py                      # 3D ResNet/MedicalNet 模型
├── utils/
│   ├── file_process.py                # 文件读取工具
│   └── logger.py                      # 日志工具
├── model.py                           # 模型构建与预训练权重加载
├── setting.py                         # 分割评估命令行配置
├── datasets/brains18.py               # NIfTI 分割数据集
├── extract_features.py                # NIfTI MRI 特征提取
├── wsi_feature_extraction.py          # WSI patch 特征提取
├── survival_pipeline.py               # 特征选择、融合与生存评估
├── molecular_analysis.py              # 表达矩阵和单细胞输入的后续分析
└── test.py                            # 分割结果测试与 Dice 评估
```

## 环境准备

建议使用 Python 3.9+ 和 CUDA 环境运行深度学习相关代码。固定版本依赖见
[`requirements.txt`](requirements.txt)：

```bash
pip install -r requirements.txt
```

`openslide-python` 还需要系统安装 OpenSlide。例如在 Ubuntu/Debian 上：

```bash
sudo apt-get install openslide-tools
```

使用 UNI 预训练模型时，需要能够访问 Hugging Face 模型仓库；如仓库需要权限，请先完成 Hugging Face 登录。

## 数据准备

### MRI 特征提取

`extract_features.py` 接收：

- MRI T2 图像：NIfTI 格式（`.nii` 或 `.nii.gz`）
- 与图像尺寸一致的 ROI 掩膜：NIfTI 格式
- 3D ResNet/MedicalNet 预训练权重

脚本对 MRI 执行 N4 bias field correction、肿瘤 VOI 内 Z-score normalization，
按 NIfTI affine 估计的原始 spacing 重采样到目标 spacing，并对 VOI 做三次插值
缩放。默认输入尺寸为 `D × H × W = 40 × 400 × 400`，并保存为 NumPy 特征文件。
N4 需要 `SimpleITK`，所有标准化参数均从当前 VOI 计算；若要进行严格的跨队列
训练/验证隔离，应在训练队列拟合外部标准化器后锁定参数。

### WSI 特征提取

`wsi_feature_extraction.py` 默认从以下目录读取 `.svs` 和 `.tif` 文件：

```text
data/wsis/
```

提取的特征默认保存至：

```text
data/features/
```

脚本使用 HSV 饱和度/亮度规则筛选组织区域，并在无组织时回退到 Otsu 阈值；
在 level 0 以 `256 × 256` patch 读取组织，通过 UNI 生成 patch-level 特征。
代码提供可加载训练后参数的 `AttentionPool` 模块；只有传入
`--attention-checkpoint` 时才会生成患者级 attention pooling 结果，未训练的
attention 层不会被自动用于生成研究结果。Vahadane 归一化需要安装可选的
`torchstain`，并在代码配置中显式启用

## 使用示例

### 提取单个 MRI 的深度特征

```bash
python extract_features.py \
    --image_path path/to/mri_T2.nii.gz \
    --roi_mask_path path/to/tumor_mask.nii.gz \
    --pretrain_path path/to/medicalnet_checkpoint.pth \
    --model_depth 101 \
    --input_D 40 \
    --input_H 400 \
    --input_W 400 \
    --output_path outputs/mri_features.npy
```

如需仅使用 CPU，可添加：

```bash
--no_cuda
```

### 提取 WSI 特征

将 WSI 放入 `data/wsis/` 后运行：

```bash
python wsi_feature_extraction.py
```

如需修改输入输出目录，可在脚本入口处调整 `INPUT_DIR` 和 `OUTPUT_DIR`。
也可以通过命令行显式选择染色归一化：

```bash
python wsi_feature_extraction.py --input-dir data/wsis \
    --output-dir data/features --stain-normalization vahadane \
    --target-stain path/to/reference_he.png \
    --attention-checkpoint path/to/attention_pool.pt
```

### 生存分析

```bash
python survival_pipeline.py \
    --table data/patient_features.csv \
    --modality-columns rad_score path_score \
    --clinical-columns ALP
```

脚本按四个阶段执行：训练集单变量 Cox（P < 0.05）、按训练集 C-index 保留
相关特征对中更优者、10-fold LASSO-Cox 选择惩罚参数，以及训练集多变量 Cox
late fusion。标准化、筛选和模型均只在训练集拟合；如果 CSV 提供
`train`、`internal_validation`、`external_test` 标签列，可用
`--split-column` 对两个验证队列分别输出结果。输出包括风险分数、固定时间点
AUC、C-index、Kaplan-Meier log-rank P 值和 decision curve。

### 分子和单细胞后续分析

`molecular_analysis.py` 接受样本/细胞 × 基因的 CSV 和行对齐的 metadata CSV，
输出目标基因比较、cluster marker 统计、细胞计数与比例

## 尚未随仓库发布的研究资产

- 患者 MRI/WSI、临床表、转录组和单细胞数据不能由代码仓库推断或补造；
- MedicalNet/UNI 权重受其发布条款和文件大小限制，需按 `--pretrain_path` 或
  Hugging Face 权限单独获取，仓库不包含伪造权重；
- 转录组和单细胞分析需要原始矩阵、注释、批次校正和统计分析协议。
- 若论文确实使用不同的 WSI 染色归一化、attention pooling、MRI 重采样或特征
  选择阈值，应将真实配置文件、随机种子、训练/验证划分和权重清单一并发布。

## 许可证

本项目使用仓库中的 [LICENSE](LICENSE) 文件所声明的许可证。
