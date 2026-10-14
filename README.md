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
├── extract_features.py                # NIfTI MRI 特征提取
├── wsi_feature_extraction.py          # WSI patch 特征提取
└── test.py                            # 分割结果测试与 Dice 评估
```

## 环境准备

建议使用 Python 3.9+ 和 CUDA 环境运行深度学习相关代码。主要依赖包括：

```bash
pip install torch torchvision numpy scipy nibabel pandas \
    scikit-image pillow timm huggingface_hub openslide-python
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

脚本会对图像进行百分位裁剪、归一化、ROI 掩膜和尺寸缩放，默认输入尺寸为 `D × H × W = 40 × 400 × 400`，并保存为 NumPy 特征文件。

### WSI 特征提取

`wsi_feature_extraction.py` 默认从以下目录读取 `.svs` 和 `.tif` 文件：

```text
data/wsis/
```

提取的特征默认保存至：

```text
data/features/
```

脚本使用缩略图上的 Otsu 阈值筛选组织区域，在 level 0 以 `256 × 256` patch 读取组织，并通过 UNI 生成 patch-level 特征。已有的 `*_features.pt` 文件会被跳过。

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

## 注意事项

- 当前仓库主要包含模型定义和 MRI/WSI 特征提取脚本；完整的训练配置、数据集实现、Cox 融合训练代码和预训练权重需要根据实际实验环境补充。
- `test.py` 依赖 `setting.py` 和 `datasets.brains18`，运行前请确保这些模块及对应数据列表文件已准备好。
- MRI 与 WSI 特征应通过患者 ID 或其他稳定键进行配对，再与临床变量合并，避免数据泄漏。
- 预训练权重、患者数据和 WSI 通常不应提交到代码仓库，请按项目数据管理规范单独保存。

## 许可证

本项目使用仓库中的 [LICENSE](LICENSE) 文件所声明的许可证。
