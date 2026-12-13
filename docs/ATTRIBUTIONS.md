# 公开数据集、开源框架与参考文献规范标注 (`ATTRIBUTIONS`)

本项目模型层（`Model/`）所使用的公开数据集、开源框架、第三方依赖与参考论文均严格遵守相应开源协议与学术引用规范。本文件可直接附于课程项目实施报告与答辩 PPT 的参考文献/致谢部分。

---

## 1. 公开数据集

- **Medical Segmentation Decathlon (MSD) — Task03_Liver (LiTS)**
  - 来源：Medical Segmentation Decathlon / Liver Tumor Segmentation Benchmark (LiTS)
  - 许可证：`CC-BY-SA 4.0`
  - 用途：本课题 CT 肝脏及肝肿瘤 3D 分割模型的训练与固定 Fold 0 验证集评估（131 例含标注训练数据按病例级固定划分为 104 训练 / 27 验证；70 例官方测试集无公开标注，仅用于推理演示）。
  - 参考文献：
    - Antonelli, M., Reinke, A., Bakas, S., et al. (2022). *The Medical Segmentation Decathlon*. Nature Communications, 13(1), 4128.
    - Bilic, P., Christ, P., Li, H. B., et al. (2023). *The Liver Tumor Segmentation Benchmark (LiTS)*. Medical Image Analysis, 84, 102680.

---

## 2. 核心分割框架与开源库

- **nnU-Net v2 (`nnunetv2==2.9.0`)**
  - 来源：Division of Medical Image Computing, German Cancer Research Center (DKFZ), https://github.com/MIC-DKFZ/nnUNet
  - 许可证：`Apache-2.0`
  - 用途：3D CT 肝脏与肝肿瘤分割网络规划、预处理、训练与滑窗推理。
  - 参考文献：
    - Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*. Nature Methods, 18(2), 203–211.

- **PyTorch (`torch==2.10.0+cu128`)** — BSD-3-Clause
- **NiBabel (`nibabel==5.5.0`)** — MIT（NIfTI 医学影像读取、空间仿射校验与掩膜写出）
- **SciPy (`scipy==1.18.1`) & NumPy (`numpy==2.5.4`)** — BSD-3-Clause（3D 连通域后处理与量化指标计算）
- **Pillow (PIL)** — MIT-CMU（无头模式 CT 肝窗轴位叠加预览图生成）
- **Starlette & Uvicorn**（可选 HTTP 服务层）— BSD-3-Clause
- **TotalSegmentator (`2.18.0`)**（可选对比基线，默认关闭）— Apache-2.0
  - Wasserthal, J., et al. (2023). *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images*. Radiology: Artificial Intelligence.
