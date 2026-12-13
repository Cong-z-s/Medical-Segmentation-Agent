# 医学图像病灶分割智能体 — 视觉模型与接口模块（A 侧交付）

本目录按 `Cong-z-s/Medical-Segmentation-Agent` 仓库组织形式整理，包含 **3D CT 肝脏与肝肿瘤分割模型（`liver-v1`，nnU-Net v2）**、标准化工具接口、输入输出校验、后处理优化、正式评估报告与单元测试，其他成员可直接复制对应目录集成到主仓库。

## 目录结构

```text
Medical-Segmentation-Agent/
├── vision/                     # A 侧核心模型、校验、后处理、预览与 HTTP/Tool 接口
├── checkpoints/liver-v1/       # 固定模型配置与 model_manifest.json（权重文件见 fold_0/README.md）
├── tests/test_vision_model.py  # 10 项边界与工具链单元测试
├── examples/                   # 可直接复制的 Python 与 HTTP 调用样例
├── docs/                       # Fold 0 正式评估报告、消融数据、CT 肝窗对比图与学术引用
├── INTERFACE_CONTRACT.md       # 模型接口规范、错误码表与输出语义约定
├── requirements.txt            # 核心推理依赖（Python 3.12 + PyTorch CUDA + nnU-Net v2）
└── requirements-http.txt       # 可选 HTTP 服务依赖（Starlette + Uvicorn）
```

## 快速验证

```powershell
# 1. 安装核心依赖（建议先安装 CUDA 版 PyTorch）
pip install -r requirements.txt

# 2. 运行 10 项单元测试
pytest tests/test_vision_model.py -v

# 3. Python 调用示例（将 checkpoint_final.safetensors 放到 checkpoints/liver-v1/fold_0/ 后）
python examples/python_usage.py

# 4. 可选：启动 HTTP 服务
python -m vision.api_server --host 127.0.0.1 --port 8800
```

> 详细参数、错误码、语义与路径归属约定见 `INTERFACE_CONTRACT.md`。
