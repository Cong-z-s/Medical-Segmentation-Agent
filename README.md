# 医学图像病灶分割智能体 — 初始工程 V0.1

这是接口开发脚手架，不是已完成的医学分割系统。当前只依赖 NumPy，包含可运行的 Mock、部分工具适配与测试。没有真实 MedSAM、LLM 或 Gradio 实现，也没有下载模型和数据。

## Windows PowerShell（Python 3.10+）
在解压后的项目根目录运行：
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m unittest discover -v
```
预期示例：success=true，area_pixels=10000，area_ratio≈0.03815，message=MOCK ONLY；6项单元测试通过。Mock仅将矩形区域标记为前景，refine是无操作。

## 文件与分工
- interfaces.py：双方共同维护的六个视觉接口及返回结构。
- vision/mock.py：B开发用模拟实现；A可参考其签名开发 vision/medsam.py。
- agent/tools.py：B负责；已实现最小segment、inspect适配，其余工具、LLM、会话隔离、异常捕获、UI和反馈状态机待开发。
- demo.py：无GPU演示；tests/test_interface.py：模拟接口测试，真实实现交付后另做契约测试。
- docs/architecture.md：详细架构及接口契约；docs/report_outline.md：实施报告初稿与填充框架。

正式联调时创建 MedSAMVision，实现六个接口，初始化成功后将该实例注入 VisionTools，业务接口保持一致。真实模型及GPU依赖由A确定后双方锁定版本。本工程不含真实推理性能数据。
