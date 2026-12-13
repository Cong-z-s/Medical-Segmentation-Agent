# CT 病灶分割模型接口规范 (`Model/` Interface Specification)

本文档面向负责 **Agent 编排 / Web 交互 / 前端可视化** 的团队成员，固定模型层对外契约、错误码、语义边界与文件追溯规范。

---

## 1. 交付模型与固定版本

- **默认任务名**：`liver_tumor_nnunet`
- **固定版本**：`liver-v1`（不可变快照目录：`Model/releases/liver-v1/`）
- **配置与权重**：`3d_fullres`，`Fold 0`，`checkpoint_final.safetensors`（与 27 例 Fold 0 评估报告 100% 对应同一权重）
- **权重校验和**：`56e870b15d88482b898ec852b4e83739eec9b9f2f5f2b0f5fb5000a37304d255`（见 [model_manifest.json](file:///d:/czs/Desktop/model/MedSegAgent/Model/releases/liver-v1/model_manifest.json)）
- **依赖范围**：
  - 仅运行自训练肝脏模型：安装 [requirements-core.txt](file:///d:/czs/Desktop/model/MedSegAgent/Model/requirements-core.txt)（**默认关闭 TotalSegmentator 后端**，无需安装 TotalSegmentator）。
  - 需要启动 HTTP API 服务：额外安装 [requirements-http.txt](file:///d:/czs/Desktop/model/MedSegAgent/Model/requirements-http.txt)。
  - 可选扩展其他 CT 预训练任务：安装 [requirements-optional-totalseg.txt](file:///d:/czs/Desktop/model/MedSegAgent/Model/requirements-optional-totalseg.txt) 并显式传 `enable_totalseg_builtin=True`。

---

## 2. 统一响应格式与错误码

无论通过 Python `LesionAgentInterface.dispatch()` 还是 HTTP API 调用，均返回统一 JSON 结构：

- **成功**：
  ```json
  {"ok": true, "tool": "<tool_name>", "data": { ... }}
  ```
- **失败**：
  ```json
  {"ok": false, "tool": "<tool_name>", "error_code": "<CODE>", "error": "可读说明", "details": { ... }}
  ```

### 稳定错误码表

| 错误码 (`error_code`) | HTTP 状态码 | 含义 | 上游建议处理方式 |
| --- | --- | --- | --- |
| `INVALID_REQUEST` | 400 | 参数缺失、类型错误、非法任务或非法目标标签 | 修正调用参数 |
| `INPUT_NOT_FOUND` | 404 | `input_path` 或 `mask_path` 不存在 | 检查文件是否已落盘到服务端 |
| `INVALID_IMAGE` | 400 | 文件损坏、扩展名不支持、非 3D、spacing/affine 无效、或组合掩膜空间不一致 | 提示用户重新上传合法 3D NIfTI |
| `MODEL_NOT_READY` | 503 | 模型权重或 `plans.json`/`dataset.json` 缺失 | 检查 `Model/releases/liver-v1/` 完整性 |
| `DEVICE_UNAVAILABLE` | 503 | 显式请求的 `gpu`/`cuda`/`mps` 在当前环境不可用 | 切换 `device="auto"` 或部署到 CUDA 环境 |
| `SERVER_BUSY` | 429 | 单 GPU 正在执行另一个推理任务 | 稍后重试或排队 |
| `OUTPUT_CONFLICT` | 409 | 另一个并发请求正在写入同一 `output_dir` | 为每次任务分配独立 `output_dir` |
| `INFERENCE_FAILED` | 500 | 推理过程发生运行时异常 | 记录日志并回报失败 |
| `OUTPUT_VALIDATION_FAILED` | 500 | 未生成输出、输出不可读、空间不一致或出现 `{0,1,2}` 之外的非法标签 | 视为推理失败，不向用户展示残缺结果 |

---

## 3. 核心接口与参数约定

### 3.1 `validate_ct_image` / `POST /validate`
在启动耗时推理前独立检查服务端上的 3D CT 文件。
- **必填**：`input_path: str`
- **校验项**：文件存在、`.nii`/`.nii.gz` 可读取、必须为 3D 数组、voxel spacing 为有限正数、affine 为有限非奇异 4×4 矩阵。

### 3.2 `segment_lesion` / `POST /segment`

| 参数 | 必填 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `input_path` | 是 | `str` | — | **服务端本地** 3D `.nii` / `.nii.gz` CT 文件路径 |
| `output_dir` | 是 | `str` | — | **服务端本地**输出目录（建议每次任务唯一，防止并发覆盖） |
| `task` | 否 | `str` | `"liver_tumor_nnunet"` | 分割任务名 |
| `targets` | 否 | `list[str]` | `["liver", "cancer"]` | 导出的二值掩膜列表，允许值：`["liver", "cancer"]` 的非空子集 |
| `device` | 否 | `str` | `"auto"` | `auto` / `gpu` / `cuda` / `mps` / `cpu` |
| `fast` | 否 | `bool` | `false` | 对本地 `liver_tumor_nnunet` 表示**关闭测试时镜像增强（TTA）**以提速 |
| `task_id` | 否 | `str` | `null` | 由上游 Agent 生成的任务 ID，会原样写入返回结果与 `execution_record.json` |

### 3.3 `postprocess_lesion_mask` / `POST /postprocess`
对 `{0, 1, 2}` 多标签掩膜执行解剖先验与 3D 连通域后处理：
- **必填**：`multilabel_path`、`output_dir`
- **可选**：`keep_largest_liver_cc=true`（保留最大整肝连通域）、`clip_cancer_to_liver=true`（肿瘤裁剪至肝内）、`min_cancer_volume_mm3=50.0`（过滤微小孤立假阳性连通域的物理体积阈值）

### 3.4 `evaluate_segmentation` / `POST /evaluate`
在有参考标注（Ground Truth）时执行单例指标评估（严格校验空间几何一致）：
- **必填**：`pred_path`、`gt_path`
- **返回**：`liver_dice`、`liver_iou`、`cancer_dice`、`cancer_iou`、`gt_cancer_ml`、`pred_cancer_ml`

### 3.5 `render_overlay_preview` / `POST /preview`
无头导出 CT 肝窗（默认 `W=150, L=50`）轴位叠加预览图 PNG（绿=整肝，红=肿瘤）：
- **必填**：`ct_path`、`mask_path`、`output_png_path`
- **可选**：`gt_mask_path`（传入后生成“原图 | GT | 预测”三联对比图）、`slice_index`（省略时自动定位最大肿瘤层面）

---

## 4. 输出语义与临床边界约定

1. **多标签与二值掩膜关系**：
   - 多标签输出 `liver_tumor_nnunet_multilabel.nii.gz` 仅包含 `0`（背景）、`1`（肝实质）、`2`（肝肿瘤）。
   - **整肝掩膜（`liver`）包含肿瘤区域**（`multilabel >= 1`）；肿瘤掩膜（`cancer`）为 `multilabel == 2`。
2. **度量与坐标定义**：
   - 体积单位：`volume_mm3` 为 **mm³**，`volume_ml` 为 **mL**（`volume_mm3 / 1000`）。
   - 包围盒：`bbox_min` / `bbox_max` 为 3D **体素索引**，`bbox_max` 为**包含端点（inclusive）**；空掩膜时均为 `null`。
3. **异常与边界语义**：
   - **肿瘤掩膜为空**：属于正常结果，返回 `is_empty: true`、`voxel_count: 0`、`volume_ml: 0.0`。
   - **整肝掩膜为空**：正常返回，但会在 `warnings` 中明确告警提示检查输入影像覆盖范围、方向与预测质量。
   - **非诊断声明**：预测出 `cancer` 仅代表分割模型类别输出，**不构成临床确诊结论**，上游 Agent 不得将其转写为确诊结果。
4. **文件系统归属**：
   - 当前 HTTP 服务**不包含文件上传端点**，所有路径均指**模型服务所在机器的文件系统路径**。
5. **可追溯性**：
   - 每次成功推理均在返回值中包含 `task_id`、`model_version`、`checkpoint_name`、`checkpoint_sha256`、`configuration`、`folds`、`inference_parameters`、`load_seconds`、`inference_seconds`，并自动在 `output_dir/execution_record.json` 落盘完整执行记录。
