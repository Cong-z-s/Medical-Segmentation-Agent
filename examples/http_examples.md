# HTTP API 调用样例（供 Agent / 前端队友直接对接）

> **重要路径约定**：当前 HTTP 服务接收的所有 `input_path`、`output_dir`、`mask_path` 均为**模型服务端本机可访问的文件路径**，不含浏览器文件上传功能。如果前端支持上传，请先由上游服务将文件落盘到服务端共享存储，再把服务端路径传给本接口。

## 启动服务

```powershell
D:\czs\Desktop\model\nnUNet-Segmentation-Agent\.venv\Scripts\python.exe -m Model.api_server --host 127.0.0.1 --port 8800
```

*(若该虚拟环境未装 HTTP 依赖，请先按 `Model/requirements-http.txt` 安装 `starlette` 与 `uvicorn`)*

---

## 1. 健康检查 `GET /health`

```bash
curl http://127.0.0.1:8800/health
```

成功响应 (`200 OK`)：
```json
{
  "status": "ok",
  "busy": false,
  "tasks": ["liver_tumor_nnunet"]
}
```

---

## 2. 推理前输入校验 `POST /validate`

```bash
curl -X POST http://127.0.0.1:8800/validate \
  -H "Content-Type: application/json" \
  -d '{"input_path": "D:/czs/Desktop/model/MedSegAgent/Model/data/Task03_Liver/imagesTr/liver_77.nii.gz"}'
```

成功响应 (`200 OK`)：
```json
{
  "ok": true,
  "tool": "validate_ct_image",
  "data": {
    "valid": true,
    "input_path": "D:\\czs\\Desktop\\model\\MedSegAgent\\Model\\data\\Task03_Liver\\imagesTr\\liver_77.nii.gz",
    "shape": [512, 512, 75],
    "voxel_spacing_mm": [0.703125, 0.703125, 5.0],
    "dtype": "int16",
    "size_bytes": 28269023
  }
}
```

---

## 3. 执行病灶分割 `POST /segment`

```bash
curl -X POST http://127.0.0.1:8800/segment \
  -H "Content-Type: application/json" \
  -d '{
    "input_path": "D:/czs/Desktop/model/MedSegAgent/Model/data/Task03_Liver/imagesTr/liver_77.nii.gz",
    "task": "liver_tumor_nnunet",
    "output_dir": "D:/czs/Desktop/model/MedSegAgent/outputs/case_77",
    "targets": ["liver", "cancer"],
    "device": "auto",
    "fast": false,
    "task_id": "agent-job-001"
  }'
```

成功响应 (`200 OK`)：
```json
{
  "ok": true,
  "tool": "segment_lesion",
  "data": {
    "task": "liver_tumor_nnunet",
    "modality": "CT",
    "backend": "nnunetv2",
    "task_id": "agent-job-001",
    "model_version": "liver-v1",
    "checkpoint_name": "checkpoint_best.safetensors",
    "checkpoint_sha256": "fa84ed4e2680774f7deb8c88ffa68f38350c6d601890a1c64028624fff691168",
    "configuration": "3d_fullres",
    "folds": [0],
    "inference_parameters": {
      "fast": false,
      "tile_step_size": 0.5,
      "use_gaussian": true,
      "use_mirroring": true
    },
    "device_used": "gpu",
    "load_seconds": 1.2,
    "inference_seconds": 18.5,
    "elapsed_seconds": 19.8,
    "multilabel_mask_path": ".../liver_tumor_nnunet_multilabel.nii.gz",
    "execution_record_path": ".../execution_record.json",
    "regions": [
      {
        "name": "liver",
        "label_id": 1,
        "mask_path": ".../liver_tumor_nnunet__liver.nii.gz",
        "voxel_count": 512000,
        "volume_mm3": 1265625.0,
        "volume_ml": 1265.625,
        "is_empty": false,
        "bbox_min": [60, 120, 10],
        "bbox_max": [310, 380, 68]
      },
      {
        "name": "cancer",
        "label_id": 2,
        "mask_path": ".../liver_tumor_nnunet__cancer.nii.gz",
        "voxel_count": 4200,
        "volume_mm3": 10382.812,
        "volume_ml": 10.3828,
        "is_empty": false,
        "bbox_min": [140, 210, 32],
        "bbox_max": [185, 255, 44]
      }
    ],
    "warnings": [
      "Segmentation output indicates predicted class regions only and does not constitute a clinical diagnosis."
    ]
  }
}
```

---

## 4. 失败响应样例

### 输入文件不存在 (`404 Not Found`)
```json
{
  "ok": false,
  "tool": "segment_lesion",
  "error_code": "INPUT_NOT_FOUND",
  "error": "Input file does not exist: D:\\missing.nii.gz",
  "details": {
    "input_path": "D:\\missing.nii.gz"
  }
}
```

### 单 GPU 正在推理中 (`429 Too Many Requests`)
```json
{
  "ok": false,
  "tool": "segment_lesion",
  "error_code": "SERVER_BUSY",
  "error": "Another segmentation inference is currently running on this GPU. Retry later."
}
```

### 请求参数错误 (`400 Bad Request`)
```json
{
  "ok": false,
  "tool": "segment_lesion",
  "error_code": "INVALID_REQUEST",
  "error": "Unsupported targets ['spleen'] for 'liver_tumor_nnunet'. Valid: ['cancer', 'liver'].",
  "details": {
    "unknown_targets": ["spleen"],
    "valid_targets": ["cancer", "liver"]
  }
}
```
