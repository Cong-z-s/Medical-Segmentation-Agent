# 模型权重放置说明 (`liver-v1`)

由于 `checkpoint_final.safetensors` 体积约 **249 MB**（超过 GitHub 单文件 100 MB 限制），权重文件不直接提交到 Git，已通过 `.gitignore` 排除。

请从团队网盘或 GitHub Release 下载 `checkpoint_final.safetensors` 放置在本目录下：
`checkpoints/liver-v1/fold_0/checkpoint_final.safetensors`

校验信息（见上级目录 `model_manifest.json`）：
- `model_version`: `liver-v1`
- `SHA-256`: `56e870b15d88482b898ec852b4e83739eec9b9f2f5f2b0f5fb5000a37304d255`
