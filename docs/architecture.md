# 系统架构与接口设计 V0.1

## 范围与约束
计算机视觉课程作业，两人、14天。暂定 MedSAM + Kvasir-SEG + LLM + Gradio；二维RGB内窥镜图像，单提示框、单病灶，不训练模型，不作临床诊断。LLM型号及权重路径由实际环境确定。Mock仅供开发。

## 逻辑架构
```mermaid
flowchart TD
 U[Gradio交互 B] --> A[智能体决策与状态 B]
 A --> T[工具适配 B]
 T --> I[VisionInterface 共同]
 I --> M[MedSAM及视觉处理 A]
 M --> D[数据与实验评价 A]
 T --> A
 A --> U
```

任务流程：上传图像→解析指令→验证提示框（缺失则暂停并请求用户）→分割→掩膜检查→可选后处理并再次检查→可视化→用户确认或修正→保存。自动重试最多2次；只有参数或策略发生有效变化才重试。检查通过不代表医学正确；用户可以停止或重新框选。

## 模块职责
A：真实模型初始化、预处理、推理、后处理、掩膜检查、可视化、离线评价；B：UI、LLM适配、工具注册及参数验证、会话状态、反馈控制、日志与保存。双方：接口、集成测试、实验协议、报告。每个会话独立保存image_id/mask_id；更换图像后清理当前掩膜及提示框。真实模型每进程加载一次，避免重复加载；并发推理可先串行化。

## 接口契约
- image：非空 numpy.uint8，H×W×3，RGB，0–255，原始尺寸；模型内部负责缩放与归一化。
- bbox：4个Python整数，[x1,y1,x2,y2]；原图坐标；0<=x1<x2<=W、0<=y1<y2<=H；右下边界不包含。UI负责显示坐标映射，A负责模型坐标映射。
- mask：H×W uint8，值0/1，原始尺寸；PNG导出转为0/255。面积为像素数，不是物理面积。
- initialize(checkpoint, device) -> bool：加载模型一次，失败记录日志。
- segment(image,bbox) -> SegmentationResult：success表示执行是否成功；空掩膜可作为执行成功但检查失败的结果；执行失败时mask=None、面积为0、返回错误码。有效bbox可在失败结果中保留；无效bbox用空列表。耗时单位ms，真实实现注明是否含预处理和后处理，GPU计时须同步。
- refine(mask,method) -> ndarray：none或remove_small_regions；返回独立掩膜，不改变输入；实际面积、比例需重算。小区域去除可能损伤真实病灶，不默认启用；Mock为无操作。
- inspect(image,mask) -> dict：valid:bool, issues:list[str], area_pixels:int, area_ratio:float。只检查格式、空掩膜等启发式问题，不提供诊断置信度。
- visualize(image,mask) -> ndarray：RGB uint8，原图尺寸；不改变输入。
- evaluate(mask,gt_mask) -> dict：dice、iou，0–1；仅离线实验使用真实标注；双空均记1，另报双空数。错误掩膜抛ValueError。
- 工具适配：LLM只接收JSON元数据，如image_id、bbox、mask_id和统计量，不接收ndarray；真实标注不进入在线智能体。适配层负责白名单、参数验证、异常捕获和会话隔离。

## 错误与状态
INVALID_IMAGE/MISSING_BBOX/INVALID_BBOX：请求用户修正；MODEL_NOT_READY/OUT_OF_MEMORY/INFERENCE_FAILED：记录并终止或采取明确恢复措施；EMPTY_MASK/INVALID_MASK：检查失败，提示重新框选；IMAGE_NOT_FOUND/MASK_NOT_FOUND：恢复会话或重新上传。不得把失败伪装为正常结果。状态建议：IDLE、NEED_BOX、RUNNING、REVIEW、DONE、FAILED。Mock输出须明确标识。

## 实验协议
固定测试图像、提示框生成方式及模型权重。人工框、GT框、扰动GT框独立报告，不将GT框结果称为全自动分割。对比直接MedSAM与Agent流程，统计Dice/IoU、任务完成率（按预定义任务判据）、工具调用次数、人工交互次数、端到端耗时；对比反馈开关须保持初始提示和样本一致。报告失败样本和样本数量，不虚构结果。

## 里程碑
D1 共同冻结接口及Mock；D2–5 A模型、B智能体及UI；D6–7 首次真实联调；D8–10 反馈与实验；D11–12 验收及结果；D13–14 报告与答辩。接口变更双方确认并更新测试。报告从D1同步撰写。
