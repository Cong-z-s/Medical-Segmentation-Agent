# 视觉算法模块---智能体模块接口契约（API Contract）

> 项目：医学图像病灶分割智能体\
> 版本：v1.0-draft\
> 适用成员：A（视觉算法模块）、B（智能体与交互模块）\
> 维护原则：**接口定义由双方共同确认；A实现接口；B按接口调用。**\
> 当前状态：开发对接规范，实际实现后需通过接口测试确认。

------------------------------------------------------------------------

## 0. 本文档解决什么问题

本文件是A、B两位成员之间的唯一接口约定。目标是让双方并行开发：

-   **A负责**：图像文件检查与读取、图像预处理、MedSAM推理、掩膜检查与后处理、指标计算、可视化和结果保存。
-   **B负责**：LLM接入、自然语言任务解析、工具注册、任务规划、工作流执行、人工确认、Gradio界面和任务报告。
-   **双方共同负责**：`interfaces.py`、接口变更、联调测试和版本发布。

B不应直接调用MedSAM内部类、模型编码器或推理细节；B只调用A实现的统一服务类。A也不应在视觉模块中实现LLM、Gradio或工作流逻辑。

### 0.1 关键约束

1.  先按本文档实现和联调，再考虑扩展功能。
2.  函数名称、参数名称、参数类型、返回类型和异常语义均属于接口的一部分。
3.  任何破坏兼容性的变更，必须由A、B共同确认，并同步修改`interfaces.py`、本文件和测试。
4.  不允许LLM自由生成Python代码或直接执行任意系统命令。
5.  没有真实标注（Ground Truth,
    GT）时，不得计算或展示Dice、IoU、Precision、Recall。
6.  MedSAM是提示式分割模型：**分割接口需要图像和提示框**。当前v1.0不包含自动病灶检测/自动提示框生成。
7.  所有图像和掩膜都在明确的图像坐标空间中传递；不得在未记录变换的情况下改变图像尺寸。

------------------------------------------------------------------------

## 1. 目录和模块约定

建议仓库结构：

``` text
Medical-Segmentation-Agent/
├── app.py
├── interfaces.py                 # 双方共同维护：唯一接口定义
├── vision/
│   ├── __init__.py
│   ├── medsam_service.py          # A实现：MedSAMVisionService
│   ├── image_io.py                # A内部实现
│   ├── preprocessing.py           # A内部实现
│   ├── postprocessing.py          # A内部实现
│   ├── metrics.py                 # A内部实现
│   └── visualization.py           # A内部实现
├── agent/
│   ├── __init__.py
│   ├── llm.py                     # B实现
│   ├── tool_registry.py           # B实现
│   ├── planner.py                 # B实现
│   ├── executor.py                # B实现
│   ├── state.py                   # B实现
│   └── report.py                  # B实现
├── ui/
│   └── gradio_app.py              # B实现
├── tests/
│   ├── test_interfaces.py
│   ├── test_vision_service.py
│   └── test_agent_workflow.py
├── configs/
│   └── example.yaml
├── data/                          # 本地数据，不提交Git
├── checkpoints/                   # 本地模型权重，不提交Git
└── outputs/                       # 本地运行结果
```

### 1.1 文件归属

  -------------------------------------------------------------------------------------------------------
  文件                             负责人                  说明
  -------------------------------- ----------------------- ----------------------------------------------
  `interfaces.py`                  A+B共同                 数据结构、Protocol、异常定义；冻结后双方遵守

  `vision/medsam_service.py`       A                       实现`VisionService`中声明的方法

  `vision/*.py`                    A                       视觉模块内部实现，B不直接依赖

  `agent/*.py`                     B                       智能体、工具封装、工作流

  `ui/gradio_app.py`               B                       Web界面

  `tests/test_vision_service.py`   A主责                   视觉接口测试

  `tests/test_agent_workflow.py`   B主责                   工具调用和工作流测试

  `tests/test_interfaces.py`       A+B                     接口兼容性测试
  -------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 2. 全局数据规范（必须统一）

### 2.1 图像格式

视觉服务内部统一使用：

-   类型：`numpy.ndarray`
-   形状：`(H, W, 3)`
-   通道顺序：RGB，不是BGR
-   数据类型：`uint8`
-   像素范围：`0–255`
-   数组应为可连续访问的内存布局（必要时由A内部调用`np.ascontiguousarray`）

**B传入视觉服务的图像必须符合上述格式。**
如果Gradio上传的图像是PIL对象或文件路径，B调用`load_image()`转换，不要自行猜测通道顺序。

### 2.2 掩膜格式

-   类型：`numpy.ndarray`
-   形状：`(H, W)`
-   数据类型：`uint8`
-   取值：背景`0`，前景`1`
-   掩膜空间尺寸必须与传入`segment()`的图像一致。
-   保存PNG时可以将0/1转换为0/255，但接口内存中的掩膜仍统一为0/1。

### 2.3 提示框格式

统一使用：

``` python
(x1, y1, x2, y2)
```

含义：

-   `x`表示水平方向列坐标，`y`表示垂直方向行坐标。
-   左上角为`(x1, y1)`，右下边界为`(x2, y2)`。
-   使用原始输入图像的像素坐标。
-   合法范围：`0 <= x1 < x2 <= W`，`0 <= y1 < y2 <= H`。
-   `x2/y2`表示右侧/下侧边界，按Python切片的右开区间约定处理。
-   若MedSAM内部使用不同坐标约定或缩放坐标，由A在适配器内部转换；B不处理模型内部坐标。

### 2.4 尺寸和坐标

v1.0约定：`preprocess_image()`默认只做颜色、数据类型和数组布局标准化，不改变图像宽高。MedSAM内部如需缩放或填充，由A负责，并将预测掩膜恢复到传入图像的`H×W`尺寸。

因此，B调用`segment(image, bbox)`后，得到的`mask.shape`必须等于`image.shape[:2]`。

### 2.5 命名约定

-   Python函数和字段：`snake_case`
-   类名：`PascalCase`
-   图像ID、任务ID：字符串
-   耗时单位：毫秒（ms）
-   坐标格式：`xyxy`
-   面积占比：`0.0–1.0`之间的浮点数

------------------------------------------------------------------------

## 3. `interfaces.py`中必须包含的类型

A、B先共同确认仓库根目录的`interfaces.py`。本文件配套提供了接口模板，类型定义以该文件为准。

### 3.1 配置对象

  -------------------------------------------------------------------------------------------------------------------------------
  类型                    字段                            含义
  ----------------------- ------------------------------- -----------------------------------------------------------------------
  `PreprocessConfig`      `convert_to_rgb: bool = True`   是否统一转换为RGB

                          `ensure_uint8: bool = True`     是否转换为uint8

  `SegmentationConfig`    `mask_threshold: float = 0.5`   将模型概率/得分转为二值掩膜的阈值；若模型已输出二值掩膜则按适配器实现

  `PostprocessConfig`     `method: str = "none"`          `none`、`largest_component`、`remove_small_components`、`fill_holes`

                          `min_component_area: int = 0`   小连通域过滤的最小面积，单位像素

                          `keep_largest: bool = False`    是否只保留最大连通域
  -------------------------------------------------------------------------------------------------------------------------------

### 3.2 返回对象

  ------------------------------------------------------------------------------------------------------------------------------------------------------
  返回对象                关键字段                                                                               说明
  ----------------------- -------------------------------------------------------------------------------------- ---------------------------------------
  `FileCheckResult`       `valid, path, format, width, height, channels, file_size_bytes, error_code, message`   文件检查结果；检查失败时`valid=False`

  `ImageData`             `image, path, width, height, original_mode`                                            已读取的RGB图像和元信息

  `PreprocessResult`      `image, original_shape, output_shape, operations, warnings`                            标准化后的图像；v1.0默认不改变宽高

  `ModelInfo`             `name, checkpoint, device, initialized`                                                模型状态和版本信息

  `SegmentationResult`    `mask, bbox, inference_time_ms, model_name, checkpoint_name, metadata`                 分割掩膜及推理元数据

  `MaskInspection`        `valid, height, width, foreground_pixels, area_ratio, is_empty, warnings`              掩膜质量检查结果

  `PostprocessResult`     `mask, method, changed_pixels, metadata`                                               后处理结果

  `MetricsResult`         `dice, iou, precision, recall, tp, fp, fn`                                             有GT时的定量指标

  `SaveResult`            `saved, output_dir, files, message`                                                    保存状态和文件路径
  ------------------------------------------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 4. A必须实现的视觉服务接口

A需要实现一个类，例如：

``` python
class MedSAMVisionService:
    ...
```

该类必须实现`interfaces.py`中`VisionService`
Protocol声明的方法。B只通过该服务对象调用，不直接导入A内部的MedSAM封装类。

### 4.1 初始化模型

``` python
initialize(checkpoint_path: str, device: str = "cuda") -> ModelInfo
```

**负责人：A**

输入： - `checkpoint_path`：实际模型权重文件路径。 -
`device`：`"cuda"`或`"cpu"`。

输出： - `ModelInfo`，包含模型名称、权重文件名、设备和初始化状态。

约定： - 初始化成功后，后续`segment()`可直接调用。 -
权重不存在、模型结构不匹配或设备不可用时，应抛出`VisionError`。 -
不允许每次`segment()`都重新加载模型。 -
如果GPU不可用，是否自动回退CPU应在配置中明确；不得静默改变设备。

### 4.2 检查文件

``` python
check_file(file_path: str) -> FileCheckResult
```

**负责人：A**

检查： - 文件是否存在。 - 扩展名和实际格式是否支持。 -
文件是否可解码。 - 图像宽、高、通道数和文件大小。 -
是否为零尺寸或明显损坏的文件。

约定： -
对普通文件错误，返回`valid=False`及`error_code/message`，不应让Gradio页面直接崩溃。 -
此函数只检查，不负责修改原始文件。 -
建议支持PNG、JPG/JPEG；如需支持BMP/TIFF，由A在README中注明。

### 4.3 读取图像

``` python
load_image(file_path: str) -> ImageData
```

**负责人：A**

输出： - `ImageData.image`必须是RGB、`uint8`、`H×W×3`的NumPy数组。 -
`width`和`height`必须与图像数组对应。

约定： - 灰度图转换为RGB。 -
RGBA图像转换为RGB，透明通道处理方式应固定并记录。 -
读取失败时抛出`VisionError(code="IMAGE_READ_FAILED")`。

### 4.4 图像预处理

``` python
preprocess_image(
    image: np.ndarray,
    config: PreprocessConfig | None = None
) -> PreprocessResult
```

**负责人：A**

输入：符合第2.1节格式的RGB图像。

输出： - `PreprocessResult.image`：预处理后的RGB `uint8`数组。 -
`original_shape`和`output_shape`。 -
`operations`：实际执行的预处理操作。 - `warnings`：可能的告警。

v1.0要求： - 完成RGB、uint8和内存布局标准化。 -
默认不改变宽高，不做不可逆裁剪。 -
MedSAM内部要求的resize/normalize由A在模型适配器中完成。 -
如果后续确实需要改变宽高，必须增加坐标变换信息并经双方确认后升级接口版本。

### 4.5 MedSAM分割推理（核心接口）

``` python
segment(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    config: SegmentationConfig | None = None
) -> SegmentationResult
```

**负责人：A；B调用**

输入： - `image`：RGB、uint8、`H×W×3`。 -
`bbox`：原图像素空间下的`(x1,y1,x2,y2)`。 - `config`：分割配置，可不传。

输出： - `mask`：`H×W`、`uint8`、0/1掩膜。 -
`bbox`：本次使用的提示框。 - `inference_time_ms`：模型推理耗时。 -
`model_name`、`checkpoint_name`和`metadata`。

强制约定： 1. 未初始化模型时抛出`MODEL_NOT_INITIALIZED`。 2.
输入图像格式错误时抛出`INVALID_IMAGE`。 3.
提示框越界或面积为0时抛出`INVALID_BBOX`。 4.
成功返回的掩膜尺寸必须与输入图像一致。 5.
模型内部的图像缩放、提示框坐标变换和掩膜还原由A处理。 6.
不得在此函数内执行LLM调用、Gradio交互或写入任务级报告。 7.
当前v1.0不负责自动生成bbox，也不负责自动检测病灶。

### 4.6 掩膜检查

``` python
inspect_mask(
    mask: np.ndarray,
    expected_shape: tuple[int, int] | None = None
) -> MaskInspection
```

**负责人：A；B调用**

检查： - 是否为二维数组。 - 是否存在NaN/Inf。 -
是否为合法二值掩膜（或可安全二值化）。 -
尺寸是否符合`expected_shape`。 - 前景像素数量和面积占比。 -
是否为空掩膜。

约定： - 空掩膜不一定是代码异常，应返回`is_empty=True`并给出warning。 -
尺寸不一致属于无效结果。 - 不得擅自把空掩膜改成全背景以外的内容。

### 4.7 掩膜后处理

``` python
postprocess_mask(
    mask: np.ndarray,
    config: PostprocessConfig
) -> PostprocessResult
```

**负责人：A；B调用**

v1.0可支持： - `none`：不处理。 -
`largest_component`：仅保留最大连通域。 -
`remove_small_components`：移除小于指定面积的连通域。 -
`fill_holes`：填充内部孔洞。

约定： - 输入、输出掩膜均为`H×W`、0/1。 -
必须返回`method`、`changed_pixels`和参数元数据。 -
不默认强制启用后处理。 -
如果方法名不支持，抛出`UNSUPPORTED_POSTPROCESS`。 -
B负责根据用户选择决定是否调用；A负责具体算法。

### 4.8 指标计算

``` python
calculate_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray
) -> MetricsResult
```

**负责人：A；B调用**

输出： - Dice、IoU、Precision、Recall。 - TP、FP、FN像素数。

约定： - 预测掩膜与GT掩膜必须同尺寸。 - 两者均使用0/1二值掩膜。 -
无GT时，B不得调用此函数，也不得显示虚构指标。 -
分母为0的特殊情况必须按固定规则处理，并在结果中说明；建议同时保留有效像素计数。 -
该函数不负责读取数据集或自动寻找GT文件。

### 4.9 可视化

``` python
visualize(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.4
) -> np.ndarray
```

**负责人：A实现；B展示**

输出： - RGB、uint8、`H×W×3`的叠加图。

约定： - 图像与掩膜尺寸必须一致。 - `alpha`范围为0到1。 -
颜色可由A在配置中固定，v1.0先采用单一醒目颜色表示前景。 -
可视化只用于显示，不修改原始图像或预测掩膜。

### 4.10 保存结果

``` python
save_result(
    output_dir: str,
    image_id: str,
    original_image: np.ndarray,
    mask: np.ndarray,
    overlay: np.ndarray,
    metadata: dict
) -> SaveResult
```

**负责人：A实现；B组织调用**

建议保存： - `masks/{image_id}_mask.png` -
`visualizations/{image_id}_overlay.png` -
`metadata/{image_id}_metadata.json`

约定： - 保存的Mask PNG建议用0/255灰度值，内存接口仍用0/1。 -
`metadata`必须可JSON序列化；不能直接把NumPy数组塞进JSON。 -
返回实际保存的完整路径。 -
不覆盖已有文件，除非调用方显式允许覆盖；v1.0默认生成唯一文件名或返回冲突错误。 -
保存失败抛出`SAVE_FAILED`或返回明确失败状态，不能静默忽略。

------------------------------------------------------------------------

## 5. 统一异常规范

接口异常统一使用：

``` python
class VisionError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        self.code = code
        self.message = message
        self.retryable = retryable
        super().__init__(message)
```

### 5.1 错误码

  ----------------------------------------------------------------------------------------------
  错误码                      含义                   建议处理方                是否可重试
  --------------------------- ---------------------- ------------------------- -----------------
  `FILE_NOT_FOUND`            文件不存在             B提示用户重新上传         否

  `UNSUPPORTED_FORMAT`        文件格式不支持         B提示支持格式             否

  `IMAGE_READ_FAILED`         图像解码失败           B提示换图                 否

  `INVALID_IMAGE`             图像数组格式不合法     B检查输入，A检查适配器    否

  `MODEL_NOT_INITIALIZED`     模型未初始化           B触发初始化或提示管理员   可

  `MODEL_LOAD_FAILED`         模型加载失败           A检查权重/依赖/设备       视情况

  `DEVICE_UNAVAILABLE`        指定设备不可用         B提示，A检查设备配置      视情况

  `INVALID_BBOX`              提示框格式错误或越界   B要求用户重画             否

  `INFERENCE_FAILED`          模型推理失败           A检查模型，B有限重试      可

  `INVALID_MASK`              掩膜格式/尺寸非法      B中止保存并提示           否

  `UNSUPPORTED_POSTPROCESS`   后处理方法不支持       B提示可选方法             否

  `METRIC_SHAPE_MISMATCH`     预测与GT尺寸不一致     B中止评价                 否

  `SAVE_FAILED`               文件保存失败           B提示检查路径/权限        可
  ----------------------------------------------------------------------------------------------

### 5.2 异常边界

-   A负责在视觉模块内捕获底层异常，并转换为`VisionError`。
-   B负责捕获`VisionError`，将错误码映射为用户可理解的提示。
-   B不得吞掉异常后伪造成功结果。
-   对不可恢复错误不自动无限重试。
-   日志中记录错误码和简短信息，不记录API密钥等敏感内容。

------------------------------------------------------------------------

## 6. B如何调用A的接口

### 6.1 初始化和单张图像分割

``` python
from vision.medsam_service import MedSAMVisionService
from interfaces import PreprocessConfig

vision = MedSAMVisionService()
model_info = vision.initialize(
    checkpoint_path="checkpoints/medsam.pth",
    device="cuda"
)

file_info = vision.check_file("data/demo.jpg")
if not file_info.valid:
    raise RuntimeError(file_info.message)

loaded = vision.load_image("data/demo.jpg")
pre = vision.preprocess_image(
    loaded.image,
    PreprocessConfig()
)

# 示例提示框：必须根据实际图像绘制/提供，不要使用示例坐标直接评测
bbox = (100, 80, 260, 220)

seg = vision.segment(pre.image, bbox)
inspection = vision.inspect_mask(
    seg.mask,
    expected_shape=pre.image.shape[:2]
)

overlay = vision.visualize(pre.image, seg.mask, alpha=0.4)

print("模型：", seg.model_name)
print("推理耗时(ms)：", seg.inference_time_ms)
print("掩膜面积占比：", inspection.area_ratio)
```

### 6.2 用户要求后处理

``` python
from interfaces import PostprocessConfig

post = vision.postprocess_mask(
    seg.mask,
    PostprocessConfig(
        method="remove_small_components",
        min_component_area=20
    )
)

final_mask = post.mask
final_overlay = vision.visualize(pre.image, final_mask)
```

### 6.3 有GT时计算指标

``` python
metrics = vision.calculate_metrics(
    pred_mask=final_mask,
    gt_mask=gt_mask
)

print(metrics.dice, metrics.iou)
```

**注意：**
`gt_mask`只能来自真实标注文件。普通用户上传一张没有标注的图片时，不执行此步骤。

### 6.4 保存结果

``` python
saved = vision.save_result(
    output_dir="outputs",
    image_id="demo_001",
    original_image=loaded.image,
    mask=final_mask,
    overlay=final_overlay,
    metadata={
        "task_id": "task_0001",
        "bbox_xyxy": list(bbox),
        "model": model_info.name,
        "checkpoint": model_info.checkpoint,
        "inference_time_ms": seg.inference_time_ms
    }
)

print(saved.files)
```

------------------------------------------------------------------------

## 7. B侧工具封装建议

B不要把NumPy图像数组和掩膜数组直接传给LLM。建议由B的工作流状态保存这些对象，LLM只接收可读的元数据和对象ID。

  -------------------------------------------------------------------------------------------------
  Agent工具名                   内部调用的A接口         LLM可见参数
  ----------------------------- ----------------------- -------------------------------------------
  `check_uploaded_image`        `check_file()`          `image_id`

  `preprocess_uploaded_image`   `load_image()` +        `image_id`、预处理配置
                                `preprocess_image()`    

  `run_lesion_segmentation`     `segment()`             `image_id`、`bbox_xyxy`

  `inspect_segmentation`        `inspect_mask()`        `task_id`

  `refine_segmentation`         `postprocess_mask()`    `task_id`、`method`、`min_component_area`

  `evaluate_segmentation`       `calculate_metrics()`   `task_id`、`gt_mask_id`

  `render_segmentation`         `visualize()`           `task_id`

  `export_segmentation`         `save_result()`         `task_id`、`output_dir`
  -------------------------------------------------------------------------------------------------

建议工作流状态至少保存：

``` python
state = {
    "task_id": "...",
    "image_id": "...",
    "image": None,           # NumPy数组，留在Python进程内
    "preprocessed_image": None,
    "bbox_xyxy": None,
    "pred_mask": None,
    "final_mask": None,
    "overlay": None,
    "model_info": None,
    "tool_history": [],
    "human_confirmation": "pending",
    "status": "pending"
}
```

------------------------------------------------------------------------

## 8. 双方开发顺序（建议按此执行）

### 阶段1：冻结接口（A+B共同，半天）

-   [ ] 双方阅读本文档。
-   [ ] 确认图像、掩膜和bbox格式。
-   [ ] 确认`interfaces.py`中的类、字段和方法签名。
-   [ ] 将接口文件提交到Git，打标签`interface-v1.0`。
-   [ ] 后续若需改接口，先提Issue或PR，不要直接单方面修改。

### 阶段2：B先用Mock开发（B主责）

-   [ ] B实现`MockVisionService`，其方法签名与`VisionService`一致。
-   [ ] Mock返回固定尺寸的假掩膜、假耗时和模拟元数据。
-   [ ] B先完成工具注册、任务执行器、状态管理和Gradio流程。
-   [ ] B验证工作流能从上传走到结果展示和保存入口。

**目的：** 不等待MedSAM部署完成，B可以先把智能体系统开发起来。

### 阶段3：A实现真实视觉服务（A主责）

-   [ ] A实现`MedSAMVisionService.initialize()`。
-   [ ] 实现`check_file()`、`load_image()`和`preprocess_image()`。
-   [ ] 实现`segment()`并保证输出掩膜与输入图像同尺寸。
-   [ ] 实现`inspect_mask()`和`postprocess_mask()`。
-   [ ] 实现`calculate_metrics()`、`visualize()`和`save_result()`。
-   [ ] A运行`tests/test_vision_service.py`并提交测试结果。

### 阶段4：真实接口替换和联调（A+B共同）

-   [ ] B将Mock实例替换为`MedSAMVisionService`实例。
-   [ ] 不修改B侧工具调用逻辑；如有差异，优先修复A的实现以满足接口。
-   [ ] 逐项验证输入、返回类型、尺寸、坐标和错误码。
-   [ ] 完成正常流程、异常流程和用户重新分割流程。
-   [ ] 记录联调结果，修复后发布`v0.5.0`或更高版本。

### 阶段5：冻结交付（A+B共同）

-   [ ] 固定模型权重和配置。
-   [ ] 固定数据划分和测试用例。
-   [ ] 运行完整测试。
-   [ ] 更新README和运行说明。
-   [ ] 发布稳定版本`v1.0.0`。

------------------------------------------------------------------------

## 9. 接口验收测试清单

### A侧视觉接口验收

  编号   测试         通过标准
  ------ ------------ -----------------------------------------------
  V01    模型初始化   正确返回`ModelInfo`；错误权重返回明确异常
  V02    文件检查     正常图像valid=True；不存在/损坏文件有明确错误
  V03    图像读取     输出RGB、uint8、H×W×3
  V04    预处理       输出符合图像规范；默认不改变宽高
  V05    分割推理     输出H×W、0/1掩膜；耗时为非负数
  V06    bbox校验     越界、反向、零面积框被拒绝
  V07    掩膜检查     正确识别空掩膜、尺寸不一致和非法值
  V08    后处理       支持方法按参数运行；输出仍为0/1
  V09    指标         在手工构造的小型掩膜上计算结果正确
  V10    可视化       输出RGB、uint8、H×W×3
  V11    保存         文件存在、路径可读、metadata可解析

### B侧智能体接口验收

  编号   测试       通过标准
  ------ ---------- --------------------------------------------
  A01    Mock替换   B可在不修改工作流的情况下切换Mock/真实服务
  A02    工具注册   每个工具名称、参数和返回格式符合约定
  A03    正常流程   上传→检查→预处理→分割→检查→展示→保存
  A04    参数错误   缺少bbox或bbox非法时给出可理解提示
  A05    空掩膜     触发告警和人工检查，不伪造成功评价
  A06    人工确认   pending/accepted/rejected状态正确变化
  A07    GT评价     只有存在GT时才调用指标接口
  A08    任务追溯   能根据task_id查到工具调用、参数和输出路径
  A09    异常处理   错误可见、有限重试、不无限循环
  A10    导出       用户能获取Mask、叠加图和任务元数据

------------------------------------------------------------------------

## 10. 接口变更规则

### 不允许单方面修改的内容

-   方法名和参数名。
-   参数顺序和类型。
-   返回对象字段名称及含义。
-   图像RGB/BGR约定。
-   掩膜0/1约定。
-   bbox坐标顺序和坐标空间。
-   异常类型和错误码语义。

### 允许A在内部自由调整的内容

只要外部接口不变，A可以自行调整： - MedSAM内部类和函数组织。 -
GPU推理实现和显存优化。 - 内部预处理实现。 - 连通域算法实现。 -
日志实现细节。

### 允许B在内部自由调整的内容

只要调用接口不变，B可以自行调整： - LLM供应商或本地模型。 -
提示词和任务规划策略。 - Gradio页面布局。 -
工具调用顺序（但必须符合依赖关系）。 - 任务历史和报告展示形式。

若确实需要新增字段或方法： 1. 在GitHub Issue说明原因、影响和兼容性。 2.
A、B共同确认。 3. 更新`interfaces.py`和本文件。 4. 增加或更新测试。 5.
修改版本号并合并PR。

------------------------------------------------------------------------

## 11. 双方第一次对接时必须确认的五件事

1.  A的真实视觉服务类最终命名为`MedSAMVisionService`还是其他名称。
2.  checkpoint实际路径、模型初始化参数和设备策略。
3.  Gradio上传图像由B传文件路径，还是由B先转成NumPy数组。
4.  B侧任务状态由谁维护、如何通过`image_id/task_id`索引图像和掩膜。
5.  输出目录由B传入，还是在A的配置文件中统一指定。

建议默认选择：**B负责任务状态和用户会话；A负责纯视觉计算及文件读写；B把`task_id`、提示框和保存目录传给A。**

------------------------------------------------------------------------

## 12. 最终责任边界（一句话版）

-   **A交付：**
    一个可初始化、可检查图像、可预处理、可按bbox分割、可检查/后处理掩膜、可计算指标、可生成叠加图、可保存结果的`MedSAMVisionService`。
-   **B交付：**
    一个能调用上述服务、理解任务、编排工作流、处理异常、请求人工确认、展示结果并导出任务记录的Agent应用。
-   **共同交付：**
    一份冻结的`interfaces.py`、接口测试、联调记录和可运行的项目版本。

> 只要A实现的类符合`VisionService`接口，B就不需要知道A内部如何调用MedSAM；只要B遵守本文件的数据规范，A也不需要关心LLM和Gradio内部如何工作。
