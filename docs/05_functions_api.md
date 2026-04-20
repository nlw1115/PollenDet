# 关键函数与调用关系

## 1. Python 侧

### 1.1 `scripts/common.py`

- `project_paths()`：返回项目根目录、统一输出目录和旧目录兼容路径
- `output_bundle(...)`：构建 `artifacts/outputs/<run_name>/...` 目录对象
- `output_bundle_for_path(...)`：根据权重或已有产物回推所属 bundle
- `find_latest_best_pt(...)`：查找最新权重，优先新目录，兼容旧目录
- `find_latest_model_info(...)` / `find_latest_onnx_fp16(...)` / `find_latest_openvino_xml(...)`：查找最新导出产物
- `save_json(...)`：统一 JSON 写出，自动处理 numpy/Path 等对象

### 1.2 `scripts/train_yolo26.py`

- `TRAIN_CONFIG`：训练脚本顶部集中配置块，参数说明写在每一行中文尾注释中
- `resolve_defaults(config, runtime_device)`：按模式和设备生成默认训练参数
- 主流程：
  - 选择模型
  - 生成输出 bundle
  - `YOLO(...).train(...)`
  - 写出 `train/run_meta.json`

### 1.3 `scripts/eval_model.py`

- `EVAL_CONFIG`：评估脚本顶部集中配置块，参数说明写在每一行中文尾注释中
- 支持显式写死 `weights` 或自动查找最新 `best.pt`
- 主流程：
  - 定位所属 bundle
  - `model.val(...)`
  - 写出 `eval/eval_meta.json`

### 1.4 `scripts/export_models_fp16.py`

- `EXPORT_CONFIG`：导出脚本顶部集中配置块，参数说明写在每一行中文尾注释中
- `resolve_weights(...)`：确定导出权重来源
- `export_onnx_fp16_from_cpu(...)`：CPU 直导 FP16，失败则转 FP32 -> FP16
- `export_onnx_fp16_from_cuda(...)`：CUDA 直导 FP16
- `export_openvino_fp16_from_onnx(...)`：ONNX -> OpenVINO FP16
- 写出：
  - `export/model_fp16.onnx`
  - `export/openvino/model.xml`
  - `export/openvino/model.bin`
  - `export/export_meta.json`
  - `export/model_info.json`

### 1.5 `scripts/benchmark_infer.py`

- `BENCHMARK_CONFIG`：测速脚本顶部集中配置块，参数说明写在每一行中文尾注释中
- `build_onnx_runner(...)`：构建 ONNXRuntime 前向函数
- `build_openvino_runner(...)`：构建 OpenVINO 前向函数
- `benchmark_runner(...)`：预热 + 多次计时统计
- 默认读取最新 `model_info.json`，并将结果写入 `benchmark/`

## 2. C# 侧（WinForms）

### 2.1 配置层

- `Core/AppConfig.cs`
  - `GetDefaultModelInfoPath()`：优先读取最新 `artifacts/outputs/**/export/model_info.json`
  - `GetDefaultModelPath(...)`：优先从 `model_info.json` 解析路径，否则回退搜索最新导出模型
- `Core/YoloAnnotationLoader.cs`
  - `LoadForImage(...)`：读取当前图片对应的 YOLO 标注 txt，并转换为像素级真实框

### 2.2 UI 层

- `UI/MainForm.cs`
  - 选择模型/元信息
  - 选择图片或目录
  - 加载模型并预热
  - 推理当前图像或按列表轮询
  - 管理显示样式开关、粗细/字号滑块与颜色选择
  - 支持叠加显示当前图片的 YOLO 真值标注
  - `RefreshInferencePreview()`：不重新推理，仅按当前样式刷新结果图
  - 启动时恢复本地保存的界面状态，关闭时写回输入、样式、窗口与分栏信息
- `UI/MainForm.Designer.cs`
  - `InitializeComponent()`：创建控件、装配布局、组织左右分栏与结果预览区
  - 保持传统 WinForms `Form + Designer` 拆分结构，便于 VS 识别窗体文件
  - `SplitContainer` 为窗体字段，可记住左右分栏与上下分栏拖拽位置
- `UI/ZoomableImageViewer.cs`
  - `SetImage(...)`：设置预览图并支持适应窗口
  - `ResetView()`：恢复适应窗口视图
  - 鼠标滚轮缩放、左键拖拽平移、双击复位

### 2.3 服务层

- `Services/InferenceService.cs`
  - `LoadModelAsync(AppConfig)`：释放旧模型并加载新模型
  - `PredictAsync(imagePath, conf, nms)`：串行执行推理
  - `Dispose()`：统一释放资源

### 2.4 引擎层

- `Engine/OnnxDetector.cs`
- `Engine/OpenVinoDetector.cs`

统一接口：

- `Warmup()`
- `Predict(string imagePath, float confThreshold, float nmsThreshold)`

### 2.5 结果展示层

- `Vis/DetectionRenderOptions.cs`
  - `ShowBoxes` / `ShowLabels` / `ShowScores` / `ShowAnnotations`：控制展示项
  - `BoxColor` / `LabelColor` / `ScoreColor` / `AnnotationColor`：控制结果元素颜色
  - `BoxThicknessScalePercent` / `LabelFontScalePercent` / `ScoreFontScalePercent`：控制目标框粗细与文本字号
- `Vis/ResultRenderer.cs`
  - `DrawDetections(...)`：根据 `DetectionRenderOptions` 绘制目标框、纯文字标签/分数，并可叠加真值标注
  - `DrawGroundTruths(...)`：单独绘制 YOLO 真值框和 `GT:` 标签
  - `ToBitmap(...)`：将 OpenCV `Mat` 转为 WinForms 可显示的 `Bitmap`
