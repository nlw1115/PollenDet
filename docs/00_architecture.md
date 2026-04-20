# 项目整体架构

## 1. 目标

- 任务：花粉目标检测（`Fertile` / `Sterile`）
- 训练：CPU 优先，CUDA 兼容
- 导出：ONNX FP16 + OpenVINO FP16
- 评估与测速：支持训练后独立执行
- 部署：提供 Python 基准和 C# WinForms Demo

## 2. 分层结构

### 2.1 训练与模型产物层（Python）

- `scripts/train_yolo26.py`：训练 YOLO26
- `scripts/eval_model.py`：对指定或最新权重执行 `val`
- `scripts/export_models_fp16.py`：导出 ONNX/OpenVINO FP16
- `scripts/benchmark_infer.py`：ONNXRuntime vs OpenVINO CPU 前向测速

说明：

- 这 4 个脚本都采用“文件顶部配置块”管理参数
- 参数说明统一写在配置项同一行的中文尾注释中
- 默认使用方式是先改脚本内配置，再直接执行脚本

### 2.2 统一输出层（`artifacts/outputs/<run_name>/`）

每一次训练或导出会聚合到同一个输出 bundle：

```text
artifacts/outputs/<run_name>/
  train/
  eval/
  export/
  benchmark/
```

含义：

- `train/`：训练原始输出，含 `weights/best.pt`、曲线图、`run_meta.json`
- `eval/`：评估输出，含 `eval_meta.json`
- `export/`：部署模型与元信息，含：
  - `model_fp16.onnx`
  - `openvino/model.xml`
  - `openvino/model.bin`
  - `model_info.json`
  - `export_meta.json`
- `benchmark/`：测速结果，含 `benchmark.json`、`benchmark.csv`

`model_info.json` 是部署侧单一真值来源，记录：

- 输入尺寸（`input_width/input_height`）
- 输入/输出张量名
- 类别名
- 当前导出模型路径（ONNX/OpenVINO）
- 关联权重路径

### 2.3 C# 部署层（WinForms GUI）

- `Core/YoloAnnotationLoader.cs`：解析 YOLO 标注 txt，并转换为真实框
- `UI/MainForm.cs`：运行逻辑、事件绑定、界面状态持久化与状态管理
- `UI/MainForm.Designer.cs`：传统 WinForms `InitializeComponent()`、控件声明与布局装配，左右分栏可记录上次拖拽尺寸
- `UI/ZoomableImageViewer.cs`：预览图缩放、平移、复位
- `Services/InferenceService.cs`：模型加载、释放、推理串行化
- `Engine/OnnxDetector.cs`、`Engine/OpenVinoDetector.cs`：双引擎实现
- `Core/ImagePreprocessor.cs`、`Core/Postprocess.cs`：预处理与后处理
- `Vis/DetectionRenderOptions.cs`：目标框、标签、分数显示配置
- `Vis/ResultRenderer.cs`：结果绘制与界面展示

当前 GUI 的结果展示层支持：

- 预览图滚轮缩放、左键拖拽平移、双击复位
- 目标框、标签、分数三类元素独立开关
- 可按当前图片自动读取 YOLO 真值标注并叠加显示
- 目标框粗细、标签字号、分数字号分别通过滑块调节
- 目标框、标签、分数分别配置颜色，并即时刷新当前结果
- 自动恢复上次关闭前的输入路径、勾选状态、样式参数、窗口尺寸与分栏布局
- 标签和分数在结果图中以纯文字绘制，不带填充底色和外边框

## 3. 核心数据流

1. `train_yolo26.py` 生成 `artifacts/outputs/<run_name>/train/weights/best.pt`
2. `eval_model.py` 将评估结果写入同一 bundle 的 `eval/`
3. `export_models_fp16.py` 将导出模型写入同一 bundle 的 `export/`
4. `benchmark_infer.py` 默认读取最新 `model_info.json`，并把测速结果写回对应 bundle 的 `benchmark/`
5. C# GUI 默认优先读取最新 `artifacts/outputs/**/export/model_info.json`

## 4. 兼容策略

- 新脚本优先使用 `artifacts/outputs/`
- 读取“最新权重/模型”时，仍兼容旧目录：
  - `artifacts/runs`
  - `artifacts/models`
  - `artifacts/benchmarks`
- 这些旧目录视为历史遗留，不再作为新的主输出位置
