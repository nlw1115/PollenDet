# Changelog

## 2026-04-20

### C# Demo 会话状态记忆

- 新增 `UI/MainFormState.cs`，将界面状态序列化到 `%LocalAppData%/PollenInferenceDemo/ui_state.json`
- 重新打开 Demo 时会尽量恢复上次的模型路径、图片/目录路径、勾选项、阈值、样式滑块、颜色、窗口大小与分栏位置
- 图片列表列宽也会跟随会话一起恢复，便于保持上次排版
- `MainForm.Designer.cs` 中的左右 / 上下 `SplitContainer` 调整为窗体字段，支持持久化拖拽后的布局
- 同步更新 `README.md`、`docs/00_architecture.md`、`docs/05_functions_api.md`、`deploy/csharp/PollenInferenceDemo/README.md`

### C# Demo 显示样式细化

- “显示样式”面板每一行新增滑块：
  - 目标框行控制框粗细
  - 标签行控制标签字号
  - 分数行控制分数字号
- 右侧结果预览中的标签和分数改为纯文字绘制，不再绘制填充底色和外边框
- `DetectionRenderOptions` 新增粗细 / 字号缩放配置
- 调整滑块时会即时刷新当前结果图，不触发重新推理
- 同步更新 `README.md`、`docs/00_architecture.md`、`docs/05_functions_api.md`、`deploy/csharp/PollenInferenceDemo/README.md`

### C# Demo 窗体结构重构

- `MainForm` 拆分为传统的 `MainForm.cs` + `MainForm.Designer.cs`
- `MainForm.Designer.cs` 负责控件声明与 `InitializeComponent()` 布局装配
- `MainForm.cs` 保留运行逻辑、事件绑定、状态更新与推理流程
- `PollenInferenceDemo.csproj` 增加 `Form` / `DependentUpon` 元数据，便于 VS 识别窗体结构

### C# Demo 真值标注显示

- 新增“显示标注（真值）”勾选框
- 若当前图片存在对应的 YOLO 标注 txt，则可在预览中叠加显示真实框和 `GT:` 标签
- 新增 `YoloAnnotationLoader`，兼容同目录同名 txt 与 `images/` -> `labels/` 常见映射
- 推理前的原图预览和推理后的结果预览都支持真值叠加

## 2026-04-18

### Python 脚本配置方式调整

- `train_yolo26.py`、`eval_model.py`、`export_models_fp16.py`、`benchmark_infer.py`
  改为“脚本顶部配置块”模式
- 默认使用方式从命令行传参改为：
  - 先修改脚本内 `*_CONFIG`
  - 再直接运行 `python scripts/<name>.py`
- 参数说明统一收敛到配置项同一行的中文注释中
- 同步更新 README 和相关文档，去掉以命令行参数为主的说明

### 输出目录统一

- 将训练、评估、导出、测速产物统一到：
  `artifacts/outputs/<run_name>/train|eval|export|benchmark`
- `train_yolo26.py` 不再把主输出写到 `artifacts/runs`
- `eval_model.py` 现在会把评估结果序列化为 `eval/eval_meta.json`
- `export_models_fp16.py` 现在使用固定输出文件名：
  - `export/model_fp16.onnx`
  - `export/openvino/model.xml`
  - `export/openvino/model.bin`
  - `export/export_meta.json`
  - `export/model_info.json`
- `benchmark_infer.py` 默认优先读取最新 `model_info.json`，并把结果写到对应 bundle 的 `benchmark/`

### C# Demo 默认路径更新

- `PollenInferenceDemo` 默认优先读取最新 `artifacts/outputs/**/export/model_info.json`
- 若元信息存在，则自动解析 ONNX / OpenVINO 模型路径
- 仍保留旧目录 `artifacts/models/...` 的回退兼容

### C# Demo 预览交互增强

- 结果预览区新增滚轮缩放、左键拖拽平移、双击复位与“复位视图”按钮
- 新增“显示样式”面板，可分别控制目标框、标签、分数是否展示
- 目标框、标签、分数支持分别设置颜色，修改后即时刷新当前结果
- `ResultRenderer` 新增 `DetectionRenderOptions` 配置，统一管理显示项与颜色
- `MainForm` 在自动轮询过程中继续复用同一推理入口，避免样式逻辑分叉

### 文档同步

- 更新 `README.md`
- 更新 `docs/00_architecture.md`
- 更新 `docs/02_training.md`
- 更新 `docs/03_export_onnx_openvino.md`
- 更新 `docs/04_benchmark.md`
- 更新 `docs/05_functions_api.md`
- 更新 `deploy/csharp/PollenInferenceDemo/README.md`

## 2026-04-17

- 初始化训练、评估、导出、测速脚本
- 默认检测模型固定为 `yolo26n.pt`，并加入候选兜底策略
- 完成 ONNX FP16 + OpenVINO FP16 导出链路
- 完成 CPU 环境下 1 epoch 全流程联调
