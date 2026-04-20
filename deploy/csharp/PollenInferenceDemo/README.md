# C# 可视化推理 Demo（WinForms）

本 Demo 提供 Windows 桌面推理界面，当前支持：

- ONNXRuntime / OpenVINO 双引擎切换
- 单图选择 + 目录递归读取
- 模型加载阶段预热
- 置信度阈值、NMS 阈值运行时调节
- 结果预览支持滚轮缩放、左键拖拽平移、双击复位
- 可分别控制目标框、标签、分数的显示开关
- 可勾选“显示标注（真值）”，自动读取当前图片对应的 YOLO 标注文件并叠加显示
- 目标框粗细、标签字号、分数字号支持单独滑块调节
- 目标框 / 标签 / 分数支持分别设置颜色，修改后即时刷新当前结果
- 自动记忆上次关闭前的界面状态，包括文本框内容、勾选项、滑块值、窗口大小和分栏位置
- 标签与分数以纯文字绘制，无填充底色、无外边框
- 检测结果表格展示

## 目录结构

- `Core/`：配置、数据结构、预处理、后处理
- `Core/YoloAnnotationLoader.cs`：读取 YOLO 标注 txt 并转换为真实框
- `Engine/`：ONNX/OpenVINO 推理实现
- `Services/InferenceService.cs`：模型生命周期与推理服务层
- `UI/MainForm.cs`：WinForms 主界面逻辑与交互编排
- `UI/MainForm.Designer.cs`：窗体控件声明、`InitializeComponent()` 与布局结构
- `UI/ZoomableImageViewer.cs`：图片缩放、平移、复位预览控件
- `Vis/DetectionRenderOptions.cs`：结果显示项与颜色配置
- `Vis/ResultRenderer.cs`：结果绘制
- `assets/classes.txt`：类别名称

## 依赖

- .NET SDK 10（Windows）
- NuGet：
  - `Microsoft.ML.OnnxRuntime`
  - `OpenCvSharp4`
  - `OpenCvSharp4.runtime.win`
  - `OpenVINO.CSharp.API`
  - `OpenVINO.runtime.win`

## 构建

```powershell
dotnet build -c Release deploy/csharp/PollenInferenceDemo/PollenInferenceDemo.csproj
```

## 运行

```powershell
dotnet run -c Release --project deploy/csharp/PollenInferenceDemo/PollenInferenceDemo.csproj
```

## 界面工作流

1. 选择推理引擎（`Onnx` 或 `OpenVino`）
2. 选择模型文件
3. 选择 `model_info.json`（可选，推荐）
4. 设置预热次数并点击“加载模型并预热”
5. 选择“单图”或“目录”
6. 调整置信度和 NMS 阈值
7. 在“显示样式”中勾选是否展示目标框、标签、分数或标注（真值），并分别调整粗细或字号与颜色
8. 点击“推理当前”或开启列表轮询
9. 在右侧查看结果图和检测表格

## 预览交互

- 滚轮：以鼠标位置为中心缩放
- 左键拖拽：平移查看局部细节
- 双击左键：恢复适应窗口
- “复位视图”按钮：手动恢复适应窗口
- 修改显示样式时，不会重新推理模型，只会刷新当前结果显示
- 标签和分数在结果图中显示为纯文字，不再绘制底色和边框
- 若图片存在对应的 YOLO 标注 txt，则可叠加显示真值框和 `GT:` 标签

## 默认模型查找

GUI 默认会优先查找最新导出产物：

- `artifacts/outputs/**/export/model_info.json`
- 若存在 `model_info.json`，则优先从中解析 ONNX / OpenVINO 模型路径
- 若找不到新目录，再回退旧目录 `artifacts/models/...`

## 关键说明

- 预热在模型加载阶段执行，不在首张业务图上进行
- 预热输入尺寸优先读取 `artifacts/outputs/**/export/model_info.json` 中的 `input_width/input_height`
- 当前 Demo 以界面查看为主，默认不自动保存图片和 JSON
- Demo 会自动将界面状态写入 `%LocalAppData%/PollenInferenceDemo/ui_state.json`，下次启动时尽量恢复上次的输入、样式和布局
- 真值标注默认按 YOLO 检测格式读取，优先匹配同名 `.txt`，并兼容 `images/` 到 `labels/` 的常见目录映射

## 常见问题

- 构建时出现 `NU1701`（OpenVINO 包兼容性警告）：
  - 当前本机可正常运行
  - 属于已知警告，后续可再评估包版本组合
