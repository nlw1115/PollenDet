# Pollen YOLO26 Project

本项目用于花粉目标检测，基于 Ultralytics YOLO26，当前覆盖：

- 训练：CPU 优先，CUDA 兼容
- 评估：独立 `val` 评估，评估结果落盘
- 导出：ONNX FP16 + OpenVINO FP16
- 测速：ONNXRuntime vs OpenVINO Runtime
- 部署：C# WinForms 可视化推理 Demo

## 快速开始

1. 创建环境（CPU）

```powershell
conda env create -f environments/conda.cpu.yml
conda activate pollen-yolo26-cpu
```

2. 训练

```powershell
python scripts/train_yolo26.py
```

3. 导出模型

```powershell
python scripts/export_models_fp16.py
```

4. 评估

```powershell
python scripts/eval_model.py
```

5. 速度对比

```powershell
python scripts/benchmark_infer.py
```

## 参数配置方式

这几个 Python 脚本现在都采用“代码内写死配置”的方式：

- `scripts/train_yolo26.py`：编辑 `TRAIN_CONFIG`
- `scripts/eval_model.py`：编辑 `EVAL_CONFIG`
- `scripts/export_models_fp16.py`：编辑 `EXPORT_CONFIG`
- `scripts/benchmark_infer.py`：编辑 `BENCHMARK_CONFIG`

参数含义、常用可选值与推荐写法，直接查看各脚本配置块中每一行后面的中文注释。

推荐流程：

1. 打开对应脚本
2. 修改文件顶部配置块
3. 直接运行 `python scripts/<script>.py`

## 统一输出目录

现在所有训练、评估、导出、测速结果都统一写入：

```text
artifacts/outputs/<run_name>/
  train/
  eval/
  export/
  benchmark/
```

其中：

- `train/`：YOLO 训练原始输出，含 `weights/best.pt`
- `eval/`：评估产物，含 `eval_meta.json`
- `export/`：导出模型与元信息，含 `model_fp16.onnx`、`openvino/model.xml`、`model_info.json`
- `benchmark/`：测速结果，含 `benchmark.json`、`benchmark.csv`

说明：

- `export_models_fp16.py` 和 `eval_model.py` 会优先复用已有训练对应的 `<run_name>`
- 如果直接用外部权重或预训练模型，会自动创建一个新的输出 bundle
- `artifacts/runs`、`artifacts/models`、`artifacts/benchmarks` 现在仅作为历史遗留目录兼容读取，不再是主输出位置

## 项目结构

- `scripts/`：训练、评估、导出、测速脚本
- `docs/`：架构、环境、流程与接口文档
- `environments/`：conda 环境定义
- `deploy/csharp/PollenInferenceDemo/`：C# 可视化推理 Demo
- `artifacts/outputs/`：统一输出目录

## C# 推理 Demo

见：

- `deploy/csharp/PollenInferenceDemo/README.md`

当前 Demo 额外支持：

- 结果预览支持滚轮缩放、左键拖拽平移、双击或按钮复位
- 可独立控制目标框、标签、分数是否展示
- 可勾选显示当前图片的 YOLO 真值标注（如有）
- 可分别通过滑块控制目标框粗细、标签字号、分数字号
- 可分别设置目标框、标签、分数颜色
- 会自动记忆上次关闭前的界面状态，包括输入框、勾选项、样式参数、窗口尺寸与分栏位置
- 标签和分数在结果图中以纯文字显示，不带填充底色和外边框
- 默认仍优先读取 `artifacts/outputs/**/export/model_info.json`
