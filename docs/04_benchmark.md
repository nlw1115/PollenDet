# 推理测速说明

脚本：`scripts/benchmark_infer.py`

## 1. 目标

- 对比 ONNXRuntime 与 OpenVINO Runtime 的 CPU 前向耗时
- 口径为单图循环、预热后计时、仅统计前向推理

## 2. 默认行为

- 默认优先读取最新 `model_info.json`
- 若 `BENCHMARK_CONFIG.model_info` 为空，会按以下顺序找模型：
  1. 新目录 `artifacts/outputs/**/export/model_info.json`
  2. 旧目录 `artifacts/models/model_info.json`
  3. 若仍找不到，再分别回退搜索最新 ONNX / OpenVINO 模型
- 默认图片取数据集 `test/images` 下第一张

## 3. 命令

```powershell
python scripts/benchmark_infer.py
```

测速脚本直接编辑顶部的 `BENCHMARK_CONFIG`。
参数含义和常用可选值直接写在配置项同一行的中文注释里。

## 4. 输出

测速结果写入对应 bundle：

```text
artifacts/outputs/<run_name>/benchmark/
```

文件：

- `benchmark.json`
- `benchmark.csv`

## 5. 注意事项

- OpenVINO 兼容导入顺序：
  - 先尝试 `from openvino import Core`
  - 失败后回退 `from openvino.runtime import Core`
- Windows 中文路径图片读取使用 `np.fromfile + cv2.imdecode`
- 如果 ONNX 和 OpenVINO 输入来源不属于同一 bundle，脚本会直接报错，避免测速对象串线
