# 导出说明（ONNX FP16 + OpenVINO FP16）

脚本：`scripts/export_models_fp16.py`

## 1. 权重选择优先级

1. `EXPORT_CONFIG.weights` 指定路径
2. 自动查找最新训练权重：
   - 先查 `artifacts/outputs/**/train/weights/best.pt`
   - 再兼容旧目录 `artifacts/runs/**/weights/best.pt`
3. 若没有训练产物，则使用 `EXPORT_CONFIG.pretrained`（默认 `yolo26n.pt`）

## 2. 导出策略

- CUDA：
  - 直接 `half=True` 导出 ONNX FP16
- CPU：
  - 先尝试直接导出 ONNX FP16
  - 若失败，则退回 `FP32 ONNX -> FP16` 转换
- OpenVINO：
  - 由 ONNX 转换得到 IR
  - 保存阶段使用 `compress_to_fp16=True`

## 3. 常用命令

```powershell
python scripts/export_models_fp16.py
```

导出脚本直接编辑顶部的 `EXPORT_CONFIG`。
每一行配置后面都带有中文注释，说明参数含义和常用可选值。

## 4. 导出输出

如果输入权重来自某个训练 bundle，导出结果会写回同一目录：

```text
artifacts/outputs/<run_name>/export/
```

固定文件名如下：

- ONNX FP16：`model_fp16.onnx`
- OpenVINO FP16：`openvino/model.xml`、`openvino/model.bin`
- 导出元数据：`export_meta.json`
- 部署元信息：`model_info.json`

`model_info.json` 记录：

- 输入尺寸
- 输入/输出张量名
- 类别名
- ONNX / OpenVINO 文件路径
- 关联权重路径

## 5. 外部权重与预训练模型

- 如果 `EXPORT_CONFIG.weights` 指向 bundle 外部文件，脚本会自动创建一个新的输出目录
- 如果直接使用 `EXPORT_CONFIG.pretrained` 导出，输出目录形如：
  `artifacts/outputs/export_<model_name>_<timestamp>/export/`

## 6. 兼容性注意事项

- `openvino.tools.ovc.convert_model()` 在 2026.x 中不再接收 `compress_to_fp16`
- 因此当前实现是在 `save_model(...)` 阶段压缩为 FP16
