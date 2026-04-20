# 环境与依赖

## CPU 环境

```powershell
conda env create -f environments/conda.cpu.yml
conda activate pollen-yolo26-cpu
```

## CUDA 环境

```powershell
conda env create -f environments/conda.cuda.yml
conda activate pollen-yolo26-cuda
```

## 自检命令

```powershell
python -c "import ultralytics, torch, onnxruntime, openvino; print('ok')"
python -c "import torch; print(torch.cuda.is_available())"
```

## 版本兼容注意事项

- 项目固定 Python 3.10，避免 Python 3.13 生态兼容风险。
- `openvino 2026.x` 建议使用 `from openvino import Core`。
- `conda run` 在部分 GBK 控制台下可能出现编码报错，建议直接调用环境 Python：
  `C:\Users\liwei_niu\AppData\Local\miniforge3\envs\pollen-yolo26-cpu\python.exe`

