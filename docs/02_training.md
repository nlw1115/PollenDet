# 训练与评估说明

## 1. 训练脚本

- 文件：`scripts/train_yolo26.py`
- 默认模型：`yolo26n.pt`
- 默认数据集：
  `D:\花粉相关\00-datasets_roboflow-pollen-obj_det\0-Pollen study.v2i.yolo26\data.yaml`

## 2. 常用命令

```powershell
python scripts/train_yolo26.py
```

## 3. 配置方式

训练脚本不再依赖命令行参数，直接编辑文件顶部的 `TRAIN_CONFIG`。
参数含义、常用可选值、默认值都写在每一行配置后面的中文注释里，打开脚本即可直接修改。

推荐方式：

1. 打开 `scripts/train_yolo26.py`
2. 修改 `TRAIN_CONFIG`
3. 直接运行 `python scripts/train_yolo26.py`

## 4. 训练输出

训练结果统一写入：

```text
artifacts/outputs/<run_name>/train/
```

其中常用文件：

- 权重：`weights/best.pt`、`weights/last.pt`
- 元数据：`run_meta.json`
- 训练曲线和可视化图：`results.png`、`confusion_matrix.png` 等

## 5. 评估脚本

- 文件：`scripts/eval_model.py`
- 作用：对指定权重或最新权重执行独立 `val`

```powershell
python scripts/eval_model.py
```

评估脚本直接编辑顶部的 `EVAL_CONFIG`。
参数含义和常用可选值同样写在每一行配置后面的中文注释里。

## 6. 评估输出

如果权重来自某个训练 bundle，评估结果会自动写回同一目录：

```text
artifacts/outputs/<run_name>/eval/
```

常用文件：

- `eval_meta.json`：评估摘要、速度、mAP 等序列化结果
- Ultralytics 评估产物：曲线图、混淆矩阵等

## 7. 兼容说明

- 若未找到新目录下的权重，脚本仍会回退搜索旧的 `artifacts/runs/**/weights/best.pt`
- 当使用旧目录里的权重做评估时，新的评估结果会写入：
  `artifacts/outputs/<legacy_run_name>/eval/`
