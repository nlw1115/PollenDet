# YOLO26 版本清单与选型依据

## 版本族

- detect: `yolo26n.pt` / `yolo26s.pt` / `yolo26m.pt` / `yolo26l.pt` / `yolo26x.pt`
- seg: `yolo26n-seg.pt` / `yolo26s-seg.pt` / `yolo26m-seg.pt` / `yolo26l-seg.pt` / `yolo26x-seg.pt`
- cls: `yolo26n-cls.pt` / `yolo26s-cls.pt` / `yolo26m-cls.pt` / `yolo26l-cls.pt` / `yolo26x-cls.pt`
- pose: `yolo26n-pose.pt` / `yolo26s-pose.pt` / `yolo26m-pose.pt` / `yolo26l-pose.pt` / `yolo26x-pose.pt`
- obb: `yolo26n-obb.pt` / `yolo26s-obb.pt` / `yolo26m-obb.pt` / `yolo26l-obb.pt` / `yolo26x-obb.pt`

## 选型结论

- 当前任务是目标检测（detect），默认模型固定 `yolo26n.pt`。
- 选择依据：
  - CPU 训练成本低
  - CPU 推理延迟低
  - 适合作为首版基线

## 兜底策略

- 若 `yolo26n.pt` 在当前环境不可用，按顺序尝试：
  1. `yolo11n.pt`
  2. `yolov8n.pt`
- 脚本会输出可读日志，记录实际采用模型。

