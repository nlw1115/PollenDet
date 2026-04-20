from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

from common import (
    DEFAULT_DATASET_YAML,
    ensure_bundle_dirs,
    ensure_dirs,
    env_snapshot,
    find_latest_best_pt,
    normalize_weights_name,
    output_bundle_for_path,
    project_paths,
    resolve_device_arg,
    save_json,
)


@dataclass(frozen=True)
class EvalConfig:
    weights: str | None = None
    dataset_yaml: str = DEFAULT_DATASET_YAML
    device: str = "auto"
    imgsz: int = 640
    batch: int = 8

EVAL_CONFIG = EvalConfig(
    weights=None,  # 权重路径；None 表示自动选择最新 best.pt
    dataset_yaml=DEFAULT_DATASET_YAML,  # 数据集 data.yaml 路径
    device="auto",  # 可选："auto" / "cpu" / "cuda"
    imgsz=640,  # 验证输入尺寸；常用 640
    batch=8,  # 验证批大小；CPU 常用 4/8，CUDA 可尝试 16/32
)


def main(config: EvalConfig = EVAL_CONFIG) -> None:
    paths = project_paths()
    ensure_dirs(paths)
    runtime_device = resolve_device_arg(config.device)
    data_yaml = Path(config.dataset_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {data_yaml}")

    if config.weights:
        weights = Path(config.weights)
        if not weights.exists():
            raise FileNotFoundError(f"Weights not found: {weights}")
    else:
        weights = find_latest_best_pt(paths)
        if not weights:
            raise FileNotFoundError("No best.pt found under artifacts/outputs or legacy artifacts/runs")

    bundle = output_bundle_for_path(
        paths,
        weights,
        purpose="eval",
        fallback_name=normalize_weights_name(weights),
    )
    ensure_bundle_dirs(bundle)

    print(f"[INFO] Eval device: {runtime_device}")
    print(f"[INFO] Weights: {weights}")
    print(f"[INFO] Data: {data_yaml}")
    print(f"[INFO] Output bundle: {bundle.root}")
    print(f"[INFO] Eval dir: {bundle.eval}")

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        device=runtime_device,
        imgsz=config.imgsz,
        batch=config.batch,
        split="val",
        project=str(bundle.root),
        name="eval",
        exist_ok=True,
        verbose=True,
    )
    eval_dir = Path(getattr(metrics, "save_dir", bundle.eval))
    eval_meta = {
        "script": "eval_model.py",
        "bundle_dir": str(bundle.root),
        "eval_dir": str(eval_dir),
        "weights": str(weights),
        "dataset_yaml": str(data_yaml),
        "device": config.device,
        "runtime_device": runtime_device,
        "params": {
            "imgsz": config.imgsz,
            "batch": config.batch,
            "split": "val",
        },
        "results": getattr(metrics, "results_dict", None),
        "maps": getattr(metrics, "maps", None),
        "fitness": getattr(metrics, "fitness", None),
        "speed": getattr(metrics, "speed", None),
        "env": env_snapshot(),
    }
    save_json(eval_dir / "eval_meta.json", eval_meta)
    print(f"[INFO] Eval summary: {getattr(metrics, 'results_dict', {})}")
    print(f"[INFO] Eval metadata saved: {eval_dir / 'eval_meta.json'}")


if __name__ == "__main__":
    main()
