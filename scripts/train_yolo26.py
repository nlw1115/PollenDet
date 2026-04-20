from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

from common import (
    DEFAULT_DATASET_YAML,
    DEFAULT_MODEL_CANDIDATES,
    ensure_bundle_dirs,
    ensure_dirs,
    env_snapshot,
    output_bundle,
    pick_model_name,
    project_paths,
    resolve_device_arg,
    save_json,
    ts,
)


@dataclass(frozen=True)
class TrainConfig:
    mode: str = "smoke"
    device: str = "auto"
    dataset_yaml: str = DEFAULT_DATASET_YAML
    model: str = "yolo26n.pt"
    epochs: int | None = None
    imgsz: int = 640
    batch: int | None = None
    workers: int | None = None
    run_name: str | None = None
    patience: int = 50
    seed: int = 42
TRAIN_CONFIG = TrainConfig(
    mode="smoke",  # 可选："smoke" / "full"
    device="auto",  # 可选："auto" / "cpu" / "cuda"
    dataset_yaml=DEFAULT_DATASET_YAML,  # 数据集 data.yaml 路径
    model="yolo26n.pt",  # 常用：yolo26n.pt、yolo26s.pt
    epochs=10,  # 训练轮数；smoke 常用 1/10，full 常用 100/150
    imgsz=640,  # 输入尺寸；常用 640，也可改 512/960
    batch=8,  # 批大小；CPU 常用 4/8，CUDA 可尝试 16/32
    workers=0,  # DataLoader 线程数；Windows 常用 0，CUDA 可尝试 2/4
    run_name=None,  # 输出目录名；例如 "detect_yolo26n_full_v1"，None 表示自动生成
    patience=50,  # 早停轮数；常用 20/50
    seed=42,  # 随机种子；常用 42
)


def resolve_defaults(config: TrainConfig, runtime_device: str) -> dict:
    if config.mode == "smoke":
        epochs = config.epochs if config.epochs is not None else 10
    else:
        epochs = config.epochs if config.epochs is not None else 150

    if config.batch is not None:
        batch = config.batch
    else:
        batch = 32 if runtime_device == "cuda" else 8

    if config.workers is not None:
        workers = config.workers
    else:
        workers = 4 if runtime_device == "cuda" else 0

    return {"epochs": epochs, "batch": batch, "workers": workers}


def main(config: TrainConfig = TRAIN_CONFIG) -> None:
    paths = project_paths()
    ensure_dirs(paths)

    runtime_device = resolve_device_arg(config.device)
    model_name = pick_model_name(
        preferred=config.model,
        fallback_candidates=DEFAULT_MODEL_CANDIDATES,
    )
    d = resolve_defaults(config, runtime_device)

    data_yaml = Path(config.dataset_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {data_yaml}")

    bundle_name = config.run_name or f"detect_{model_name.replace('.pt', '')}_{config.mode}_{ts()}"
    bundle = output_bundle(paths, bundle_name)
    ensure_bundle_dirs(bundle)

    print(f"[INFO] Training device: {runtime_device}")
    print(f"[INFO] Model: {model_name}")
    print(f"[INFO] Data: {data_yaml}")
    print(f"[INFO] Output bundle: {bundle.root}")
    print(f"[INFO] Training dir: {bundle.train}")
    print(f"[INFO] Params: epochs={d['epochs']}, batch={d['batch']}, workers={d['workers']}")

    model = YOLO(model_name)
    result = model.train(
        data=str(data_yaml),
        epochs=d["epochs"],
        imgsz=config.imgsz,
        batch=d["batch"],
        workers=d["workers"],
        device=runtime_device,
        project=str(bundle.root),
        name="train",
        exist_ok=True,
        patience=config.patience,
        seed=config.seed,
        verbose=True,
    )

    run_dir = Path(result.save_dir) if hasattr(result, "save_dir") else bundle.train
    meta = {
        "script": "train_yolo26.py",
        "run_name": bundle.name,
        "mode": config.mode,
        "device": config.device,
        "runtime_device": runtime_device,
        "dataset_yaml": str(data_yaml),
        "resolved_model": model_name,
        "params": {
            "epochs": d["epochs"],
            "imgsz": config.imgsz,
            "batch": d["batch"],
            "workers": d["workers"],
            "patience": config.patience,
            "seed": config.seed,
        },
        "bundle_dir": str(bundle.root),
        "run_dir": str(run_dir),
        "env": env_snapshot(),
    }
    save_json(run_dir / "run_meta.json", meta)
    print(f"[INFO] Training completed. Run dir: {run_dir}")


if __name__ == "__main__":
    main()
