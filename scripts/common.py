from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

import yaml


DEFAULT_DATASET_YAML = (
    r"D:\花粉相关\00-datasets_roboflow-pollen-obj_det\0-Pollen study.v2i.yolo26\data.yaml"
)
DEFAULT_MODEL_CANDIDATES = ["yolo26n.pt", "yolo11n.pt", "yolov8n.pt"]


@dataclass
class Paths:
    root: Path
    artifacts: Path
    outputs: Path
    legacy_runs: Path
    legacy_models: Path
    legacy_benchmarks: Path
    logs: Path


@dataclass
class OutputBundle:
    name: str
    root: Path
    train: Path
    eval: Path
    export: Path
    export_openvino: Path
    benchmark: Path
    temp: Path


def project_paths() -> Paths:
    root = Path(__file__).resolve().parents[1]
    artifacts = root / "artifacts"
    return Paths(
        root=root,
        artifacts=artifacts,
        outputs=artifacts / "outputs",
        legacy_runs=artifacts / "runs",
        legacy_models=artifacts / "models",
        legacy_benchmarks=artifacts / "benchmarks",
        logs=artifacts / "logs",
    )


def ensure_dirs(paths: Paths) -> None:
    for p in [
        paths.artifacts,
        paths.outputs,
        paths.logs,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def sanitize_output_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("._-") or "run"


def output_bundle(paths: Paths, name: str) -> OutputBundle:
    bundle_name = sanitize_output_name(name)
    root = paths.outputs / bundle_name
    return OutputBundle(
        name=bundle_name,
        root=root,
        train=root / "train",
        eval=root / "eval",
        export=root / "export",
        export_openvino=root / "export" / "openvino",
        benchmark=root / "benchmark",
        temp=root / "tmp",
    )


def ensure_bundle_dirs(bundle: OutputBundle) -> None:
    for p in [
        bundle.root,
        bundle.eval,
        bundle.export,
        bundle.export_openvino,
        bundle.benchmark,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def _bundle_root_from_parent(root: Path, target: Path) -> Path | None:
    try:
        rel = target.resolve().relative_to(root.resolve())
    except Exception:
        return None
    if not rel.parts:
        return None
    return root / rel.parts[0]


def output_bundle_from_artifact(paths: Paths, artifact_path: str | Path) -> OutputBundle | None:
    target = to_abs(artifact_path)

    bundle_root = _bundle_root_from_parent(paths.outputs, target)
    if bundle_root:
        return output_bundle(paths, bundle_root.name)

    legacy_root = _bundle_root_from_parent(paths.legacy_runs, target)
    if legacy_root:
        return output_bundle(paths, legacy_root.name)

    return None


def output_bundle_for_path(
    paths: Paths,
    artifact_path: str | Path,
    purpose: str,
    fallback_name: str,
) -> OutputBundle:
    bundle = output_bundle_from_artifact(paths, artifact_path)
    if bundle:
        return bundle
    return output_bundle(paths, f"{purpose}_{fallback_name}_{ts()}")


def ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_ready(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_ready(x) for x in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return _json_ready(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_ready(value.tolist())
        except Exception:
            pass
    return str(value)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_ready(payload), f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_device_arg(device: str) -> str:
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device}")
    if device == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return device


def _latest_by_mtime(candidates: Iterable[Path]) -> Optional[Path]:
    files = [p for p in candidates if p.exists() and p.is_file()]
    if not files:
        return None
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0]


def find_latest_best_pt(paths: Paths) -> Optional[Path]:
    candidates: List[Path] = []
    if paths.outputs.exists():
        candidates.extend(paths.outputs.rglob("weights/best.pt"))
    if paths.legacy_runs.exists():
        candidates.extend(paths.legacy_runs.rglob("weights/best.pt"))
    return _latest_by_mtime(candidates)


def find_latest_model_info(paths: Paths) -> Optional[Path]:
    candidates: List[Path] = []
    if paths.outputs.exists():
        candidates.extend(
            p for p in paths.outputs.rglob("model_info.json") if p.parent.name == "export"
        )
    legacy = paths.legacy_models / "model_info.json"
    if legacy.exists():
        candidates.append(legacy)
    return _latest_by_mtime(candidates)


def find_latest_onnx_fp16(paths: Paths) -> Optional[Path]:
    candidates: List[Path] = []
    if paths.outputs.exists():
        candidates.extend(
            p for p in paths.outputs.rglob("model_fp16.onnx") if p.parent.name == "export"
        )
    legacy_dir = paths.legacy_models / "onnx"
    if legacy_dir.exists():
        candidates.extend(legacy_dir.glob("*_fp16.onnx"))
    return _latest_by_mtime(candidates)


def find_latest_openvino_xml(paths: Paths) -> Optional[Path]:
    candidates: List[Path] = []
    if paths.outputs.exists():
        candidates.extend(
            p for p in paths.outputs.rglob("model.xml") if p.parent.name == "openvino"
        )
    legacy_dir = paths.legacy_models / "openvino_fp16"
    if legacy_dir.exists():
        candidates.extend(legacy_dir.rglob("*.xml"))
    if not candidates:
        return None
    return _latest_by_mtime(candidates)


def dataset_root_from_yaml(yaml_path: Path) -> Path:
    data = read_dataset_yaml(yaml_path)
    train_field = data.get("train")
    if not train_field:
        raise ValueError(f"'train' not found in dataset yaml: {yaml_path}")
    if isinstance(train_field, str) and train_field.startswith("../"):
        return yaml_path.parent
    return yaml_path.parent


def read_dataset_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_model_name(
    preferred: str = "yolo26n.pt",
    fallback_candidates: Optional[Iterable[str]] = None,
) -> str:
    candidates: List[str] = [preferred]
    if fallback_candidates:
        for x in fallback_candidates:
            if x not in candidates:
                candidates.append(x)
    if not fallback_candidates:
        for x in DEFAULT_MODEL_CANDIDATES:
            if x not in candidates:
                candidates.append(x)

    last_error: Optional[Exception] = None
    from ultralytics import YOLO

    for model_name in candidates:
        try:
            YOLO(model_name)
            print(f"[INFO] Model candidate available: {model_name}")
            return model_name
        except Exception as e:  # noqa: BLE001
            last_error = e
            print(f"[WARN] Model candidate unavailable: {model_name} ({e})")
            continue
    raise RuntimeError(
        f"No valid model candidate found. Tried: {candidates}. Last error: {last_error}"
    )


def to_abs(path_like: str | Path) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return (Path.cwd() / p).resolve()


def normalize_weights_name(weights: Path) -> str:
    return weights.stem.replace(" ", "_")


def env_snapshot() -> dict:
    snapshot = {
        "python": None,
        "ultralytics": None,
        "torch": None,
        "onnxruntime": None,
        "openvino": None,
    }
    try:
        import platform

        snapshot["python"] = platform.python_version()
    except Exception:
        pass
    try:
        import ultralytics

        snapshot["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    try:
        import torch

        snapshot["torch"] = torch.__version__
    except Exception:
        pass
    try:
        import onnxruntime as ort

        snapshot["onnxruntime"] = ort.__version__
    except Exception:
        pass
    try:
        import openvino

        snapshot["openvino"] = getattr(openvino, "__version__", None)
    except Exception:
        pass
    snapshot["cwd"] = os.getcwd()
    return snapshot
