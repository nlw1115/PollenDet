from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
try:
    from openvino import Core
except Exception:  # noqa: BLE001
    from openvino.runtime import Core

from common import (
    ensure_bundle_dirs,
    ensure_dirs,
    env_snapshot,
    find_latest_model_info,
    find_latest_onnx_fp16,
    find_latest_openvino_xml,
    output_bundle,
    output_bundle_for_path,
    output_bundle_from_artifact,
    project_paths,
    read_json,
    save_json,
    ts,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    image: str | None = None
    model_info: str | None = None
    onnx: str | None = None
    openvino_xml: str | None = None
    imgsz: int = 640
    warmup: int = 10
    runs: int = 50

BENCHMARK_CONFIG = BenchmarkConfig(
    image=None,  # 测试图片路径；None 表示自动取 test/images 第一张
    model_info=None,  # model_info.json 路径；None 表示自动选择最新导出
    onnx=None,  # ONNX 模型路径；通常留空，优先从 model_info 自动读取
    openvino_xml=None,  # OpenVINO XML 路径；通常留空，优先从 model_info 自动读取
    imgsz=640,  # 输入尺寸；需与导出模型保持一致，常用 640
    warmup=10,  # 预热轮数；常用 5/10
    runs=50,  # 正式计时轮数；常用 30/50/100
)


def _pick_default_test_image() -> Path:
    base = Path(
        r"D:\花粉相关\00-datasets_roboflow-pollen-obj_det\0-Pollen study.v2i.yolo26\test\images"
    )
    imgs = sorted(list(base.glob("*.jpg")) + list(base.glob("*.png")) + list(base.glob("*.jpeg")))
    if not imgs:
        raise FileNotFoundError(f"No test image found in {base}")
    return imgs[0]


def preprocess_bgr(image_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    img = cv2.resize(image_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def benchmark_runner(runner: Callable[[], None], warmup: int, runs: int) -> Dict[str, float]:
    for _ in range(warmup):
        runner()

    timings: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        runner()
        timings.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(timings, dtype=np.float64)
    return {
        "warmup": warmup,
        "runs": runs,
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps_mean": float(1000.0 / arr.mean()),
    }


def build_onnx_runner(onnx_path: Path, input_tensor: np.ndarray) -> Tuple[Callable[[], None], str]:
    providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = sess.get_inputs()[0].name

    def _run() -> None:
        sess.run(None, {input_name: input_tensor})

    return _run, input_name


def build_openvino_runner(xml_path: Path, input_tensor: np.ndarray) -> Tuple[Callable[[], None], str]:
    core = Core()
    model = core.read_model(model=str(xml_path))
    compiled = core.compile_model(model=model, device_name="CPU")
    infer_request = compiled.create_infer_request()
    input_node = compiled.input(0)
    input_name = input_node.get_any_name()

    def _run() -> None:
        infer_request.infer({input_name: input_tensor})

    return _run, input_name


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _resolve_model_info_path(args_model_info: str | None, paths) -> Path | None:
    if args_model_info:
        model_info = Path(args_model_info)
        if not model_info.exists():
            raise FileNotFoundError(f"Model info not found: {model_info}")
        return model_info
    return find_latest_model_info(paths)


def _resolve_model_paths(
    paths,
    model_info_path: Path | None,
    onnx_arg: str | None,
    openvino_xml_arg: str | None,
) -> tuple[Path, Path, dict | None]:
    model_info = read_json(model_info_path) if model_info_path else None

    if onnx_arg:
        onnx_path = Path(onnx_arg)
    elif model_info and model_info.get("onnx_fp16"):
        onnx_path = Path(str(model_info["onnx_fp16"]))
    else:
        onnx_path = find_latest_onnx_fp16(paths)
        if not onnx_path:
            raise FileNotFoundError("No ONNX FP16 model found in artifacts/outputs or legacy artifacts/models/onnx")

    if openvino_xml_arg:
        ov_xml_path = Path(openvino_xml_arg)
    elif model_info and model_info.get("openvino_xml"):
        ov_xml_path = Path(str(model_info["openvino_xml"]))
    else:
        ov_xml_path = find_latest_openvino_xml(paths)
        if not ov_xml_path:
            raise FileNotFoundError("No OpenVINO XML model found in artifacts/outputs or legacy artifacts/models/openvino_fp16")

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not ov_xml_path.exists():
        raise FileNotFoundError(f"OpenVINO XML model not found: {ov_xml_path}")
    return onnx_path, ov_xml_path, model_info


def _resolve_benchmark_bundle(
    paths,
    model_info_path: Path | None,
    model_info: dict | None,
    onnx_path: Path,
    ov_xml_path: Path,
) -> object:
    bundle = None
    for candidate in [model_info_path, onnx_path, ov_xml_path]:
        if candidate is None:
            continue
        candidate_bundle = output_bundle_from_artifact(paths, candidate)
        if candidate_bundle is None:
            continue
        if bundle and bundle.root != candidate_bundle.root:
            raise ValueError("Resolved benchmark inputs do not belong to the same output bundle.")
        bundle = candidate_bundle

    if bundle:
        return bundle

    if model_info and model_info.get("weights"):
        return output_bundle_for_path(
            paths,
            Path(str(model_info["weights"])),
            purpose="benchmark",
            fallback_name=onnx_path.stem,
        )

    return output_bundle(paths, f"benchmark_{onnx_path.stem}_{ts()}")


def main(config: BenchmarkConfig = BENCHMARK_CONFIG) -> None:
    paths = project_paths()
    ensure_dirs(paths)

    model_info_path = _resolve_model_info_path(config.model_info, paths)
    onnx_path, ov_xml_path, model_info = _resolve_model_paths(
        paths,
        model_info_path,
        config.onnx,
        config.openvino_xml,
    )
    bundle = _resolve_benchmark_bundle(paths, model_info_path, model_info, onnx_path, ov_xml_path)
    ensure_bundle_dirs(bundle)
    image_path = Path(config.image) if config.image else _pick_default_test_image()

    image = imread_unicode(image_path)
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    input_tensor = preprocess_bgr(image, config.imgsz)

    onnx_runner, onnx_input_name = build_onnx_runner(onnx_path, input_tensor)
    ov_runner, ov_input_name = build_openvino_runner(ov_xml_path, input_tensor)

    print(f"[INFO] Benchmark image: {image_path}")
    print(f"[INFO] Output bundle: {bundle.root}")
    print(f"[INFO] ONNX model: {onnx_path}")
    print(f"[INFO] OpenVINO model: {ov_xml_path}")
    print(f"[INFO] Warmup/Runs: {config.warmup}/{config.runs}")

    onnx_stats = benchmark_runner(onnx_runner, config.warmup, config.runs)
    ov_stats = benchmark_runner(ov_runner, config.warmup, config.runs)

    print("[RESULT] ONNXRuntime:", json.dumps(onnx_stats, ensure_ascii=False))
    print("[RESULT] OpenVINO:", json.dumps(ov_stats, ensure_ascii=False))

    result = {
        "script": "benchmark_infer.py",
        "bundle_dir": str(bundle.root),
        "model_info": str(model_info_path) if model_info_path else None,
        "image": str(image_path),
        "imgsz": config.imgsz,
        "warmup": config.warmup,
        "runs": config.runs,
        "timing_scope": "forward_only",
        "onnx": {
            "model": str(onnx_path),
            "input_name": onnx_input_name,
            "stats": onnx_stats,
        },
        "openvino": {
            "model_xml": str(ov_xml_path),
            "input_name": ov_input_name,
            "stats": ov_stats,
        },
        "env": env_snapshot(),
    }
    json_path = bundle.benchmark / "benchmark.json"
    csv_path = bundle.benchmark / "benchmark.csv"
    save_json(json_path, result)

    rows = [
        {"engine": "onnxruntime_cpu", **onnx_stats},
        {"engine": "openvino_cpu", **ov_stats},
    ]
    write_csv(csv_path, rows)
    print(f"[INFO] Saved benchmark JSON: {json_path}")
    print(f"[INFO] Saved benchmark CSV: {csv_path}")


if __name__ == "__main__":
    main()
