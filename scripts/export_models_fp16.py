from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import onnx
from onnxconverter_common import float16
from openvino import save_model
from openvino.tools import ovc
from ultralytics import YOLO

from common import (
    DEFAULT_DATASET_YAML,
    DEFAULT_MODEL_CANDIDATES,
    ensure_bundle_dirs,
    ensure_dirs,
    env_snapshot,
    find_latest_best_pt,
    normalize_weights_name,
    output_bundle,
    output_bundle_for_path,
    pick_model_name,
    project_paths,
    read_dataset_yaml,
    resolve_device_arg,
    save_json,
    ts,
)


@dataclass(frozen=True)
class ExportConfig:
    weights: str | None = None
    pretrained: str = "yolo26n.pt"
    dataset_yaml: str = DEFAULT_DATASET_YAML
    device: str = "auto"
    imgsz: int = 640
    opset: int = 17
    simplify: bool = True
    dynamic: bool = False
    clean_temp: bool = True

EXPORT_CONFIG = ExportConfig(
    weights=None,  # 权重路径；None 表示自动选择最新 best.pt
    pretrained="yolo26n.pt",  # 没有训练权重时使用的预训练模型；常用 yolo26n.pt
    dataset_yaml=DEFAULT_DATASET_YAML,  # 数据集 data.yaml 路径，用于写入类别名
    device="auto",  # 可选："auto" / "cpu" / "cuda"
    imgsz=640,  # 导出输入尺寸；常用 640
    opset=17,  # ONNX opset；常用 17
    simplify=True,  # 是否简化 ONNX 图；常用 True
    dynamic=False,  # 是否导出动态尺寸；常用 False
    clean_temp=True,  # 是否清理导出过程中的临时文件；常用 True
)


def resolve_weights(weights_arg: str | None, pretrained: str, paths) -> Path | str:
    if weights_arg:
        p = Path(weights_arg)
        if not p.exists():
            raise FileNotFoundError(f"Weights not found: {p}")
        return p

    latest = find_latest_best_pt(paths)
    if latest:
        return latest

    return pick_model_name(preferred=pretrained, fallback_candidates=DEFAULT_MODEL_CANDIDATES)


def export_onnx_fp16_from_cpu(
    model: YOLO,
    out_onnx_fp16: Path,
    tmp_dir: Path,
    imgsz: int,
    opset: int,
    simplify: bool,
    dynamic: bool,
) -> dict:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Prefer direct FP16 export on CPU first (works in current Ultralytics version).
    try:
        t0 = time.perf_counter()
        onnx_path = model.export(
            format="onnx",
            half=True,
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            dynamic=dynamic,
            device="cpu",
        )
        elapsed_export = time.perf_counter() - t0
        src = Path(onnx_path)
        if not src.exists():
            raise FileNotFoundError(f"Direct FP16 ONNX not found: {src}")
        out_onnx_fp16.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out_onnx_fp16)
        return {
            "branch": "cpu_direct_fp16",
            "tmp_onnx": str(src),
            "elapsed_export_sec": elapsed_export,
            "elapsed_convert_sec": 0.0,
        }
    except Exception as direct_e:  # noqa: BLE001
        print(f"[WARN] CPU direct FP16 export failed, fallback to FP32->FP16 conversion: {direct_e}")

    t0 = time.perf_counter()
    onnx_path = model.export(
        format="onnx",
        half=False,
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
        device="cpu",
    )
    elapsed_export = time.perf_counter() - t0

    src = Path(onnx_path)
    if not src.exists():
        raise FileNotFoundError(f"Temporary ONNX not found: {src}")

    tmp_onnx = tmp_dir / src.name
    if src.resolve() != tmp_onnx.resolve():
        shutil.copy2(src, tmp_onnx)
    else:
        tmp_onnx = src

    t1 = time.perf_counter()
    model_fp32 = onnx.load(str(tmp_onnx))
    model_fp16 = float16.convert_float_to_float16(model_fp32, keep_io_types=True)
    out_onnx_fp16.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model_fp16, str(out_onnx_fp16))
    elapsed_convert = time.perf_counter() - t1

    return {
        "branch": "cpu_fp32_then_convert_to_fp16",
        "tmp_onnx": str(tmp_onnx),
        "elapsed_export_sec": elapsed_export,
        "elapsed_convert_sec": elapsed_convert,
    }


def export_onnx_fp16_from_cuda(
    model: YOLO,
    out_onnx_fp16: Path,
    imgsz: int,
    opset: int,
    simplify: bool,
    dynamic: bool,
) -> dict:
    t0 = time.perf_counter()
    onnx_path = model.export(
        format="onnx",
        half=True,
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
        device="cuda",
    )
    elapsed = time.perf_counter() - t0
    src = Path(onnx_path)
    if not src.exists():
        raise FileNotFoundError(f"ONNX export file not found: {src}")
    out_onnx_fp16.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out_onnx_fp16)
    return {
        "branch": "cuda_direct_fp16",
        "tmp_onnx": str(src),
        "elapsed_export_sec": elapsed,
    }


def export_openvino_fp16_from_onnx(source_onnx: Path, out_dir: Path, model_name: str = "model") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    # OpenVINO 2026.x convert_model() no longer accepts compress_to_fp16.
    # We keep conversion generic and enforce FP16 compression at save time.
    ov_model = ovc.convert_model(str(source_onnx))
    xml_path = out_dir / f"{model_name}.xml"
    save_model(ov_model, str(xml_path), compress_to_fp16=True)
    elapsed = time.perf_counter() - t0
    bin_path = xml_path.with_suffix(".bin")
    return {
        "source_onnx": str(source_onnx),
        "xml": str(xml_path),
        "bin": str(bin_path),
        "elapsed_convert_sec": elapsed,
    }


def inspect_onnx_io(onnx_path: Path) -> tuple[str, str]:
    model = onnx.load(str(onnx_path))
    if not model.graph.input:
        raise RuntimeError(f"No input node found in ONNX: {onnx_path}")
    if not model.graph.output:
        raise RuntimeError(f"No output node found in ONNX: {onnx_path}")
    return model.graph.input[0].name, model.graph.output[0].name


def resolve_class_names(dataset_yaml: str) -> list[str]:
    p = Path(dataset_yaml)
    if not p.exists():
        return ["Fertile", "Sterile"]
    data = read_dataset_yaml(p)
    names = data.get("names")
    if isinstance(names, list) and names:
        return [str(x) for x in names]
    return ["Fertile", "Sterile"]


def main(config: ExportConfig = EXPORT_CONFIG) -> None:
    paths = project_paths()
    ensure_dirs(paths)

    runtime_device = resolve_device_arg(config.device)
    weights = resolve_weights(config.weights, config.pretrained, paths)
    model = YOLO(str(weights))

    model_tag = normalize_weights_name(Path(weights)) if isinstance(weights, Path) else str(weights).replace(".pt", "")
    if isinstance(weights, Path):
        bundle = output_bundle_for_path(
            paths,
            weights,
            purpose="export",
            fallback_name=model_tag,
        )
    else:
        bundle = output_bundle(paths, f"export_{model_tag}_{ts()}")
    ensure_bundle_dirs(bundle)

    out_onnx = bundle.export / "model_fp16.onnx"
    tmp_dir = bundle.temp
    out_ov_dir = bundle.export_openvino

    print(f"[INFO] Runtime device: {runtime_device}")
    print(f"[INFO] Weights: {weights}")
    print(f"[INFO] Output bundle: {bundle.root}")
    print(f"[INFO] ONNX FP16 output: {out_onnx}")
    print(f"[INFO] OpenVINO output dir: {out_ov_dir}")

    if runtime_device == "cuda":
        onnx_info = export_onnx_fp16_from_cuda(
            model=model,
            out_onnx_fp16=out_onnx,
            imgsz=config.imgsz,
            opset=config.opset,
            simplify=config.simplify,
            dynamic=config.dynamic,
        )
    else:
        onnx_info = export_onnx_fp16_from_cpu(
            model=model,
            out_onnx_fp16=out_onnx,
            tmp_dir=tmp_dir,
            imgsz=config.imgsz,
            opset=config.opset,
            simplify=config.simplify,
            dynamic=config.dynamic,
        )

    # OpenVINO conversion is more stable from FP32 ONNX graph on some versions.
    # Prefer temporary FP32 ONNX if available (CPU branch), otherwise fall back to FP16 ONNX.
    ov_source = Path(onnx_info["tmp_onnx"]) if onnx_info.get("tmp_onnx") else out_onnx
    if not ov_source.exists():
        ov_source = out_onnx
    ov_info = export_openvino_fp16_from_onnx(ov_source, out_ov_dir, model_name="model")

    if config.clean_temp:
        cleanup_candidates = []
        if onnx_info.get("tmp_onnx"):
            cleanup_candidates.append(Path(str(onnx_info["tmp_onnx"])))
        if tmp_dir.exists():
            cleanup_candidates.extend(tmp_dir.glob("*.onnx"))

        for p in cleanup_candidates:
            try:
                if p.exists() and p.resolve() != out_onnx.resolve():
                    p.unlink()
            except Exception:
                pass

        try:
            tmp_dir.rmdir()
        except Exception:
            pass

    meta = {
        "script": "export_models_fp16.py",
        "bundle_dir": str(bundle.root),
        "export_dir": str(bundle.export),
        "device": config.device,
        "runtime_device": runtime_device,
        "weights": str(weights),
        "onnx_fp16": str(out_onnx),
        "openvino": ov_info,
        "onnx_export": onnx_info,
        "params": {
            "imgsz": config.imgsz,
            "opset": config.opset,
            "simplify": config.simplify,
            "dynamic": config.dynamic,
        },
        "env": env_snapshot(),
    }
    meta_path = bundle.export / "export_meta.json"
    save_json(meta_path, meta)

    input_name, output_name = inspect_onnx_io(out_onnx)
    class_names = resolve_class_names(config.dataset_yaml)
    model_info = {
        "generated_at": ts(),
        "input_width": config.imgsz,
        "input_height": config.imgsz,
        "input_name": input_name,
        "output_name": output_name,
        "class_names": class_names,
        "weights": str(weights),
        "onnx_fp16": str(out_onnx),
        "openvino_xml": ov_info["xml"],
        "openvino_bin": ov_info["bin"],
    }
    model_info_path = bundle.export / "model_info.json"
    save_json(model_info_path, model_info)
    print(f"[INFO] Export completed. Meta: {meta_path}")
    print(f"[INFO] Model info updated: {model_info_path}")


if __name__ == "__main__":
    main()
