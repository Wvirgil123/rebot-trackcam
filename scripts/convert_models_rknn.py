#!/usr/bin/env python3
"""Download and convert NanoTrack + YOLOv8n ONNX models to RK3588 FP16 RKNN.

Run on the x86_64 Linux dev host with an isolated Python 3.11 venv that has
`rknn-toolkit2`, `onnx`, `onnxsim` (optional), and `ultralytics` installed.

Outputs into `<repo_root>/models/`:
  - models/nanotrack/nanotrack_backbone_sim.onnx
  - models/nanotrack/nanotrack_head_sim.onnx
  - models/nanotrack/backbone_z_127.onnx  -> backbone_z_127.rknn
  - models/nanotrack/backbone_x_255.onnx  -> backbone_x_255.rknn
  - models/nanotrack/head.onnx            -> head.rknn
  - models/yolo/yolov8n_320.onnx          -> yolov8n_320.rknn
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import onnx

NANOTRACK_URLS = {
    "nanotrack_backbone_sim.onnx": [
        "https://cdn.jsdelivr.net/gh/HonglinChu/SiamTrackers@master/NanoTrack/models/nanotrackv2/nanotrack_backbone_sim.onnx",
        "https://github.com/HonglinChu/SiamTrackers/raw/master/NanoTrack/models/nanotrackv2/nanotrack_backbone_sim.onnx",
    ],
    "nanotrack_head_sim.onnx": [
        "https://cdn.jsdelivr.net/gh/HonglinChu/SiamTrackers@master/NanoTrack/models/nanotrackv2/nanotrack_head_sim.onnx",
        "https://github.com/HonglinChu/SiamTrackers/raw/master/NanoTrack/models/nanotrackv2/nanotrack_head_sim.onnx",
    ],
}


def download_first(urls: list[str], dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 10_000:
        print(f"[download] Cached: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in urls:
        try:
            print(f"[download] Trying {url} -> {dest}")
            req = urllib.request.Request(url, headers={"User-Agent": "rebot-trackcam-model-tool"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
                shutil.copyfileobj(resp, f)
            if dest.stat().st_size > 10_000:
                print(f"[download] OK ({dest.stat().st_size / 1024:.1f} KB)")
                return dest
        except Exception as exc:
            last_err = exc
            print(f"[download] Failed ({exc})")
    raise RuntimeError(f"Could not download {dest.name}: {last_err}")


def make_static_onnx(src: Path, dst: Path, input_shapes: dict[str, list[int]]) -> tuple[list[str], list[list[int]]]:
    """Fix input tensor shapes and run ONNX shape inference for static RKNN conversion."""
    model = onnx.load(str(src))
    in_names: list[str] = []
    in_sizes: list[list[int]] = []
    for inp in model.graph.input:
        name = inp.name
        if name in input_shapes:
            shape = input_shapes[name]
            dims = inp.type.tensor_type.shape.dim
            del dims[:]
            for d in shape:
                dims.add().dim_value = int(d)
            in_names.append(name)
            in_sizes.append(list(shape))
    # Clear old output shapes so shape_inference recomputes them cleanly
    for out in model.graph.output:
        if out.type.tensor_type.HasField("shape"):
            out.type.tensor_type.ClearField("shape")
    for vi in list(model.graph.value_info):
        model.graph.value_info.remove(vi)
    inferred = onnx.shape_inference.infer_shapes(model)
    onnx.save(inferred, str(dst))
    return in_names, in_sizes


def convert_to_rknn(
    onnx_path: Path,
    rknn_path: Path,
    inputs: list[str] | None = None,
    input_size_list: list[list[int]] | None = None,
    mean_values: list[list[float]] | None = None,
    std_values: list[list[float]] | None = None,
    disable_rules: list[str] | None = None,
) -> None:
    from rknn.api import RKNN

    print(f"[rknn] Converting {onnx_path.name} -> {rknn_path.name} (rk3588 FP16)")
    rknn = RKNN(verbose=False)
    try:
        cfg_kwargs: dict = {"target_platform": "rk3588"}
        if mean_values is not None:
            cfg_kwargs["mean_values"] = mean_values
        if std_values is not None:
            cfg_kwargs["std_values"] = std_values
        if disable_rules is not None:
            cfg_kwargs["disable_rules"] = disable_rules
        ret = rknn.config(**cfg_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.config failed: {ret}")

        load_kwargs: dict = {"model": str(onnx_path)}
        if inputs is not None:
            load_kwargs["inputs"] = inputs
        if input_size_list is not None:
            load_kwargs["input_size_list"] = input_size_list
        ret = rknn.load_onnx(**load_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed for {onnx_path}: {ret}")

        ret = rknn.build(do_quantization=False)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed for {onnx_path}: {ret}")

        ret = rknn.export_rknn(str(rknn_path))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed for {rknn_path}: {ret}")
        print(f"[rknn] Exported {rknn_path} ({rknn_path.stat().st_size / 1024:.1f} KB)")
    finally:
        rknn.release()


def prepare_nanotrack(models_dir: Path, convert_rknn: bool) -> None:
    import onnxruntime as ort

    nano_dir = models_dir / "nanotrack"
    bb_src = download_first(NANOTRACK_URLS["nanotrack_backbone_sim.onnx"], nano_dir / "nanotrack_backbone_sim.onnx")
    hd_src = download_first(NANOTRACK_URLS["nanotrack_head_sim.onnx"], nano_dir / "nanotrack_head_sim.onnx")

    # Read input names directly from ONNX protobuf before modifying static shapes
    bb_model = onnx.load(str(bb_src))
    bb_in_name = bb_model.graph.input[0].name
    hd_model = onnx.load(str(hd_src))
    hd_inputs = [inp.name for inp in hd_model.graph.input]

    # Create explicit static-shape ONNX subgraphs for 127x127 exemplar and 255x255 search
    bb_z_onnx = nano_dir / "backbone_z_127.onnx"
    bb_x_onnx = nano_dir / "backbone_x_255.onnx"
    in_z, sz_z = make_static_onnx(bb_src, bb_z_onnx, {bb_in_name: [1, 3, 127, 127]})
    in_x, sz_x = make_static_onnx(bb_src, bb_x_onnx, {bb_in_name: [1, 3, 255, 255]})

    # Run ONNX Runtime on static subgraphs to verify exact feature tensor shapes
    sess_z = ort.InferenceSession(str(bb_z_onnx), providers=["CPUExecutionProvider"])
    sess_x = ort.InferenceSession(str(bb_x_onnx), providers=["CPUExecutionProvider"])
    zf = sess_z.run(None, {bb_in_name: np.zeros((1, 3, 127, 127), dtype=np.float32)})[0]
    xf = sess_x.run(None, {bb_in_name: np.zeros((1, 3, 255, 255), dtype=np.float32)})[0]
    print(f"[nanotrack] backbone input={bb_in_name!r}, zf={list(zf.shape)}, xf={list(xf.shape)}")

    hd_onnx = nano_dir / "head.onnx"
    in_h, sz_h = make_static_onnx(hd_src, hd_onnx, {hd_inputs[0]: list(zf.shape), hd_inputs[1]: list(xf.shape)})
    sess_hd = ort.InferenceSession(str(hd_onnx), providers=["CPUExecutionProvider"])
    cls_o, loc_o = sess_hd.run(None, {hd_inputs[0]: zf, hd_inputs[1]: xf})
    print(f"[nanotrack] head inputs={hd_inputs}, cls={list(cls_o.shape)}, loc={list(loc_o.shape)}")

    if convert_rknn:
        # Mean=0, Std=1 allows passing uint8 NHWC directly into RK3588 NPU with zero float transpose!
        convert_to_rknn(
            bb_z_onnx,
            nano_dir / "backbone_z_127.rknn",
            inputs=in_z,
            input_size_list=sz_z,
            mean_values=[[0.0, 0.0, 0.0]],
            std_values=[[1.0, 1.0, 1.0]],
        )
        convert_to_rknn(
            bb_x_onnx,
            nano_dir / "backbone_x_255.rknn",
            inputs=in_x,
            input_size_list=sz_x,
            mean_values=[[0.0, 0.0, 0.0]],
            std_values=[[1.0, 1.0, 1.0]],
        )
        convert_to_rknn(hd_onnx, nano_dir / "head.rknn", inputs=in_h, input_size_list=sz_h)


def prepare_yolo(models_dir: Path, imgsz: int, convert_rknn: bool) -> None:
    yolo_dir = models_dir / "yolo"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    onnx_dst = yolo_dir / f"yolov8n_{imgsz}.onnx"
    rknn_dst = yolo_dir / f"yolov8n_{imgsz}.rknn"

    if not onnx_dst.is_file():
        from ultralytics import YOLO

        print(f"[yolo] Exporting yolov8n to static {imgsz}x{imgsz} ONNX...")
        pt_path = yolo_dir / "yolov8n.pt"
        model = YOLO(str(pt_path) if pt_path.is_file() else "yolov8n.pt")
        exported = Path(model.export(format="onnx", imgsz=imgsz, opset=12, simplify=True, dynamic=False))
        shutil.copy2(exported, onnx_dst)
        print(f"[yolo] Saved {onnx_dst} ({onnx_dst.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"[yolo] Cached: {onnx_dst}")

    if convert_rknn:
        convert_to_rknn(
            onnx_dst,
            rknn_dst,
            mean_values=[[0.0, 0.0, 0.0]],
            std_values=[[255.0, 255.0, 255.0]],
            disable_rules=["seperate_conv_rs_split"],
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare NanoTrack & YOLOv8n ONNX/RKNN models for RK3588")
    ap.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    ap.add_argument("--yolo-size", type=int, default=320)
    ap.add_argument("--onnx-only", action="store_true", help="Only download/export ONNX without RKNN build")
    ap.add_argument("--skip-yolo", action="store_true")
    ap.add_argument("--skip-nanotrack", action="store_true")
    args = ap.parse_args()

    convert_rknn = not args.onnx_only
    if not args.skip_nanotrack:
        prepare_nanotrack(args.models_dir, convert_rknn=convert_rknn)
    if not args.skip_yolo:
        prepare_yolo(args.models_dir, imgsz=args.yolo_size, convert_rknn=convert_rknn)
    print("[done] Model preparation finished.")


if __name__ == "__main__":
    main()
