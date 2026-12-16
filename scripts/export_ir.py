#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出绿灯 YOLO 模型为 OpenVINO IR（dart_vision 的 yolo_engine 直接吃 xml+bin）。

两种模式，按手头环境选：

  1) 有 ultralytics + torch（训练机上）：
       python3 scripts/export_ir.py --pt runs_green/green_dark_v1/weights/best.pt

  2) 只有 openvino（NUC 上，最稳，IR 版本一定与 NUC 运行时匹配）：
       python3 scripts/export_ir.py --onnx assets/green_light.onnx --out assets/

产物：<out>/green_light.xml + green_light.bin (+ metadata.yaml)

注意：IR 版本只能向下兼容——新运行时可读旧 IR，旧运行时读不了新 IR。
所以在 NUC 上重导一遍永远是最保险的做法。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def export_from_pt(pt_path: Path, out_dir: Path, imgsz: int, half: bool) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("缺少 ultralytics：请用 --onnx 模式，或 pip install ultralytics")

    model = YOLO(str(pt_path))
    ir_dir = Path(model.export(format="openvino", imgsz=imgsz, half=half, dynamic=False))
    return ir_dir


def export_from_onnx(onnx_path: Path, out_dir: Path, fp16: bool) -> Path:
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(onnx_path))
    xml_path = out_dir / "green_light.xml"
    ov.save_model(model, str(xml_path), compress_to_fp16=fp16)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", type=Path, help="best.pt 路径（ultralytics 模式）")
    ap.add_argument("--onnx", type=Path, help="best.onnx 路径（纯 openvino 模式）")
    ap.add_argument("--out", type=Path, default=Path("assets"), help="输出目录，默认 assets/")
    ap.add_argument("--imgsz", type=int, default=1440, help="导出输入尺寸，默认 1440")
    ap.add_argument("--fp16", action="store_true", help="IR 压缩为 FP16（体积减半，精度略降）")
    args = ap.parse_args()

    if not args.pt and not args.onnx:
        ap.error("必须给 --pt 或 --onnx")

    args.out.mkdir(parents=True, exist_ok=True)

    if args.pt:
        ir_dir = Path(export_from_pt(args.pt, args.out, args.imgsz, args.fp16))
        # ultralytics 输出的文件名跟随权重名（best..xml / last..xml），这里取第一个 xml
        xmls = sorted(ir_dir.glob("*.xml"))
        if not xmls:
            sys.exit(f"导出目录里没有 xml: {ir_dir}")
        base = xmls[0].stem
        shutil.copy2(xmls[0], args.out / "green_light.xml")
        shutil.copy2(ir_dir / f"{base}.bin", args.out / "green_light.bin")
        meta = ir_dir / "metadata.yaml"
        if meta.exists():
            shutil.copy2(meta, args.out / "green_light_metadata.yaml")
    else:
        export_from_onnx(args.onnx, args.out, args.fp16)

    xml = args.out / "green_light.xml"
    binf = args.out / "green_light.bin"
    if not xml.exists() or not binf.exists():
        sys.exit("导出失败：xml/bin 未生成")

    # 自检：能读、形状对、能推理
    import numpy as np
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(xml))
    shapes_in = [str(i.get_partial_shape()) for i in model.inputs]
    shapes_out = [str(o.get_partial_shape()) for o in model.outputs]
    comp = core.compile_model(model, "CPU")
    dummy = np.zeros((1, 3, args.imgsz, args.imgsz), dtype=np.float32)
    out = comp([dummy])[0]

    print("=" * 60)
    print("IR  :", xml)
    print("bin :", binf, "%.1f MB" % (binf.stat().st_size / 1e6))
    print("in  :", shapes_in)
    print("out :", shapes_out, "->", out.shape)
    print("OV  :", ov.__version__)
    if len(out.shape) != 3 or out.shape[1] < 5:
        sys.exit("输出布局异常：期望 [1, 4+nc, N]")
    print("OK  → yolo_engine 的 raw_channels 布局可直接解码")
    print("=" * 60)


if __name__ == "__main__":
    main()