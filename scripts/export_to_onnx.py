#!/usr/bin/env python3
"""
Export zooplankton detection, binary filter, and classification models to unquantized FP32 ONNX.
Supports dynamic batching on classification models and fuses learned contrast preprocessing.
"""

import sys
import os
import json
import argparse
import shutil
import tempfile
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import onnx
from ultralytics import YOLO

from src.classification import TwoStageBinaryFilter, MobileNetClassifier


def export_yolo(weights_path: str, output_path: str, imgsz: int = 416) -> str:
    """Export YOLO model to standard unquantized FP32 ONNX."""
    print(f"\n[YOLO] Loading weights: {weights_path}")
    weights_p = Path(weights_path)
    if not weights_p.exists():
        raise FileNotFoundError(f"YOLO weights not found: {weights_path}")

    model = YOLO(str(weights_p))
    print(f"[YOLO] Exporting to ONNX at imgsz={imgsz} (FP32)...")
    exported_file = model.export(format="onnx", imgsz=imgsz, dynamic=False, half=False)
    
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if Path(exported_file) != out_p:
        shutil.move(exported_file, str(out_p))

    # Verify model
    onnx_model = onnx.load(str(out_p))
    onnx.checker.check_model(onnx_model)
    print(f"[YOLO] Successfully exported and verified: {out_p}")
    return str(out_p)


def export_yolo_ncnn(weights_path: str, output_dir: str, imgsz: int = 416) -> str:
    """Export YOLO model to unquantized FP32 NCNN (param + bin) for ARM NEON."""
    print(f"\n[YOLO-NCNN] Loading weights: {weights_path}")
    weights_p = Path(weights_path)
    if not weights_p.exists():
        raise FileNotFoundError(f"YOLO weights not found: {weights_path}")

    model = YOLO(str(weights_p))
    print(f"[YOLO-NCNN] Exporting to NCNN at imgsz={imgsz} (FP32)...")
    exported_dir = Path(model.export(format="ncnn", imgsz=imgsz, half=False))

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    for fname in ("model.ncnn.param", "model.ncnn.bin"):
        src = exported_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Expected NCNN artifact missing: {src}")
        shutil.copy2(src, out_p / fname)

    print(f"[YOLO-NCNN] Successfully exported: {out_p}")
    return str(out_p)


def export_binary_filter(weights_path: str, output_path: str, input_size: int = 128) -> str:
    """Export TwoStageBinaryFilter to ONNX with dynamic batch axis."""
    print(f"\n[Binary Filter] Loading weights: {weights_path}")
    weights_p = Path(weights_path)
    if not weights_p.exists():
        raise FileNotFoundError(f"Binary filter weights not found: {weights_path}")

    filter_obj = TwoStageBinaryFilter(model_path=str(weights_p), input_size=input_size, device="cpu")
    model = filter_obj.model
    model.eval()

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    print(f"[Binary Filter] Exporting with dynamic batching to: {out_p}")
    torch.onnx.export(
        model,
        dummy_input,
        str(out_p),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )

    onnx_model = onnx.load(str(out_p), load_external_data=True)
    onnx.save(onnx_model, str(out_p), save_as_external_data=False)
    data_file = out_p.with_name(out_p.name + ".data")
    if data_file.exists():
        data_file.unlink()
    onnx.checker.check_model(onnx_model)
    print(f"[Binary Filter] Successfully exported and verified: {out_p}")
    return str(out_p)


def export_mobilenet(weights_path: str, output_path: str, num_classes: int = 120, input_size: int = 224) -> str:
    """Export MobileNet classifier with fused learned gamma preprocessor and dynamic batching."""
    print(f"\n[MobileNet] Loading weights: {weights_path}")
    weights_p = Path(weights_path)
    if not weights_p.exists():
        raise FileNotFoundError(f"MobileNet weights not found: {weights_path}")

    classifier = MobileNetClassifier(
        model_path=str(weights_p),
        num_classes=num_classes,
        input_size=input_size,
        device="cpu",
        embed_preprocessing=True,
    )
    full_model = classifier.full_model
    full_model.eval()

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.rand(1, 3, input_size, input_size, dtype=torch.float32)

    print(f"[MobileNet] Exporting fused model (preprocessing + backbone) to: {out_p}")
    torch.onnx.export(
        full_model,
        dummy_input,
        str(out_p),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )

    onnx_model = onnx.load(str(out_p), load_external_data=True)
    onnx.save(onnx_model, str(out_p), save_as_external_data=False)
    data_file = out_p.with_name(out_p.name + ".data")
    if data_file.exists():
        data_file.unlink()
    onnx.checker.check_model(onnx_model)
    print(f"[MobileNet] Successfully exported and verified: {out_p}")
    return str(out_p)


def _convert_1d_conv_to_innerproduct(param_path: Path) -> None:
    """Rewrite 1x1 Convolution layers fed by 1D (GAP/SE) blobs into InnerProduct."""
    lines = param_path.read_text().splitlines()
    blobs_1d = set()
    unary_1d_ops = {"InnerProduct", "ReLU", "HardSwish", "HardSigmoid", "Sigmoid", "Swish", "Clip"}
    updated = []

    for line in lines:
        parts = line.split()
        if not parts:
            updated.append(line)
            continue
        op = parts[0]
        if len(parts) >= 6:
            in_cnt = int(parts[2])
            out_cnt = int(parts[3])
            in_blobs = parts[4 : 4 + in_cnt]
            out_blobs = parts[4 + in_cnt : 4 + in_cnt + out_cnt]

            if op == "Pooling" and "4=1" in parts[5:]:
                blobs_1d.update(out_blobs)
                updated.append(line)
                continue

            if op == "Convolution":
                kv = dict(p.split("=", 1) for p in parts[4 + in_cnt + out_cnt :] if "=" in p)
                if (
                    len(in_blobs) == 1
                    and in_blobs[0] in blobs_1d
                    and kv.get("1") == "1"
                    and kv.get("11") == "1"
                ):
                    new_kv = [f"0={kv['0']}", f"1={kv.get('5', '0')}", f"2={kv['6']}"]
                    for k in ("8", "9", "10"):
                        if k in kv:
                            new_kv.append(f"{k}={kv[k]}")
                    header = ["InnerProduct", parts[1], parts[2], parts[3]] + parts[4 : 4 + in_cnt + out_cnt] + new_kv
                    blobs_1d.update(out_blobs)
                    updated.append(" ".join(header))
                    continue

            if op in unary_1d_ops and any(b in blobs_1d for b in in_blobs):
                blobs_1d.update(out_blobs)

        updated.append(line)

    param_path.write_text("\n".join(updated) + "\n")


def _export_torch_to_ncnn(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_dir: str,
    fp16: bool = False,
) -> Path:
    """Trace a PyTorch module via PNNX and emit NCNN param + bin (FP32 or FP16)."""
    import pnnx

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    param_file = out_p / "model.ncnn.param"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        pnnx.export(
            model,
            str(tmp_p / "model.pt"),
            dummy_input,
            ncnnparam=str(param_file),
            ncnnbin=str(out_p / "model.ncnn.bin"),
            fp16=fp16,
        )
    _convert_1d_conv_to_innerproduct(param_file)
    return out_p


def _quantize_ncnn_int8(fp32_dir: Path, int8_dir: Path, calib_images_dir: Path, size: int) -> bool:
    """Run ncnn2table + ncnn2int8 if NCNN quantization tools are available on PATH."""
    import subprocess
    ncnn2table = shutil.which("ncnn2table")
    ncnn2int8 = shutil.which("ncnn2int8")
    if not ncnn2table or not ncnn2int8:
        print(f"[INT8] ncnn2table/ncnn2int8 not found on PATH; skipping INT8 for {fp32_dir.name}.")
        return False

    int8_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(list(calib_images_dir.glob("*.jpg")) + list(calib_images_dir.glob("*.png")))
    if not imgs:
        print(f"[INT8] No calibration images found in {calib_images_dir}; skipping INT8.")
        return False

    list_file = int8_dir / "calib_list.txt"
    list_file.write_text("\n".join(str(p.resolve()) for p in imgs) + "\n")
    table_file = int8_dir / "calib.table"

    subprocess.run(
        [
            ncnn2table,
            str(fp32_dir / "model.ncnn.param"),
            str(fp32_dir / "model.ncnn.bin"),
            str(list_file),
            str(table_file),
            f"shape=[{size},{size},3]",
            "method=kl",
            "thread=4",
        ],
        check=True,
    )
    subprocess.run(
        [
            ncnn2int8,
            str(fp32_dir / "model.ncnn.param"),
            str(fp32_dir / "model.ncnn.bin"),
            str(int8_dir / "model.ncnn.param"),
            str(int8_dir / "model.ncnn.bin"),
            str(table_file),
        ],
        check=True,
    )
    print(f"[INT8] Exported quantized NCNN model: {int8_dir}")
    return True


def export_binary_filter_ncnn(
    weights_path: str,
    output_dir: str,
    input_size: int = 128,
    fp16: bool = False,
) -> str:
    """Export TwoStageBinaryFilter to NCNN (FP32 or FP16)."""
    print(f"\n[Binary Filter-NCNN] Loading weights: {weights_path} (fp16={fp16})")
    weights_p = Path(weights_path)
    if not weights_p.exists():
        raise FileNotFoundError(f"Binary filter weights not found: {weights_path}")

    filter_obj = TwoStageBinaryFilter(model_path=str(weights_p), input_size=input_size, device="cpu")
    model = filter_obj.model
    model.eval()

    dummy_input = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    out_p = _export_torch_to_ncnn(model, dummy_input, output_dir, fp16=fp16)
    print(f"[Binary Filter-NCNN] Successfully exported: {out_p}")
    return str(out_p)


def export_mobilenet_ncnn(
    weights_path: str,
    output_dir: str,
    num_classes: int = 120,
    input_size: int = 224,
    fp16: bool = False,
) -> str:
    """Export MobileNetV4 backbone to NCNN (FP32 or FP16) and save ZooScanPreprocessor config."""
    print(f"\n[MobileNet-NCNN] Loading weights: {weights_path} (fp16={fp16})")
    weights_p = Path(weights_path)
    if not weights_p.exists():
        raise FileNotFoundError(f"MobileNet weights not found: {weights_path}")

    classifier = MobileNetClassifier(
        model_path=str(weights_p),
        num_classes=num_classes,
        input_size=input_size,
        device="cpu",
        embed_preprocessing=True,
    )
    backbone = classifier.model
    backbone.eval()

    dummy_input = torch.zeros(1, 3, input_size, input_size, dtype=torch.float32)
    out_p = _export_torch_to_ncnn(backbone, dummy_input, output_dir, fp16=fp16)

    pre = classifier.preprocessor
    pre_cfg = {
        "gamma": float(pre.log_gamma.exp().clamp(0.5, 2.0).item()) if pre is not None else 1.0,
        "clip_limit": float(pre.clip_limit) if pre is not None else 0.03,
        "lcn_kernel": int(pre.lcn_kernel) if pre is not None else 27,
        "input_size": int(input_size),
    }
    (out_p / "preprocessor_config.json").write_text(json.dumps(pre_cfg, indent=2))
    print(f"[MobileNet-NCNN] Successfully exported: {out_p} (gamma={pre_cfg['gamma']:.4f})")
    return str(out_p)


def main():
    parser = argparse.ArgumentParser(description="Export zooplankton PyTorch models to ONNX / NCNN (FP32, FP16, INT8)")
    parser.add_argument("--all", action="store_true", help="Export all ONNX and NCNN models")
    parser.add_argument("--ncnn-all", action="store_true", help="Export all 3 models to NCNN")
    parser.add_argument("--yolo", action="store_true", help="Export YOLO detector to ONNX")
    parser.add_argument("--yolo-ncnn", action="store_true", help="Export YOLO detector to NCNN")
    parser.add_argument("--binary", action="store_true", help="Export Binary Filter to ONNX")
    parser.add_argument("--binary-ncnn", action="store_true", help="Export Binary Filter to NCNN")
    parser.add_argument("--classifier", action="store_true", help="Export MobileNet Classifier to ONNX")
    parser.add_argument("--classifier-ncnn", action="store_true", help="Export MobileNet Classifier to NCNN")
    parser.add_argument("--precision", choices=["fp32", "fp16", "int8", "all"], default="fp32",
                        help="NCNN export precision (fp32, fp16, int8, or all)")
    parser.add_argument("--yolo-imgsz", type=int, default=416, help="YOLO export input resolution (e.g. 320 or 416)")
    parser.add_argument("--calib-dir", type=str, default="deployment_rpi5/test_images",
                        help="Calibration image directory for INT8 NCNN quantization")
    parser.add_argument("--yolo-weights", type=str, default="yolo26n.pt", help="Path to YOLO weights (.pt)")
    parser.add_argument("--binary-weights", type=str, default="models/binary_filter_best.pt", help="Path to binary filter weights")
    parser.add_argument("--classifier-weights", type=str, default="models/mobilenetv3_classifier_best.pt", help="Path to classifier weights")
    parser.add_argument("--num-classes", type=int, default=120, help="Number of taxonomic classes")
    parser.add_argument("--output-dir", type=str, default="models/onnx", help="Directory to save exported ONNX models")

    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ncnn_root = out_dir.parent / "ncnn"

    yolo_weights = args.yolo_weights
    yolo_best_run = Path("runs/detect/runs/detect/zooplankton_yolo26n/weights/best.pt")
    if yolo_best_run.exists() and args.yolo_weights == "yolo26n.pt":
        yolo_weights = str(yolo_best_run)

    precisions = ["fp32", "fp16", "int8"] if args.precision == "all" else [args.precision]

    if args.all or args.yolo:
        export_yolo(yolo_weights, str(out_dir / "yolo26n_detector.onnx"), imgsz=args.yolo_imgsz)

    if args.all or args.ncnn_all or args.yolo_ncnn:
        yolo_fp32_dir = ncnn_root / "yolo26n_detector"
        if "fp32" in precisions or "int8" in precisions:
            export_yolo_ncnn(yolo_weights, str(yolo_fp32_dir), imgsz=args.yolo_imgsz)
        if "int8" in precisions:
            _quantize_ncnn_int8(yolo_fp32_dir, ncnn_root / "yolo26n_detector_int8", Path(args.calib_dir), args.yolo_imgsz)

    if args.all or args.binary:
        export_binary_filter(args.binary_weights, str(out_dir / "binary_filter.onnx"))

    if args.all or args.ncnn_all or args.binary_ncnn:
        bf_fp32_dir = ncnn_root / "binary_filter"
        if "fp32" in precisions or "int8" in precisions:
            export_binary_filter_ncnn(args.binary_weights, str(bf_fp32_dir), fp16=False)
        if "fp16" in precisions:
            export_binary_filter_ncnn(args.binary_weights, str(ncnn_root / "binary_filter_fp16"), fp16=True)
        if "int8" in precisions:
            _quantize_ncnn_int8(bf_fp32_dir, ncnn_root / "binary_filter_int8", Path(args.calib_dir), 128)

    if args.all or args.classifier:
        export_mobilenet(args.classifier_weights, str(out_dir / "mobilenet_classifier.onnx"), num_classes=args.num_classes)

    if args.all or args.ncnn_all or args.classifier_ncnn:
        cls_fp32_dir = ncnn_root / "mobilenet_classifier"
        if "fp32" in precisions or "int8" in precisions:
            export_mobilenet_ncnn(args.classifier_weights, str(cls_fp32_dir), num_classes=args.num_classes, fp16=False)
        if "fp16" in precisions:
            export_mobilenet_ncnn(args.classifier_weights, str(ncnn_root / "mobilenet_classifier_fp16"), num_classes=args.num_classes, fp16=True)
        if "int8" in precisions:
            _quantize_ncnn_int8(cls_fp32_dir, ncnn_root / "mobilenet_classifier_int8", Path(args.calib_dir), 224)

    print(f"\nAll requested exports complete! Saved to: {out_dir} & {ncnn_root}")


if __name__ == "__main__":
    main()
