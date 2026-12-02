#!/usr/bin/env python3
"""
Raspberry Pi 5 Live Zooplankton Inference & Biodiversity Runner.
Reuses ONNXPipeline (NCNN/ONNX FP32) to classify microscope frames or camera streams,
map 120 taxonomic species names, compute biodiversity indices, and export CSV/JSON.
"""

import os
import sys
import csv
import json
import math
import time
import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Any

import cv2
import numpy as np

# Allow running both directly inside deployment_rpi5/ and as a package import
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_rpi5 import ONNXPipeline


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def load_class_labels(labels_path: Path) -> Dict[int, str]:
    """Load integer-to-species-name mapping JSON."""
    if not labels_path.exists():
        return {}
    raw = json.loads(labels_path.read_text())
    return {int(k): str(v) for k, v in raw.items()}


def load_calibration(cal_path: Optional[Path]) -> Dict[str, float]:
    """Load temperature and threshold calibration JSON if present."""
    defaults = {"temperature": 1.0, "stage2_threshold": 0.5, "species_threshold": 0.35}
    if cal_path is None or not cal_path.exists():
        return defaults
    data = json.loads(cal_path.read_text())
    return {
        "temperature": float(data.get("temperature", 1.0)),
        "stage2_threshold": float(data.get("stage2_threshold", 0.5)),
        "species_threshold": float(data.get("species_threshold", 0.35)),
    }


def resolve_species_name(
    cls_id: Optional[int],
    species_conf: Optional[float],
    labels: Dict[int, str],
    species_threshold: float = 0.35,
) -> tuple:
    """Resolve species name or fall back to Unknown_<HigherTaxa> when below threshold."""
    if cls_id is None:
        return ("Unknown_Plankton", True)
    raw_name = labels.get(cls_id, f"class_{cls_id}")
    if species_conf is not None and species_conf < species_threshold:
        higher = raw_name.split("__")[0] if "__" in raw_name else raw_name.split("_")[0]
        higher = higher or "Plankton"
        return (f"Unknown_{higher}", True)
    return (raw_name, False)


def compute_diversity_indices(species_counts: Dict[str, int]) -> Dict[str, Any]:
    """Compute Species Richness, Shannon (H'), Simpson (1-D), and Pielou Evenness (J')."""
    filtered = {k: v for k, v in species_counts.items() if v > 0}
    total = sum(filtered.values())
    if total == 0:
        return {
            "species_richness": 0,
            "shannon_index": 0.0,
            "simpson_index": 0.0,
            "evenness": 0.0,
            "total_individuals": 0,
        }

    richness = len(filtered)
    probs = [count / total for count in filtered.values()]
    shannon = -sum(p * math.log(p) for p in probs)
    simpson = 1.0 - sum(p * p for p in probs)
    evenness = shannon / math.log(richness) if richness > 1 else 0.0

    return {
        "species_richness": richness,
        "shannon_index": round(shannon, 4),
        "simpson_index": round(simpson, 4),
        "evenness": round(evenness, 4),
        "total_individuals": total,
    }


def annotate_frame(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    labels: Dict[int, str],
    draw_artifacts: bool = False,
    species_threshold: float = 0.35,
) -> np.ndarray:
    """Draw bounding boxes and species labels on a copy of the frame."""
    vis = frame.copy()
    for det in detections:
        is_bio = det["is_plankton"]
        if not is_bio and not draw_artifacts:
            continue

        x1, y1, x2, y2 = det["bbox"]
        if is_bio:
            cls_id = det["species_class"]
            sp_conf = det.get("species_confidence")
            full_name, is_unknown = resolve_species_name(cls_id, sp_conf, labels, species_threshold)
            short_name = full_name.split("__")[0]
            conf_val = sp_conf if sp_conf is not None else det["confidence"]
            label = f"{short_name} {conf_val:.2f}"
            color = (0, 191, 255) if is_unknown else (46, 204, 113)
        else:
            label = f"artifact {det['confidence']:.2f}"
            color = (140, 140, 140)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


def _export_outputs(
    out_dir: Path,
    detection_rows: List[Dict[str, Any]],
    species_counts: Counter,
    summary: Dict[str, Any],
) -> None:
    """Write detections.csv, species_counts.csv, and summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)

    det_fields = [
        "image",
        "detection_idx",
        "x1",
        "y1",
        "x2",
        "y2",
        "det_confidence",
        "is_plankton",
        "species_id",
        "species_name",
        "species_confidence",
        "is_unknown",
    ]
    with open(out_dir / "detections.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=det_fields)
        writer.writeheader()
        writer.writerows(detection_rows)

    total_bio = sum(species_counts.values())
    with open(out_dir / "species_counts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["species_name", "count", "percentage"])
        writer.writeheader()
        for name, count in species_counts.most_common():
            pct = round((count / total_bio) * 100.0, 2) if total_bio > 0 else 0.0
            writer.writerow({"species_name": name, "count": count, "percentage": pct})

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def run_inference(
    input_path: Optional[Path] = None,
    models_dir: Path = SCRIPT_DIR / "models",
    out_dir: Path = SCRIPT_DIR / "outputs",
    labels_path: Optional[Path] = None,
    calibration_path: Optional[Path] = None,
    species_threshold: Optional[float] = None,
    camera_idx: Optional[int] = None,
    max_frames: int = 10,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    num_threads: int = 4,
    yolo_backend: str = "auto",
    classifier_backend: str = "auto",
    precision: str = "fp32",
    use_lcn: bool = True,
    yolo_imgsz: int = 416,
    save_annotated: bool = True,
    draw_artifacts: bool = False,
) -> Dict[str, Any]:
    """Run full-cascade inference on image(s) or camera frames and export reports."""
    resolved_labels = labels_path or (models_dir / "class_labels_120.json")
    labels = load_class_labels(resolved_labels)
    cal = load_calibration(calibration_path or (models_dir / "calibration.json"))
    eff_sp_thresh = species_threshold if species_threshold is not None else cal["species_threshold"]

    pipeline = ONNXPipeline(
        models_dir=str(models_dir),
        num_threads=num_threads,
        yolo_backend=yolo_backend,
        classifier_backend=classifier_backend,
        precision=precision,
        use_lcn=use_lcn,
        yolo_imgsz=yolo_imgsz,
    )

    frames_iter: List[tuple] = []
    if camera_idx is not None:
        cap = cv2.VideoCapture(camera_idx)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {camera_idx}")
        try:
            for idx in range(max_frames):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames_iter.append((f"camera_frame_{idx + 1:04d}.jpg", frame))
        finally:
            cap.release()
    else:
        if input_path is None:
            raise ValueError("Provide either input_path or camera_idx")
        if input_path.is_file():
            img = cv2.imread(str(input_path))
            if img is None:
                raise ValueError(f"Could not read image: {input_path}")
            frames_iter.append((input_path.name, img))
        elif input_path.is_dir():
            paths = sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            for p in paths:
                img = cv2.imread(str(p))
                if img is not None:
                    frames_iter.append((p.name, img))
        else:
            raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if not frames_iter:
        raise ValueError("No valid images captured or loaded.")

    out_dir.mkdir(parents=True, exist_ok=True)
    detection_rows: List[Dict[str, Any]] = []
    species_counts: Counter = Counter()
    latencies_ms: List[float] = []
    total_det = 0
    total_bio = 0
    unknown_count = 0

    for image_name, frame in frames_iter:
        res = pipeline.process_frame(
            frame,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            stage2_threshold=cal["stage2_threshold"],
            temperature=cal["temperature"],
        )
        latencies_ms.append(res["total_latency_ms"])
        total_det += res["num_detections"]
        total_bio += res["num_biological"]

        for det_idx, det in enumerate(res["detections"]):
            x1, y1, x2, y2 = det["bbox"]
            cls_id = det["species_class"]
            sp_conf = det.get("species_confidence")
            if det["is_plankton"] and cls_id is not None:
                species_name, is_unknown = resolve_species_name(cls_id, sp_conf, labels, eff_sp_thresh)
                if is_unknown:
                    unknown_count += 1
                species_counts[species_name] += 1
            else:
                species_name = "artifact"
                is_unknown = False

            detection_rows.append({
                "image": image_name,
                "detection_idx": det_idx,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "det_confidence": round(det["confidence"], 4),
                "is_plankton": det["is_plankton"],
                "species_id": cls_id if cls_id is not None else "",
                "species_name": species_name,
                "species_confidence": round(sp_conf, 4) if sp_conf is not None else "",
                "is_unknown": is_unknown,
            })

        if save_annotated:
            vis = annotate_frame(
                frame,
                res["detections"],
                labels,
                draw_artifacts=draw_artifacts,
                species_threshold=eff_sp_thresh,
            )
            cv2.imwrite(str(out_dir / f"annotated_{image_name}"), vis)

    mean_ms = float(np.mean(latencies_ms))
    biodiversity = compute_diversity_indices(dict(species_counts))
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "yolo_backend": pipeline.yolo_backend,
        "classifier_backend": pipeline.classifier_backend,
        "labels_loaded": len(labels),
        "calibration": {
            "temperature": cal["temperature"],
            "stage2_threshold": cal["stage2_threshold"],
            "species_threshold": eff_sp_thresh,
        },
        "total_images": len(frames_iter),
        "total_detections": total_det,
        "total_biological": total_bio,
        "total_artifacts": total_det - total_bio,
        "unknown_count": unknown_count,
        "mean_latency_ms": round(mean_ms, 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "biodiversity": biodiversity,
        "species_counts": dict(species_counts.most_common()),
    }

    _export_outputs(out_dir, detection_rows, species_counts, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="NEREUS Raspberry Pi 5 Inference & Biodiversity Runner")
    parser.add_argument("--input", type=str, default=str(SCRIPT_DIR / "test_images"),
                        help="Input image file or directory (default: test_images)")
    parser.add_argument("--camera", type=int, default=None, help="USB/Pi camera index (overrides --input)")
    parser.add_argument("--max-frames", type=int, default=10, help="Frames to capture in camera mode")
    parser.add_argument("--models-dir", type=str, default=str(SCRIPT_DIR / "models"), help="Models directory")
    parser.add_argument("--labels", type=str, default=None, help="Path to class_labels_120.json")
    parser.add_argument("--calibration", type=str, default=None, help="Path to calibration.json")
    parser.add_argument("--species-conf", type=float, default=None, help="Min species probability before Unknown_<HigherTaxa> fallback")
    parser.add_argument("--out-dir", type=str, default=str(SCRIPT_DIR / "outputs"), help="Output directory")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU threshold")
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count")
    parser.add_argument("--yolo-backend", choices=["auto", "onnx", "ncnn"], default="auto")
    parser.add_argument("--classifier-backend", choices=["auto", "onnx", "ncnn"], default="auto")
    parser.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp32")
    parser.add_argument("--no-lcn", action="store_true", help="Ablation: skip Stage 4 LCN")
    parser.add_argument("--yolo-imgsz", type=int, default=416, help="YOLO input size (320 or 416)")
    parser.add_argument("--no-save-images", action="store_true", help="Skip saving annotated images")
    parser.add_argument("--draw-artifacts", action="store_true", help="Also draw filtered artifact boxes")
    args = parser.parse_args()

    summary = run_inference(
        input_path=None if args.camera is not None else Path(args.input),
        models_dir=Path(args.models_dir),
        out_dir=Path(args.out_dir),
        labels_path=Path(args.labels) if args.labels else None,
        calibration_path=Path(args.calibration) if args.calibration else None,
        species_threshold=args.species_conf,
        camera_idx=args.camera,
        max_frames=args.max_frames,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        num_threads=args.threads,
        yolo_backend=args.yolo_backend,
        classifier_backend=args.classifier_backend,
        precision=args.precision,
        use_lcn=not args.no_lcn,
        yolo_imgsz=args.yolo_imgsz,
        save_annotated=not args.no_save_images,
        draw_artifacts=args.draw_artifacts,
    )

    bio = summary["biodiversity"]
    print("\n" + "=" * 60)
    print("        NEREUS EDGE INFERENCE & BIODIVERSITY SUMMARY")
    print("=" * 60)
    print(f"  Images processed   : {summary['total_images']}")
    print(f"  Total detections   : {summary['total_detections']} ({summary['total_biological']} biological, {summary['total_artifacts']} artifacts)")
    print(f"  Mean speed         : {summary['mean_latency_ms']} ms ({summary['fps']} FPS)")
    print(f"  Species richness   : {bio['species_richness']}")
    print(f"  Shannon index (H') : {bio['shannon_index']}")
    print(f"  Simpson index (1-D): {bio['simpson_index']}")
    print(f"  Evenness (J')      : {bio['evenness']}")
    print("\n  Top Species:")
    for sp, cnt in list(summary["species_counts"].items())[:10]:
        print(f"    - {sp:<36}: {cnt}")
    print(f"\n  Saved CSV/JSON outputs to: {args.out_dir}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
