# Ticket 005: Edge Speed Optimization — Merge Binary Filter into YOLO & Experimental Stage 4 Ablations

- **Status:** `closed`
- **Priority:** `P2` (ICE Score: `15.0`)
- **Labels:** `ready-for-agent`, `performance`, `edge`, `stage-1`, `experimental`
- **Depends On:** Ticket `001`

---

## Problem Statement

The current Raspberry Pi 5 NCNN FP32 cascade runs at `12.86 FPS` (`77.75 ms`/frame), where `18.65 ms` (`24.0%`) is spent in the separate Stage 3 Binary Filter (`MobileNetV3-Small`) and `28.31 ms` (`36.4%`) is spent in Stage 4 (`MobileNetV4-Conv-Small` + LCN crop preprocessing).

## Solution

Eliminate the separate Stage 3 Binary Filter pass by training `YOLO26n` as a **2-class detector** (`artifact` vs `plankton`), run controlled **experimental ablations** on Stage 4 LCN removal and `320×320` vs `416×416` detector resolution, and ship **FP32, FP16, and INT8 NCNN models** for side-by-side accuracy, memory, and FPS benchmarking on stock Raspberry Pi 5 clocks (no overclocking).

## User Stories

1. As an ML engineer, I want `prepare_detection_dataset()` to emit 2 YOLO classes (`0 = artifact`, `1 = plankton`) using `hierarchy.json`, so that `YOLO26n` separates detritus/bubbles from organisms in one pass.
2. As an edge deployment engineer, I want `benchmark_rpi5.py` and `infer_rpi5.py` to skip the Stage 3 Binary Filter when a 2-class YOLO model is loaded, so that `~18.65 ms` per frame is saved.
3. As an ML engineer, I want an experimental A/B toggle comparing **LCN (`ZooScanPreprocessor`)** vs. **Raw Letterbox + `blobFromImage`** on Stage 4 accuracy (`Macro-F1`) and Pi 5 latency, so that we only drop LCN if accuracy holds.
4. As an ML engineer, I want an experimental `320×320` vs `416×416` `YOLO26n` resolution comparison, so that we measure the exact `mAP@0.5` vs FPS tradeoff before shipping.
5. As an edge deployment engineer, I want **FP32, FP16, and calibrated INT8 NCNN** exports for `YOLO26n` and `MobileNetV4`, so that users can benchmark all three precisions in `benchmark_rpi5.py` and choose the best accuracy/speed balance.

## Implementation Decisions

- **2-Class YOLO Detector (`Stage 1 + Stage 3 Merge`):** Update YOLO dataset preparation and `data.yaml` to map `artifact` classes to class `0` and biological `plankton` classes to class `1`. Update the edge pipeline (`benchmark_rpi5.py` and `infer_rpi5.py`) to detect `num_yolo_classes == 2` and bypass the Stage 3 Binary Filter automatically, passing only `class == 1` (`plankton`) crops to Stage 4. Keep 1-class + Stage 3 binary filter support intact as a backward-compatible fallback.
- **Tri-Precision Export (`FP32`, `FP16`, `INT8`):** Extend the NCNN export pipeline to generate `FP32` (`*_ncnn/`), `FP16` (`*_ncnn_fp16/` or NCNN `use_fp16_storage`/`ncnnoptimize` flag `65536`), and post-training calibrated `INT8` (`*_ncnn_int8/`) artifacts using representative ZooScan calibration frames, and add a `--precision {fp32,fp16,int8}` selector in `benchmark_rpi5.py` and `infer_rpi5.py`.
- **Experimental Ablation 1 (LCN vs. Raw Letterbox):** Evaluate Stage 4 `Macro-F1` and Raspberry Pi 5 latency with and without `ZooScanPreprocessor` LCN (`--no-lcn` ablation flag). Ship whichever variant achieves higher `Macro-F1` per millisecond.
- **Experimental Ablation 2 (`320×320` vs `416×416` YOLO):** Train and export an experimental `imgsz=320` 2-class `YOLO26n` NCNN model and compare `mAP@0.5` and Pi 5 FPS against `416×416`.

## Testing Decisions

- **Test Seams:**
  1. **2-Class YOLO Prep Seam:** Run synthetic detection dataset prep with both `artifact` and `plankton` folders and assert generated YOLO label files contain class IDs `0` and `1` matching `data.yaml`.
  2. **Stage 3 Bypass Seam:** Run `infer_rpi5.py` / `ONNXPipeline` with a mocked 2-class YOLO output containing both class `0` and class `1` boxes, and assert Stage 3 Binary Filter is skipped while only class `1` boxes reach Stage 4.
  3. **Precision Selection Seam:** Verify `--precision fp32`, `--precision fp16`, and `--precision int8` resolve the expected model directories/options and produce valid output schemas.
- **Prior Art:** Follow `unittest` conventions in `tests/test_benchmark_harness.py` and `tests/test_infer_rpi5.py`.

## Out of Scope

- CPU or GPU overclocking on Raspberry Pi 5 (must run at stock clocks).
