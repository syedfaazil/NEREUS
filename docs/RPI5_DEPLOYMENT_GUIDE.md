# Raspberry Pi 5 Zooplankton Deployment & Benchmarking Guide

This guide walks through deploying the unquantized FP32 zooplankton detection, binary filtering, and taxonomic classification pipeline to a **Raspberry Pi 5** and accurately measuring its CPU performance, latency, and thermal behavior.

---

## 1. System Overview

The edge deployment architecture runs **unquantized FP32 ONNX models** using **ONNX Runtime with ARM XNNPACK multi-threading**:

```
+---------------------------------------------------------------------------------+
|                                 Raspberry Pi 5                                  |
|                                                                                 |
|   Input Frame (ZooScan / Microscope)                                            |
|        │                                                                        |
|        ▼                                                                        |
|   [Stage 1: Preprocess] ── Letterboxing & RGB normalization (416x416)           |
|        │                                                                        |
|        ▼                                                                        |
|   [Stage 2: YOLO26n Detector] ── ONNX Runtime (132 classes, conf>=0.25, iou>=0.45)|
|        │                                                                        |
|        ▼ (N detected bounding boxes)                                            |
|   [Stage 3: Binary Filter] ── Dynamic Batch [N, 3, 128, 128] (Plankton vs Artifact)|
|        │                                                                        |
|        ▼ (M surviving biological plankton)                                      |
|   [Stage 4: MobileNet Classifier] ── Dynamic Batch [M, 3, 224, 224] (120 Classes)  |
|                                     (Fused learned gamma preprocessor)          |
+---------------------------------------------------------------------------------+
```

### Why Unquantized ONNX on Pi 5?
* **Zero Accuracy Loss:** Keeps exact FP32 model weights from training.
* **Minimal Footprint:** No heavy PyTorch install required on the Pi SD card; runs on lightweight `onnxruntime` (~25 MB).
* **Multi-Core Scaling:** XNNPACK automatically distributes matrix operations across all 4 Cortex-A76 cores @ 2.4 GHz.

---

## 2. Hardware Preparation

* **Target Device:** Raspberry Pi 5 (4GB or 8GB RAM).
* **OS:** Raspberry Pi OS Bookworm (64-bit / `aarch64`) or Ubuntu 24.04 Server (64-bit).
* **Cooling (Crucial):** Use the official **Raspberry Pi Active Cooler** or an aluminum heatsink case with fan. Under continuous 4-core multi-threaded inference, uncooled boards will exceed 80 °C and thermally throttle, reducing clock speeds from 2.4 GHz to 1.5 GHz.

---

## 3. Step 1: Prepare the Deployment Bundle (Host PC)

Ensure your host PC has exported the latest ONNX models and packaged the bundle:

```bash
# 1. Export trained PyTorch weights to unquantized FP32 ONNX
python3 scripts/export_to_onnx.py --all --output-dir models/onnx

# 2. Package the self-contained bundle
python3 scripts/package_rpi5_bundle.py --bundle-dir deployment_rpi5 --num-samples 5
```

The resulting `deployment_rpi5/` folder contains:
* `models/`: `yolo26n_detector.onnx`, `binary_filter.onnx`, `mobilenet_classifier.onnx`
* `test_images/`: Packaged real test frames + `generate_synthetic.py`
* `benchmark_rpi5.py`: The benchmarking suite and telemetry logger
* `requirements_rpi5.txt`: Lightweight edge runtime dependencies
* `run_benchmark.sh`: One-click runner script

---

## 4. Step 2: Transfer Bundle to Raspberry Pi 5

Copy the `deployment_rpi5` directory to your Pi over the local network via SCP:

```bash
# From your PC:
scp -r deployment_rpi5 pi@<raspberry-pi-ip>:~/
```

*(Alternatively, copy the `deployment_rpi5` folder to a USB drive and plug it into the Pi).*

---

## 5. Step 3: Run the Benchmark on Raspberry Pi 5

SSH into the Raspberry Pi 5:

```bash
ssh pi@<raspberry-pi-ip>
cd ~/deployment_rpi5
```

Execute the automated benchmark runner:

```bash
./run_benchmark.sh
```

The script will automatically:
1. Create a lightweight local Python virtual environment (`venv_rpi5/`).
2. Install `onnxruntime`, `opencv-python-headless`, and `psutil`.
3. Check for test images (generates synthetic ones if none are found).
4. Run the benchmark across all 4 CPU cores and display the results.

---

## 6. Customizing Benchmark Options

You can pass arguments directly through `./run_benchmark.sh` or call `python3 benchmark_rpi5.py`:

```bash
# Run 100 iterations for thermal stress testing:
./run_benchmark.sh --iterations 100

# Benchmark using custom test images:
./run_benchmark.sh --images-dir /path/to/my_zooscan_images

# Test scaling with 2 threads instead of 4:
./run_benchmark.sh --threads 2

# Specify a custom JSON output path:
./run_benchmark.sh --out-report my_pi5_results.json
```

---

## 7. Understanding the Results

When the benchmark finishes, it outputs a formatted summary table:

```text
======================================================================
           RASPBERRY PI 5 PERFORMANCE BENCHMARK REPORT
======================================================================

[1] HARDWARE & SYSTEM STATUS:
  CPU Utilization   : 98.4%
  Memory Footprint  : 234.92 MB (Peak RSS)
  Core Temperature  : 58.7 °C
  Throttling Status : 0x0 (Optimal - No Throttling)

[2] ISOLATED MODEL MICRO-BENCHMARKS:
  +----------------------+------------+--------------+-----------+---------+
  | Model                | Batch Size | Mean Latency | P95 Lat.  | FPS     |
  +----------------------+------------+--------------+-----------+---------+
  | YOLO26n Detector     | 1          |    59.82 ms |  60.32 ms |   16.7  |
  | Binary Filter        | 1          |     2.79 ms |   3.44 ms |  357.9  |
  | Binary Filter        | 4          |     7.58 ms |   7.65 ms |  527.7  |
  | Binary Filter        | 8          |    16.19 ms |  16.31 ms |  494.1  |
  | MobileNet Classifier | 1          |     9.89 ms |  10.04 ms |  101.2  |
  | MobileNet Classifier | 4          |    38.00 ms |  38.20 ms |  105.3  |
  | MobileNet Classifier | 8          |    79.37 ms |  79.70 ms |  100.8  |
  +----------------------+------------+--------------+-----------+---------+

[3] END-TO-END PIPELINE MACRO-BENCHMARKS:
  Total Pipeline Latency : 151.6 ms (P95: 245.65 ms)
  Full Pipeline FPS      : 6.6 FPS
  Avg Objects / Frame    : 8.8 detections (3.0 biological)

  Cascade Stage Breakdown:
    - Stage 1 Preprocess              :   3.62 ms  ( 2.4%)
    - Stage 2 Yolo                    :  77.99 ms  (51.4%)
    - Stage 3 Binary Filter           :  29.44 ms  (19.4%)
    - Stage 4 Classifier              :  40.53 ms  (26.7%)
======================================================================
```

### Key Metrics to Look For:
1. **Total Pipeline FPS:** Measured **6.6 FPS** (`151.6 ms`/frame) on Pi 5 CPU at ~8.8 detections (3.0 biological) per frame.
2. **Throttling Status:** Should read `0x0 (Optimal - No Throttling)`. If `0x4` (Currently throttled) or `0x8` (Soft temperature limit) appears, active cooling is required.
3. **RAM Footprint:** Measured **234.92 MB** peak RSS, leaving over 3.7 GB free on a 4GB Pi.
4. **Structured JSON:** Complete run data is recorded in `benchmark_report.json` for easy plotting and paper documentation.

---

## 8. Troubleshooting

* **Permission error on `vcgencmd`:**
  If temperature or throttling cannot be read, add the user to the `video` group:
  ```bash
  sudo usermod -aG video $USER
  ```
* **Virtual environment creation fails:**
  Ensure Python virtual environment package is installed:
  ```bash
  sudo apt install -y python3-venv python3-pip
  ```
