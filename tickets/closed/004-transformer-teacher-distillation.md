# Ticket 004: Online Swin-Base Transformer Teacher & Knowledge Distillation

- **Status:** `closed`
- **Priority:** `P2` (ICE Score: `16.0`)
- **Labels:** `ready-for-agent`, `training`, `distillation`, `transformer`, `stage-3`, `hpc`
- **Depends On:** Ticket `001`

---

## Problem Statement

A compact `2.65M`-parameter `MobileNetV4-Conv-Small` student trained purely on hard labels hits a capacity ceiling on fine-grained 120-class zooplankton morphology. Running a Transformer directly on the Raspberry Pi 5 CPU would violate the `12.86 FPS` real-time edge latency budget.

## Solution

Train a high-capacity `swin_base_patch4_window7_224.ms_in22k_ft_in1k` Transformer teacher on Amrita HPC (`1× V100` with AMP and multi-session `--resume`), then run **online Knowledge Distillation** into the `MobileNetV4-Conv-Small` student. Both models process the exact same augmented `224×224` letterboxed batch (eliminating teacher-student view mismatch), while the exported Raspberry Pi 5 NCNN model remains the exact `3.33 ms` unquantized FP32 `MobileNetV4-Conv-Small` student.

## User Stories

1. As an ML engineer, I want to train a `Swin-Base` (`224×224`) teacher on the clean letterboxed 120-class dataset using AMP and `--resume`, so that it learns rich global morphological representations across multi-session 96-hour PBS jobs.
2. As an ML engineer, I want the teacher model frozen in `eval()` mode under `torch.no_grad()` + AMP during student distillation, so that both teacher and student fit inside single-V100 VRAM.
3. As an ML engineer, I want the teacher and student to receive the exact same augmented batch (including Mixup), so that zero augmentation view mismatch occurs.
4. As an ML engineer, I want the student loss to blend class-balanced hard loss (`0.3`) and soft `T^2 * KL(student/T || teacher/T)` (`0.7`, `T=4.0`), so that the student absorbs inter-species similarity structure.
5. As an edge deployment engineer, I want the distilled student exported to unquantized FP32 NCNN with zero Transformer layers on the Raspberry Pi 5, so that edge speed remains `~3.33 ms` (`~12.86 FPS` end-to-end).

## Implementation Decisions

- **Teacher Training Mode:** Add a `--teacher-arch swin_base_patch4_window7_224.ms_in22k_ft_in1k` training mode reusing Ticket `001`'s `AdamW`, cosine LR, gradient clipping, EMA, class-balanced loss, and resumable checkpoint infrastructure.
- **Online Distillation Loop:** Add a `--distill-teacher <checkpoint>` option to student training that loads the frozen teacher in `eval()` mode, runs a `no_grad()` AMP forward pass on the identical augmented batch (after `ZooScanPreprocessor` or with matching normalization), and computes `alpha * L_hard + (1 - alpha) * (T^2) * KL_div` (`alpha=0.3`, `T=4.0`, tunable via Optuna).
- **Zero Pi 5 Runtime Change:** Only the student weights (`model` + `preprocessor`) are saved and exported to FP32 ONNX/NCNN; the teacher is strictly an HPC training artifact.

## Testing Decisions

- **Test Seam:** Run 1 epoch of synthetic `--teacher-arch` training to produce a tiny teacher checkpoint, then run 1 epoch of `--distill-teacher` student training on synthetic `224×224` inputs and assert: (a) finite distillation loss, (b) student checkpoint saves `model` + `preprocessor` without teacher weights, and (c) FP32 ONNX/NCNN export succeeds identically to Ticket `001`.
- **Prior Art:** Follow `unittest` + `tempfile.TemporaryDirectory` conventions in `tests/test_onnx_export.py`.

## Out of Scope

- Deploying Swin-Base or any attention-heavy Transformer onto the Raspberry Pi 5.
- Offline single-pass logit caching (explicitly rejected to avoid augmentation view mismatch).
- Population-Based Training across multiple parallel GPUs (single V100 constraint).
