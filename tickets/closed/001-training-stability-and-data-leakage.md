# Ticket 001: Upgrade Stage 2 & Stage 3 Training Pipeline, Dataset Prep, and HPC HPO

- **Status:** `closed`
- **Priority:** `P1` (ICE Score: `25.0`)
- **Labels:** `ready-for-agent`, `training`, `accuracy`, `stage-2`, `stage-3`, `hpc`

---

## Problem Statement

Field and validation accuracy of the NEREUS zooplankton cascade is degraded by silent training and dataset defects:
1. The differentiable contrast preprocessor (`gamma=0.7162`) was never saved in model checkpoints, causing inference and Raspberry Pi 5 NCNN exports to fall back to `gamma=1.0`.
2. Classifier validation loss spiked wildly (`3.3` to `443.6`) due to unregularized `Adam`, no warmup, no gradient clipping, and no weight EMA.
3. Rare-species oversampling occurred before train/val/test splitting, leaking duplicate images across splits, and splits lacked a deterministic seed.
4. Direct `224x224` resizing squashed elongated zooplankton, distorting taxonomic aspect-ratio features.
5. Stage 2 (Binary Filter) optimized raw accuracy instead of recall-weighted `F2`, and Stage 3 (120-class Classifier) lacked `Macro-F1` checkpointing, class-balanced loss weights, and multi-session PBS resumability.

## Solution

Upgrade the dataset preparation, Stage 2/Stage 3 training loop, and HPC hyperparameter optimization workflow so that:
1. Dataset preparation uses a fixed random seed, splits `train`/`val`/`test` before oversampling `rare_species` in `train` only, and pre-letterboxes images to `224x224` on disk while skipping offline watershed masking.
2. Training uses two-phase transfer learning (3-epoch head + preprocessor warmup, then full unfreeze), `AdamW` with cosine annealing and linear warmup, gradient norm clipping, EMA weight averaging, class-balanced focal/label-smoothed loss, and geometric + light Mixup (`alpha=0.2`) augmentations.
3. Checkpoints save the complete state (backbone, preprocessor, EMA weights, optimizer, scheduler, scaler, epoch, and best metric) so multi-session 96-hour PBS jobs resume seamlessly.
4. Stage 2 checkpoints are selected by validation **F2-score**, while Stage 3 checkpoints are selected by validation **Macro-F1** (with Top-1 Accuracy and `F0.5` logged).
5. HPC-only heuristics (LR Range Test, persistent Optuna TPE + ASHA HPO on a 10% stratified subset, and post-training Nelder-Mead/Brent search for Stage 2 threshold and Stage 3 Temperature Scaling) run prior to/after full training without adding any runtime cost on Raspberry Pi 5.

## User Stories

1. As an ML engineer, I want dataset splits to run with a fixed seed before rare-class oversampling, so that no duplicate images leak into validation or test sets.
2. As an ML engineer, I want dataset preparation to pre-letterbox images to `224x224` on disk, so that elongated plankton keep their natural aspect ratio and HPC disk I/O stays fast.
3. As an ML engineer, I want offline watershed preprocessing skipped during dataset prep, so that training inputs match the raw detector crops seen at edge inference.
4. As an ML engineer, I want the `< 5` rare-class merge threshold preserved, so that the 120-class label contract remains intact.
5. As an ML engineer, I want `ZooScanPreprocessor` weights saved inside every checkpoint, so that exported NCNN/ONNX models reproduce the exact learned contrast curve.
6. As an ML engineer, I want full training state persisted after every epoch (`last` and `best` checkpoints), so that 96-hour PBS jobs can resume across multiple sessions without losing progress.
7. As an ML engineer, I want a 3-epoch head-and-preprocessor warmup before unfreezing the MobileNetV4 backbone, so that random classifier gradients do not corrupt pretrained ImageNet weights.
8. As an ML engineer, I want `AdamW`, cosine LR decay, gradient clipping, and EMA weight averaging, so that validation loss converges smoothly without exploding spikes.
9. As an ML engineer, I want class-balanced loss weights (`1/sqrt(n_c)`) and mild label smoothing, so that rare marine taxa achieve strong recall without destabilizing common classes.
10. As an ML engineer, I want geometric augmentations and light Mixup (`alpha=0.2`) without CutMix, so that fine morphological appendages (antennae, setae) are never artificially severed.
11. As a marine ecologist, I want Stage 2 Binary Filter checkpoints selected by `F2-score`, so that real plankton are rarely discarded before species classification.
12. As a marine ecologist, I want Stage 3 Classifier checkpoints selected by `Macro-F1` (while logging Top-1 Accuracy and `F0.5`), so that biodiversity richness reflects all 120 classes rather than only dominant taxa.
13. As an HPC operator, I want an automated LR Range Test and resumable Optuna TPE/ASHA study on a 10% subset, so that optimal hyperparameters are discovered before launching full training.
14. As an edge deployment engineer, I want post-training HPC calibration to emit optimal Temperature (`T`) and Stage 2 probability threshold artifacts, while keeping all Pi 5 models strictly unquantized FP32.

## Implementation Decisions

- **Dataset Preparation Module:** Update the classification dataset preparation interface to accept a deterministic seed, perform `train`/`val`/`test` splitting prior to `rare_species` oversampling (applied to `train` only), and replace squashing resize with aspect-preserving letterbox padding (`LongestMaxSize` + neutral constant border padding to `224x224`). Keep the `< 5` sample merge rule for `rare_species` and skip offline watershed enhancement.
- **Classifier & Preprocessor State Contract:** Unify checkpoint serialization so that saving and loading always includes `model_state_dict`, `preprocessor_state_dict` (when embedded preprocessing is enabled), `ema_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `epoch`, and `best_metric`. Maintain backward compatibility when loading legacy backbone-only state dicts.
- **Training & Optimization Loop:** Implement two-phase transfer learning (frozen backbone for 3 warmup epochs, then full unfreeze), `AdamW` optimizer, linear warmup + cosine annealing LR schedule, `clip_grad_norm_(1.0)`, EMA weight tracking (`decay=0.9999`), class-balanced `FocalLoss` (`1/sqrt(n_c)` weights, `label_smoothing=0.05`), and `Mixup(alpha=0.2)` during training batches. Add a `--resume` flag to continue seamlessly from the latest checkpoint across PBS sessions.
- **Metrics & Checkpoint Selection:** Compute confusion-matrix-derived per-class precision, recall, `F1`, `F2`, and `F0.5` on validation epochs without external heavy dependencies. Select Stage 2 best checkpoint by validation `F2-score` and Stage 3 best checkpoint by validation `Macro-F1`, logging Top-1 Accuracy and `Macro-F0.5`.
- **HPC-Only HPO & Post-Training Calibration:** Add an optional `--lr-find` routine (1-epoch LR sweep) and sequential single-V100 resumable Optuna TPE + ASHA `--hpo` mode backed by persistent SQLite storage on a stratified 10% subset. Add a post-training calibration pass using Differential Evolution / PSO (`scipy.optimize.differential_evolution`) on HPC CPU over validation logits to export `calibration.json` (`temperature`, `stage2_threshold`, `logit_tau`) alongside FP32 weights. Disable post-training pruning by default during main training runs.

## Testing Decisions

- **Testing Philosophy:** Test external behavior at the highest module seams using tiny synthetic image directories and tensors—do not mock internal PyTorch autograd or optimizer steps.
- **Test Seams:**
  1. **Dataset Preparation Seam:** Run classification dataset prep on a small synthetic multi-class directory (including a `< 5` image rare class) and assert zero filename/content overlap between `train`, `val`, and `test`, deterministic output across two runs with the same seed, and preserved aspect ratio (letterbox borders) at `224x224`.
  2. **Checkpoint & Resume Seam:** Run 2 epochs of training on a synthetic dataset with `embed_preprocessing=True`, verify `preprocessor` `log_gamma` and `ema` states are saved and restored identically, then resume for 1 more epoch via `--resume` and verify epoch numbering and metric tracking continue cleanly.
  3. **Metrics & Calibration Seam:** Verify `F2`, `Macro-F1`, `Macro-F0.5`, and calibration JSON export on deterministic synthetic predictions/logits, and verify FP32 ONNX/NCNN export succeeds from the unified checkpoint.
- **Prior Art:** Follow the `unittest` + `tempfile.TemporaryDirectory` pattern used in existing `tests/test_onnx_export.py` and `tests/test_infer_rpi5.py`.

## Out of Scope

- Retraining or modifying the Stage 1 `YOLO26n` object detector.
- INT8 or FP16 quantization on Raspberry Pi 5 (strict unquantized FP32 NCNN remains mandatory).
- Integrating `calibration.json` into `infer_rpi5.py` edge reporting (tracked separately in Ticket `002`).
- Running Optuna or meta-heuristics on the Raspberry Pi 5 edge device.

## Further Notes

- Single PBS session walltime on Amrita HPC is `96 hours`; `--resume` and persistent Optuna SQLite storage allow multi-session continuation without lost compute.
- Ticket `002` will consume the `calibration.json` (`temperature`, `stage2_threshold`) produced by this training pipeline.
