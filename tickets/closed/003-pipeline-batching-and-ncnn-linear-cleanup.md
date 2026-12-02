# Ticket 003: Pipeline Batching & NCNN Linear Head Cleanup

- **Status:** `closed`
- **Priority:** `P3` (ICE Score: `10.0`)
- **Labels:** `performance`, `ncnn`, `cleanup`

## Problem
1. `src/pipeline/zooplankton_pipeline.py` runs `classify()` crop-by-crop instead of `classify_batch()`.
2. NCNN logs `Convolution 1d input compatibility path is deprecated` on `1x1` classifier convolutions.

## Acceptance Criteria
- Switch host pipeline loop to `classify_batch()`.
- Convert/export `1x1` classifier head as `InnerProduct` / `nn.Linear` cleanly with zero NCNN deprecation warnings.
