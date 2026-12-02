# Ticket 002: Confidence Calibration & Unknown-Species Fallback

- **Status:** `closed`
- **Priority:** `P2` (ICE Score: `20.0`)
- **Labels:** `inference`, `edge`, `biodiversity`

## Problem
`deployment_rpi5/infer_rpi5.py` forces every biological crop into one of 120 classes even when confidence is very low, polluting Shannon/Simpson biodiversity counts.

## Acceptance Criteria
- Calibrate confidence threshold (e.g., temperature scaling on validation set).
- Fall back to `Unknown_<HigherTaxa>` using `hierarchy.json` when top-1 probability is below threshold.
- Export calibrated confidence and fallback status in `detections.csv` and `summary.json`.
