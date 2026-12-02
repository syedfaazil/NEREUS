from collections import defaultdict
import sys
import types
import unittest
from unittest.mock import MagicMock

import numpy as np

if "tifffile" not in sys.modules:
    sys.modules["tifffile"] = types.ModuleType("tifffile")
if "scipy" not in sys.modules:
    scipy_mod = types.ModuleType("scipy")
    scipy_mod.ndimage = types.ModuleType("scipy.ndimage")
    sys.modules["scipy"] = scipy_mod
    sys.modules["scipy.ndimage"] = scipy_mod.ndimage
if "skimage" not in sys.modules:
    sk_mod = types.ModuleType("skimage")
    sk_feat = types.ModuleType("skimage.feature")
    sk_feat.peak_local_max = lambda *a, **kw: None
    sk_seg = types.ModuleType("skimage.segmentation")
    sk_seg.watershed = lambda *a, **kw: None
    sk_mod.feature = sk_feat
    sk_mod.segmentation = sk_seg
    sys.modules["skimage"] = sk_mod
    sys.modules["skimage.feature"] = sk_feat
    sys.modules["skimage.segmentation"] = sk_seg

from src.pipeline.zooplankton_pipeline import ZooplanktonPipeline


class TestPipelineBatching(unittest.TestCase):
    def test_process_image_uses_classify_batch(self):
        """ZooplanktonPipeline.process_image must batch crops via classify_batch."""
        pipeline = object.__new__(ZooplanktonPipeline)
        pipeline.enable_preprocessing = False
        pipeline.stats = {
            "total_processed": 0,
            "total_detections": 0,
            "species_counts": defaultdict(int),
            "processing_times": [],
        }

        fake_dets = [
            {"bbox": (0, 0, 10, 10), "confidence": 0.9, "class": 0},
            {"bbox": (10, 10, 20, 20), "confidence": 0.8, "class": 0},
        ]
        fake_crops = [np.zeros((10, 10, 3), dtype=np.uint8), np.ones((10, 10, 3), dtype=np.uint8)]

        pipeline.detector = MagicMock()
        pipeline.detector.detect.return_value = (fake_dets, fake_crops)

        pipeline.classifier = MagicMock()
        pipeline.classifier.classify_batch.return_value = [[(5, 0.95)], [(12, 0.88)]]

        out = pipeline.process_image(np.zeros((32, 32, 3), dtype=np.uint8), top_k_classes=2)

        pipeline.classifier.classify_batch.assert_called_once_with(fake_crops, top_k=2)
        pipeline.classifier.classify.assert_not_called()
        self.assertEqual(out["num_detections"], 2)
        self.assertEqual(out["detections"][0]["top_species"], (5, 0.95))


if __name__ == "__main__":
    unittest.main()
