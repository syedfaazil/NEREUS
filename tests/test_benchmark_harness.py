import unittest
from pathlib import Path
import numpy as np
import cv2

from deployment_rpi5.benchmark_rpi5 import (
    SystemTelemetry,
    ONNXPipeline,
    run_micro_benchmarks,
    run_macro_benchmarks,
)


class TestBenchmarkHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models_dir = Path("deployment_rpi5/models")
        cls.test_images_dir = Path("deployment_rpi5/test_images")

    def test_system_telemetry(self):
        """Telemetry collector returns system stats and handles missing vcgencmd gracefully."""
        telemetry = SystemTelemetry()
        stats = telemetry.get_stats()
        self.assertIn("cpu_percent", stats)
        self.assertIn("ram_rss_mb", stats)
        self.assertIn("temperature_c", stats)
        self.assertGreaterEqual(stats["ram_rss_mb"], 0.0)

        throttled = telemetry.get_throttled_status()
        self.assertIsInstance(throttled, str)

    def test_onnx_pipeline_zero_detections_safety(self):
        """Pipeline must handle frames with zero detections gracefully without errors."""
        pipeline = ONNXPipeline(models_dir=str(self.models_dir), num_threads=2, yolo_backend="onnx")

        # Blank black image has no plankton / zero detections
        blank_img = np.zeros((640, 640, 3), dtype=np.uint8)
        result = pipeline.process_frame(blank_img, conf_thresh=0.99) # high threshold ensures 0 detections

        self.assertEqual(result["num_detections"], 0)
        self.assertEqual(result["num_biological"], 0)
        self.assertIn("stage_times_ms", result)
        self.assertIn("total_latency_ms", result)

    def test_ncnn_backend_matches_onnx_detections(self):
        """Full NCNN pipeline (YOLO + Binary Filter + MobileNet) matches ONNX predictions."""
        img = cv2.imread(str(self.test_images_dir / "sample_frame_02.jpg"))
        self.assertIsNotNone(img)

        ort_pipe = ONNXPipeline(
            models_dir=str(self.models_dir), num_threads=2, yolo_backend="onnx", classifier_backend="onnx"
        )
        ncnn_pipe = ONNXPipeline(
            models_dir=str(self.models_dir), num_threads=2, yolo_backend="ncnn", classifier_backend="ncnn"
        )

        ort_res = ort_pipe.process_frame(img)
        ncnn_res = ncnn_pipe.process_frame(img)

        self.assertEqual(ort_res["num_detections"], ncnn_res["num_detections"])
        self.assertEqual(ort_res["num_biological"], ncnn_res["num_biological"])
        self.assertGreater(ncnn_res["num_detections"], 0)
        for d_ort, d_ncnn in zip(ort_res["detections"], ncnn_res["detections"]):
            self.assertEqual(d_ort["bbox"], d_ncnn["bbox"])
            self.assertEqual(d_ort["is_plankton"], d_ncnn["is_plankton"])
            self.assertEqual(d_ort["species_class"], d_ncnn["species_class"])
            self.assertAlmostEqual(d_ort["confidence"], d_ncnn["confidence"], places=3)

    def test_run_micro_benchmarks_quick(self):
        """Micro-benchmarking runs and produces structured timing dictionaries."""
        pipeline = ONNXPipeline(models_dir=str(self.models_dir), num_threads=2, yolo_backend="auto")
        self.assertEqual(pipeline.yolo_backend, "ncnn")
        self.assertEqual(pipeline.classifier_backend, "ncnn")
        results = run_micro_benchmarks(pipeline, iterations=2, batch_sizes=[1, 2])

        self.assertIn("yolo", results)
        self.assertIn("binary_filter", results)
        self.assertIn("classifier", results)

        for model_name in ["yolo", "binary_filter", "classifier"]:
            self.assertIn("mean_ms", results[model_name][1])
            self.assertIn("fps", results[model_name][1])

    def test_run_macro_benchmarks_quick(self):
        """Macro-benchmarking runs end-to-end pipeline and breaks down stages."""
        pipeline = ONNXPipeline(models_dir=str(self.models_dir), num_threads=2, yolo_backend="auto")
        images = list(self.test_images_dir.glob("*.jpg"))[:2]
        self.assertGreaterEqual(len(images), 1)

        macro_results = run_macro_benchmarks(pipeline, images, iterations=2)
        self.assertIn("mean_total_latency_ms", macro_results)
        self.assertIn("fps", macro_results)
        self.assertIn("stage_breakdown_ms", macro_results)


if __name__ == "__main__":
    unittest.main()
