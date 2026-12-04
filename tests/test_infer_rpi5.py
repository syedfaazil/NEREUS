import csv
import json
import math
import shutil
import unittest
from pathlib import Path

from deployment_rpi5.infer_rpi5 import (
    compute_diversity_indices,
    load_class_labels,
    run_inference,
)


class TestInferRPi5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out_dir = Path("tests/scratch_infer_out")
        if cls.out_dir.exists():
            shutil.rmtree(cls.out_dir)

    @classmethod
    def tearDownClass(cls):
        if cls.out_dir.exists():
            shutil.rmtree(cls.out_dir)

    def test_compute_diversity_indices_empty_and_uniform(self):
        """Empty counts return zeros; uniform 2-species counts match exact math."""
        empty = compute_diversity_indices({})
        self.assertEqual(empty["species_richness"], 0)
        self.assertEqual(empty["shannon_index"], 0.0)
        self.assertEqual(empty["simpson_index"], 0.0)
        self.assertEqual(empty["evenness"], 0.0)
        self.assertEqual(empty["total_individuals"], 0)

        uniform = compute_diversity_indices({"Temoridae__61973": 5, "Acartiidae__61996": 5})
        self.assertEqual(uniform["species_richness"], 2)
        self.assertEqual(uniform["total_individuals"], 10)
        self.assertAlmostEqual(uniform["shannon_index"], math.log(2), places=4)
        self.assertAlmostEqual(uniform["simpson_index"], 0.5, places=4)
        self.assertAlmostEqual(uniform["evenness"], 1.0, places=4)

    def test_load_class_labels_120(self):
        """Class labels JSON loads all 120 species names cleanly."""
        labels = load_class_labels(Path("models/class_labels_120.json"))
        self.assertEqual(len(labels), 120)
        self.assertEqual(labels[0], "Acartiidae__61996")

    def test_run_inference_outputs_files_and_metrics(self):
        """End-to-end inference creates annotated image, CSVs, and biodiversity JSON."""
        summary = run_inference(
            input_path=Path("deployment_rpi5/test_images/sample_frame_02.jpg"),
            models_dir=Path("deployment_rpi5/models"),
            out_dir=self.out_dir,
            labels_path=Path("models/class_labels_120.json"),
            num_threads=2,
            save_annotated=True,
        )

        self.assertEqual(summary["total_images"], 1)
        self.assertGreater(summary["total_detections"], 0)
        self.assertIn("biodiversity", summary)
        self.assertTrue((self.out_dir / "annotated_sample_frame_02.jpg").exists())
        self.assertTrue((self.out_dir / "detections.csv").exists())
        self.assertTrue((self.out_dir / "species_counts.csv").exists())
        self.assertTrue((self.out_dir / "summary.json").exists())

        with open(self.out_dir / "detections.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), summary["total_detections"])
        self.assertIn("species_name", rows[0])

        saved_summary = json.loads((self.out_dir / "summary.json").read_text())
        self.assertEqual(saved_summary["total_biological"], summary["total_biological"])


if __name__ == "__main__":
    unittest.main()
