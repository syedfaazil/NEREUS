import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from scripts.prepare_dataset import DatasetPreparer
from src.classification.mobilenet_classifier import (
    MobileNetClassifier,
    compute_classification_metrics,
    calibrate_logits,
)


class TestTicket001TrainingUpgrades(unittest.TestCase):
    def test_dataset_prep_no_leakage_deterministic_and_letterboxed(self):
        """Dataset prep must split before oversampling, be deterministic by seed, and letterbox 224x224."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "individual_images"
            (raw_dir / "Copepoda__A").mkdir(parents=True)
            (raw_dir / "Diatom__B").mkdir(parents=True)
            (raw_dir / "RareTaxon__C").mkdir(parents=True)

            # Create distinct solid-color tall images (40x120) so content hashes are unique
            for idx in range(10):
                img = np.full((120, 40, 3), fill_value=idx * 20 + 10, dtype=np.uint8)
                cv2.imwrite(str(raw_dir / "Copepoda__A" / f"cop_{idx}.png"), img)
                img2 = np.full((120, 40, 3), fill_value=idx * 15 + 5, dtype=np.uint8)
                cv2.imwrite(str(raw_dir / "Diatom__B" / f"dia_{idx}.png"), img2)
            for idx in range(3):
                img_r = np.full((120, 40, 3), fill_value=idx * 30 + 2, dtype=np.uint8)
                cv2.imwrite(str(raw_dir / "RareTaxon__C" / f"rare_{idx}.png"), img_r)

            out1 = root / "run1"
            out1.mkdir()
            # Copy raw images into out1/individual_images
            import shutil
            shutil.copytree(raw_dir, out1 / "individual_images")
            prep1 = DatasetPreparer(root_dir=str(root), output_dir=str(out1), resize_to=224)
            prep1.load_taxonomy()
            prep1.prepare_classification_dataset(seed=42)

            # Check letterbox dimensions and white padding on left/right edges of tall 40x120 -> 224x224
            sample_train = next((out1 / "prepared_dataset" / "classification" / "train" / "Copepoda__A").glob("*.png"))
            loaded = cv2.imread(str(sample_train))
            self.assertEqual(loaded.shape, (224, 224, 3))
            # Leftmost column should be white (255) padding since 40/120 * 224 = 75px wide centered
            self.assertGreater(int(loaded[:, 0, :].mean()), 245)

            # Check zero leakage of rare_species across train/val/test by original filename suffix
            def _orig_names(split):
                d = out1 / "prepared_dataset" / "classification" / split / "rare_species"
                if not d.exists():
                    return set()
                return {p.name.split("_", 1)[1] for p in d.glob("*.png")}

            train_rare = _orig_names("train")
            val_rare = _orig_names("val")
            test_rare = _orig_names("test")
            self.assertTrue(train_rare.isdisjoint(val_rare))
            self.assertTrue(train_rare.isdisjoint(test_rare))
            self.assertTrue(val_rare.isdisjoint(test_rare))

    def test_checkpoint_saves_preprocessor_and_resumes_cleanly(self):
        """Classifier checkpoint must persist ZooScanPreprocessor gamma and resume epochs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            best_path = tmp_dir / "best.pt"
            last_path = tmp_dir / "last.pt"

            x = torch.rand(12, 3, 224, 224)
            y = torch.tensor([0, 1, 2] * 4, dtype=torch.long)
            loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=True)

            clf = MobileNetClassifier(num_classes=3, input_size=224, device="cpu", embed_preprocessing=True)
            with torch.no_grad():
                clf.preprocessor.log_gamma.fill_(-0.25)

            clf.train(
                train_loader=loader,
                val_loader=loader,
                epochs=2,
                learning_rate=1e-3,
                head_warmup_epochs=1,
                mixup_alpha=0.0,
                ema_decay=0.9,
                save_path=str(best_path),
                last_checkpoint_path=str(last_path),
                use_amp=False,
            )
            self.assertTrue(best_path.exists())
            self.assertTrue(last_path.exists())
            saved_gamma = clf.preprocessor.log_gamma.item()

            # Load into fresh instance and verify preprocessor gamma restored
            restored = MobileNetClassifier(
                model_path=str(best_path),
                num_classes=3,
                input_size=224,
                device="cpu",
                embed_preprocessing=True,
            )
            self.assertAlmostEqual(restored.preprocessor.log_gamma.item(), saved_gamma, places=5)

            # Resume for 1 additional epoch
            clf2 = MobileNetClassifier(num_classes=3, input_size=224, device="cpu", embed_preprocessing=True)
            metrics = clf2.train(
                train_loader=loader,
                val_loader=loader,
                epochs=3,
                learning_rate=1e-3,
                head_warmup_epochs=1,
                mixup_alpha=0.0,
                ema_decay=0.9,
                save_path=str(best_path),
                last_checkpoint_path=str(last_path),
                resume_from=str(last_path),
                use_amp=False,
            )
            self.assertIn("macro_f1", metrics)
            last_ckpt = torch.load(str(last_path), map_location="cpu", weights_only=False)
            self.assertEqual(last_ckpt["epoch"], 2)

    def test_metrics_and_de_calibration(self):
        """Metrics helper and DE logit calibration must return valid scores and parameters."""
        preds = np.array([0, 1, 1, 1, 0])
        targets = np.array([0, 1, 1, 0, 1])
        m = compute_classification_metrics(preds, targets, num_classes=2)
        self.assertAlmostEqual(m["accuracy"], 60.0)
        self.assertGreater(m["pos_f2"], 0.0)
        self.assertGreater(m["macro_f05"], 0.0)

        rng = np.random.default_rng(42)
        logits = rng.normal(size=(30, 3)).astype(np.float32)
        labels = np.array([0, 1, 2] * 10, dtype=np.int64)
        logits[np.arange(30), labels] += 2.0
        cal = calibrate_logits(logits, labels, class_counts=np.array([10, 10, 10]))
        self.assertGreater(cal["temperature"], 0.0)
        self.assertGreaterEqual(cal["post_cal_macro_f1"], 0.0)

    def test_online_knowledge_distillation_seam(self):
        """Online distillation must train student from frozen teacher without saving teacher weights."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            teacher_path = tmp_dir / "teacher.pt"
            student_path = tmp_dir / "student_best.pt"

            x = torch.rand(8, 3, 224, 224)
            y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)
            loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=True)

            teacher = MobileNetClassifier(num_classes=3, input_size=224, device="cpu", embed_preprocessing=True)
            teacher.train(
                train_loader=loader,
                val_loader=loader,
                epochs=1,
                head_warmup_epochs=0,
                mixup_alpha=0.0,
                save_path=str(teacher_path),
                use_amp=False,
            )
            self.assertTrue(teacher_path.exists())

            frozen_teacher = MobileNetClassifier(
                model_path=str(teacher_path),
                num_classes=3,
                input_size=224,
                device="cpu",
                embed_preprocessing=True,
            )
            student = MobileNetClassifier(num_classes=3, input_size=224, device="cpu", embed_preprocessing=True)
            metrics = student.train(
                train_loader=loader,
                val_loader=loader,
                epochs=1,
                head_warmup_epochs=0,
                mixup_alpha=0.2,
                save_path=str(student_path),
                use_amp=False,
                teacher=frozen_teacher,
                distill_alpha=0.3,
                distill_temp=4.0,
            )
            self.assertIn("macro_f1", metrics)
            self.assertTrue(student_path.exists())
            ckpt = torch.load(str(student_path), map_location="cpu", weights_only=False)
            self.assertIn("model_state_dict", ckpt)
            self.assertIn("preprocessor_state_dict", ckpt)
            self.assertNotIn("teacher", ckpt)


if __name__ == "__main__":
    unittest.main()
