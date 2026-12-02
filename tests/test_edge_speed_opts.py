import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import yaml

from deployment_rpi5.benchmark_rpi5 import ONNXPipeline, _resolve_ncnn_dir
from scripts.prepare_dataset import DatasetPreparer


class TestTicket005EdgeSpeedOpts(unittest.TestCase):
    def test_binary_yolo_dataset_prep_emits_two_classes(self):
        """prepare_detection_dataset(binary_yolo=True) must emit 0=artifact, 1=plankton."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "individual_images"
            (raw_dir / "detritus__1").mkdir(parents=True)
            (raw_dir / "Calanoida__2").mkdir(parents=True)

            img = np.full((64, 64, 3), 200, dtype=np.uint8)
            for i in range(4):
                cv2.imwrite(str(raw_dir / "detritus__1" / f"det_{i}.png"), img)
                cv2.imwrite(str(raw_dir / "Calanoida__2" / f"cal_{i}.png"), img)

            prep = DatasetPreparer(root_dir=str(root), output_dir=str(root))
            prep.load_taxonomy()
            prep.prepare_detection_dataset(create_composite=False, binary_yolo=True)

            data_yaml = yaml.safe_load((prep.yolo_dir / "data.yaml").read_text())
            self.assertEqual(data_yaml["nc"], 2)
            self.assertEqual(data_yaml["names"], ["artifact", "plankton"])

            train_labels = list((prep.yolo_dir / "train" / "labels").glob("*.txt"))
            self.assertGreater(len(train_labels), 0)
            classes_seen = {int(p.read_text().strip().split()[0]) for p in train_labels}
            self.assertEqual(classes_seen, {0, 1})

    def test_two_class_yolo_bypasses_stage3_binary_filter(self):
        """ONNXPipeline must skip Stage 3 when YOLO outputs 2 classes (shape[1]==6)."""
        pipe = object.__new__(ONNXPipeline)
        pipe.yolo_imgsz = 416
        pipe.use_lcn = True
        pipe.classifier_backend = "onnx"
        pipe.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        pipe.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

        # (1, 6, 2): box0 = artifact (cls 0), box1 = plankton (cls 1)
        raw = np.zeros((1, 6, 2), dtype=np.float32)
        raw[0, :4, 0] = [100.0, 100.0, 60.0, 60.0]
        raw[0, 4, 0] = 0.90  # artifact
        raw[0, :4, 1] = [250.0, 250.0, 60.0, 60.0]
        raw[0, 5, 1] = 0.95  # plankton

        pipe.run_yolo_raw = MagicMock(return_value=raw)
        pipe.binary_sess = MagicMock()
        pipe.cls_input_name = "image"
        cls_logits = np.zeros((1, 120), dtype=np.float32)
        cls_logits[0, 7] = 5.0
        pipe.cls_sess = MagicMock()
        pipe.cls_sess.run.return_value = [cls_logits]

        frame = np.full((416, 416, 3), 240, dtype=np.uint8)
        out = pipe.process_frame(frame, conf_thresh=0.25, iou_thresh=0.45)

        self.assertEqual(out["stage_times_ms"]["stage3_binary_filter_ms"], 0.0)
        pipe.binary_sess.run.assert_not_called()
        pipe.cls_sess.run.assert_called_once()
        self.assertEqual(out["num_detections"], 2)
        self.assertEqual(out["num_biological"], 1)

    def test_precision_resolution_and_no_lcn_ablation(self):
        """_resolve_ncnn_dir handles fp32/fp16/int8 and --no-lcn runs end-to-end."""
        with tempfile.TemporaryDirectory() as tmp:
            m_dir = Path(tmp)
            (m_dir / "mobilenet_ncnn").mkdir()
            (m_dir / "mobilenet_ncnn" / "model.ncnn.param").write_text("7767517\n")
            (m_dir / "mobilenet_ncnn_fp16").mkdir()
            (m_dir / "mobilenet_ncnn_fp16" / "model.ncnn.param").write_text("7767517\n")

            self.assertEqual(_resolve_ncnn_dir(m_dir, "mobilenet_ncnn", "fp32"), m_dir / "mobilenet_ncnn")
            self.assertEqual(_resolve_ncnn_dir(m_dir, "mobilenet_ncnn", "fp16"), m_dir / "mobilenet_ncnn_fp16")
            with self.assertRaises(FileNotFoundError):
                _resolve_ncnn_dir(m_dir, "mobilenet_ncnn", "int8")

        pipe = ONNXPipeline(
            models_dir="deployment_rpi5/models",
            num_threads=2,
            precision="fp16",
            use_lcn=False,
            yolo_imgsz=416,
        )
        frame = cv2.imread("deployment_rpi5/test_images/sample_frame_02.jpg")
        res = pipe.process_frame(frame)
        self.assertGreater(res["num_detections"], 0)


if __name__ == "__main__":
    unittest.main()
