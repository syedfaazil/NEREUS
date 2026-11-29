import unittest
import os
import shutil
from pathlib import Path
import numpy as np
import torch
import onnx
import onnxruntime as ort

from scripts.export_to_onnx import (
    export_yolo,
    export_yolo_ncnn,
    export_binary_filter,
    export_binary_filter_ncnn,
    export_mobilenet,
    export_mobilenet_ncnn,
)
from src.classification import TwoStageBinaryFilter, MobileNetClassifier


class TestONNXExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = Path("tests/scratch_onnx")
        cls.test_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        if cls.test_dir.exists():
            shutil.rmtree(cls.test_dir)

    def test_export_binary_filter_parity(self):
        """Binary filter ONNX export must have dynamic batch and match PyTorch within 1e-4."""
        weights_path = Path("models/binary_filter_best.pt")
        output_onnx = self.test_dir / "binary_filter.onnx"

        # Export
        export_binary_filter(str(weights_path), str(output_onnx), input_size=128)
        self.assertTrue(output_onnx.exists())

        # Validate ONNX model
        model = onnx.load(str(output_onnx))
        onnx.checker.check_model(model)

        # PyTorch inference
        pt_filter = TwoStageBinaryFilter(model_path=str(weights_path), input_size=128, device="cpu")
        pt_filter.model.eval()

        dummy_input = torch.randn(2, 3, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            pt_out = pt_filter.model(dummy_input).numpy()

        # ONNX Runtime inference
        session = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        ort_out = session.run(None, {input_name: dummy_input.numpy()})[0]

        np.testing.assert_allclose(pt_out, ort_out, rtol=1e-3, atol=1e-4)

    def test_export_mobilenet_parity(self):
        """MobileNet ONNX export must fuse preprocessor, support dynamic batch, and match PyTorch."""
        weights_path = Path("models/mobilenetv3_classifier_best.pt")
        output_onnx = self.test_dir / "mobilenet_classifier.onnx"

        # Export
        export_mobilenet(str(weights_path), str(output_onnx), num_classes=120, input_size=224)
        self.assertTrue(output_onnx.exists())

        # Validate ONNX model
        model = onnx.load(str(output_onnx))
        onnx.checker.check_model(model)

        # PyTorch inference using full_model (fused preprocessor + backbone)
        pt_classifier = MobileNetClassifier(
            model_path=str(weights_path),
            num_classes=120,
            input_size=224,
            device="cpu",
            embed_preprocessing=True,
        )
        pt_full = pt_classifier.full_model
        pt_full.eval()

        dummy_input = torch.rand(2, 3, 224, 224, dtype=torch.float32)
        with torch.no_grad():
            pt_out = pt_full(dummy_input).numpy()

        # ONNX Runtime inference
        session = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        ort_out = session.run(None, {input_name: dummy_input.numpy()})[0]

        np.testing.assert_allclose(pt_out, ort_out, rtol=1e-3, atol=1e-4)

    def test_export_yolo_ncnn_parity(self):
        """YOLO NCNN export must produce param/bin and match ONNX FP32 within 5e-4."""
        import ncnn

        weights_path = Path("runs/detect/runs/detect/zooplankton_yolo26n/weights/best.pt")
        ncnn_dir = self.test_dir / "yolo_ncnn"
        export_yolo_ncnn(str(weights_path), str(ncnn_dir), imgsz=416)

        param_file = ncnn_dir / "model.ncnn.param"
        bin_file = ncnn_dir / "model.ncnn.bin"
        self.assertTrue(param_file.exists())
        self.assertTrue(bin_file.exists())

        x = np.random.default_rng(0).random((1, 3, 416, 416), dtype=np.float32)

        ort_sess = ort.InferenceSession("models/onnx/yolo26n_detector.onnx", providers=["CPUExecutionProvider"])
        ort_out = ort_sess.run(None, {ort_sess.get_inputs()[0].name: x})[0]

        with ncnn.Net() as net:
            net.load_param(str(param_file))
            net.load_model(str(bin_file))
            with net.create_extractor() as ex:
                ex.input(net.input_names()[0], ncnn.Mat(x[0]).clone())
                _, mat_out = ex.extract(net.output_names()[0])
                ncnn_out = np.array(mat_out)[np.newaxis, ...]

        np.testing.assert_allclose(ort_out, ncnn_out, rtol=1e-3, atol=5e-4)

    def test_export_binary_filter_ncnn_parity(self):
        """Binary filter NCNN export must match PyTorch FP32 within 1e-3."""
        import ncnn

        weights_path = Path("models/binary_filter_best.pt")
        ncnn_dir = self.test_dir / "bf_ncnn"
        export_binary_filter_ncnn(str(weights_path), str(ncnn_dir), input_size=128)

        self.assertTrue((ncnn_dir / "model.ncnn.param").exists())
        self.assertTrue((ncnn_dir / "model.ncnn.bin").exists())

        x = torch.randn(1, 3, 128, 128, dtype=torch.float32)
        pt_filter = TwoStageBinaryFilter(model_path=str(weights_path), input_size=128, device="cpu")
        pt_filter.model.eval()
        with torch.no_grad():
            pt_out = pt_filter.model(x).numpy()

        with ncnn.Net() as net:
            net.load_param(str(ncnn_dir / "model.ncnn.param"))
            net.load_model(str(ncnn_dir / "model.ncnn.bin"))
            with net.create_extractor() as ex:
                ex.input(net.input_names()[0], ncnn.Mat(np.ascontiguousarray(x[0].numpy())).clone())
                _, mat_out = ex.extract(net.output_names()[0])
                ncnn_out = np.array(mat_out)[np.newaxis, ...]

        np.testing.assert_allclose(pt_out, ncnn_out, rtol=1e-3, atol=1e-3)

    def test_export_mobilenet_ncnn_parity(self):
        """MobileNet NCNN export must match PyTorch backbone and write preprocessor_config.json."""
        import json
        import ncnn

        weights_path = Path("models/mobilenetv3_classifier_best.pt")
        ncnn_dir = self.test_dir / "cls_ncnn"
        export_mobilenet_ncnn(str(weights_path), str(ncnn_dir), num_classes=120, input_size=224)

        self.assertTrue((ncnn_dir / "model.ncnn.param").exists())
        self.assertTrue((ncnn_dir / "model.ncnn.bin").exists())
        cfg = json.loads((ncnn_dir / "preprocessor_config.json").read_text())
        self.assertIn("gamma", cfg)

        pt_cls = MobileNetClassifier(
            model_path=str(weights_path), num_classes=120, input_size=224, device="cpu", embed_preprocessing=True
        )
        pt_cls.model.eval()
        pt_cls.preprocessor.eval()

        x = torch.rand(1, 3, 224, 224, dtype=torch.float32)
        with torch.no_grad():
            x_pre = pt_cls.preprocessor(x).contiguous()
            pt_out = pt_cls.model(x_pre).numpy()

        with ncnn.Net() as net:
            net.load_param(str(ncnn_dir / "model.ncnn.param"))
            net.load_model(str(ncnn_dir / "model.ncnn.bin"))
            with net.create_extractor() as ex:
                ex.input(net.input_names()[0], ncnn.Mat(np.ascontiguousarray(x_pre[0].numpy())).clone())
                _, mat_out = ex.extract(net.output_names()[0])
                ncnn_out = np.array(mat_out)[np.newaxis, ...]

        self.assertEqual(int(np.argmax(pt_out)), int(np.argmax(ncnn_out)))
        np.testing.assert_allclose(pt_out, ncnn_out, rtol=1e-2, atol=0.5)


if __name__ == "__main__":
    unittest.main()
