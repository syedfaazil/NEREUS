"""
MobileNetV3 Classifier Module
Lightweight species classification for zooplankton.

Key additions over the baseline:
  - ZooScanPreprocessor: differentiable CLAHE approximation + normalization
    embedded as the first nn.Module of the model, so raw [0,1] images can
    be fed at inference time with no external OpenCV preprocessing.
  - prune(): L1 global unstructured pruning (or per-layer structured) to
    reduce weight count before edge deployment.
  - export_full_model(): exports preprocessor + backbone as one ONNX graph.
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune_utils
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from torchvision import models, transforms
from PIL import Image
import json

# ---------------------------------------------------------------------------
# Focal Loss for Class Imbalance
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    """
    Focal Loss for handling extreme class imbalance (e.g. rare species vs detritus).
    Supports optional per-class weights and label smoothing.
    """
    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        reduction: str = 'mean',
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(inputs.device) if self.weight is not None else None
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            weight=weight,
            reduction='none',
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def compute_classification_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    """Compute accuracy, Macro-F1, Macro-F2, Macro-F0.5, and binary class-1 F2."""
    preds = np.asarray(preds, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    if targets.size == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "macro_f2": 0.0, "macro_f05": 0.0, "pos_f2": 0.0}

    cm = np.bincount(targets * num_classes + preds, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp

    def _f_beta(beta: float) -> np.ndarray:
        b2 = beta * beta
        denom = (1.0 + b2) * tp + b2 * fn + fp
        return np.where(denom > 0, (1.0 + b2) * tp / denom, 0.0)

    support = cm.sum(axis=1) > 0
    f1 = _f_beta(1.0)
    f2 = _f_beta(2.0)
    f05 = _f_beta(0.5)

    acc = float((preds == targets).mean() * 100.0)
    macro_f1 = float(f1[support].mean()) if support.any() else 0.0
    macro_f2 = float(f2[support].mean()) if support.any() else 0.0
    macro_f05 = float(f05[support].mean()) if support.any() else 0.0
    pos_f2 = float(f2[1]) if num_classes >= 2 else macro_f2

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_f2": macro_f2,
        "macro_f05": macro_f05,
        "pos_f2": pos_f2,
    }


class ModelEMA:
    """Exponential Moving Average shadow weights for smoother validation convergence."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.dtype.is_floating_point
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def apply_to(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        state = model.state_dict()
        for k, v in self.shadow.items():
            if k in state:
                state[k].copy_(v)
        return backup

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device))


def calibrate_logits(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    class_counts: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Use Differential Evolution on CPU (or grid fallback if scipy is absent) to find
    optimal Temperature (T) for NLL and logit-adjustment tau for Macro-F1.
    """
    try:
        from scipy.optimize import differential_evolution
    except ImportError:
        differential_evolution = None

    logits_t = torch.from_numpy(np.asarray(val_logits, dtype=np.float32))
    labels_t = torch.from_numpy(np.asarray(val_labels, dtype=np.int64))
    num_classes = logits_t.shape[1]

    pre_preds = logits_t.argmax(dim=1).numpy()
    pre_metrics = compute_classification_metrics(pre_preds, val_labels, num_classes)

    def _nll(params):
        temp = float(params[0])
        return float(F.cross_entropy(logits_t / temp, labels_t).item())

    if differential_evolution is not None:
        res_t = differential_evolution(_nll, bounds=[(0.2, 5.0)], seed=seed, maxiter=40, polish=True)
        best_temp = float(res_t.x[0])
    else:
        grid_t = np.linspace(0.2, 5.0, 25)
        best_temp = float(min(grid_t, key=lambda t: _nll([t])))

    best_tau = 0.0
    post_macro_f1 = pre_metrics["macro_f1"]
    if class_counts is not None and len(class_counts) == num_classes:
        priors = np.maximum(np.asarray(class_counts, dtype=np.float32), 1.0)
        priors = priors / priors.sum()
        log_priors = torch.from_numpy(np.log(priors)).view(1, -1)

        def _neg_macro_f1(params):
            tau = float(params[0])
            adj = (logits_t / best_temp) - tau * log_priors
            preds = adj.argmax(dim=1).numpy()
            return -compute_classification_metrics(preds, val_labels, num_classes)["macro_f1"]

        if differential_evolution is not None:
            res_tau = differential_evolution(
                _neg_macro_f1, bounds=[(0.0, 1.5)], seed=seed, maxiter=40, polish=False
            )
            best_tau = float(res_tau.x[0])
            post_macro_f1 = float(-res_tau.fun)
        else:
            grid_tau = np.linspace(0.0, 1.5, 31)
            scores = [(_neg_macro_f1([tau]), float(tau)) for tau in grid_tau]
            best_neg, best_tau = min(scores, key=lambda x: x[0])
            post_macro_f1 = float(-best_neg)

    return {
        "temperature": round(best_temp, 4),
        "logit_tau": round(best_tau, 4),
        "pre_cal_macro_f1": round(pre_metrics["macro_f1"], 4),
        "post_cal_macro_f1": round(post_macro_f1, 4),
    }



# ---------------------------------------------------------------------------
# Differentiable preprocessing head
# ---------------------------------------------------------------------------

class ZooScanPreprocessor(nn.Module):
    """
    Differentiable in-model preprocessing head for ZooScan microscopy images.

    Approximates the offline OpenCV preprocessing as pure PyTorch ops so the
    full pipeline (preprocessing → feature extraction → classification) can be
    exported as a single ONNX/TFLite graph and fine-tuned end-to-end.

    Operations applied in forward():
      1. Local Contrast Normalization  — differentiable CLAHE approximation.
         Uses AvgPool2d to estimate local mean and variance per tile, then
         normalises and clips std to mirror CLAHE's clip-limit behaviour.
      2. Learnable gamma correction    — single scalar γ (log-parameterised,
         init = 1.0 identity). Adapts to dataset brightness distribution
         during fine-tuning.
      3. ImageNet normalisation        — fixed mean/std registered as buffers
         (not trained); required for the pretrained MobileNetV3 backbone.

    Input contract:
      FloatTensor  [B, 3, H, W]  in range [0.0, 1.0]
      (i.e. divide uint8 pixels by 255 before calling the model)
    """

    def __init__(
        self,
        lcn_kernel: int = 28,
        # tile size: CLAHE uses tileGridSize=8 on 224px → 224/8 = 28 px/tile
        clip_limit: float = 0.03,
        # normalised clip limit: CLAHE clip=2.0 on 8×8 hist → 2/(8*8)≈0.03
        imagenet_normalize: bool = True,
    ):
        super().__init__()
        self.clip_limit = clip_limit
        self.imagenet_normalize = imagenet_normalize

        # Local statistics estimators (non-trainable fixed pooling)
        # Use odd kernel (27) so same-padding = (27-1)//2 = 13 keeps output = input size
        self.lcn_kernel = 27  # closest odd number to 28 for CLAHE tile
        pad = (self.lcn_kernel - 1) // 2
        self.local_avg = nn.AvgPool2d(
            kernel_size=self.lcn_kernel, stride=1, padding=pad, count_include_pad=False
        )

        # Learnable log-gamma (exp ensures γ > 0; init 0 → γ = 1.0 identity)
        self.log_gamma = nn.Parameter(torch.zeros(1))

        # ImageNet normalisation stats — fixed buffers (not parameters)
        self.register_buffer(
            "norm_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "norm_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── 1. Local Contrast Normalization ─────────────────────────────────
        local_mean = self.local_avg(x)
        local_sq_mean = self.local_avg(x * x)
        local_var = (local_sq_mean - local_mean * local_mean).clamp(min=0.0)
        local_std = local_var.sqrt().clamp(min=self.clip_limit)
        x = (x - local_mean) / local_std
        # Squash back to [0, 1] — sigmoid is smooth and differentiable
        x = torch.sigmoid(x)

        # ── 2. Learnable gamma correction ────────────────────────────────────
        gamma = self.log_gamma.exp().clamp(0.5, 2.0)
        x = x.pow(gamma)

        # ── 3. ImageNet normalisation ────────────────────────────────────────
        if self.imagenet_normalize:
            x = (x - self.norm_mean) / self.norm_std

        return x


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class MobileNetClassifier:
    """
    MobileNetV3-Small classifier for zooplankton species identification.

    When embed_preprocessing=True (default), a ZooScanPreprocessor is stored
    as self.preprocessor and applied inside classify() / extract_embeddings().
    The inference transform then only resizes and converts to tensor — no
    external CLAHE or normalization step is needed.

    Use self.full_model for ONNX/TFLite export (preprocessor + backbone fused).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        num_classes: int = 127,
        input_size: int = 224,
        device: str = "cpu",
        use_embeddings: bool = True,
        embed_preprocessing: bool = True,
        arch_name: Optional[str] = None,
    ):
        """
        Args:
            model_path:          Path to trained model weights (.pt state dict).
            num_classes:         Number of species/genus classes.
            input_size:          Square side-length for input images (px).
            device:              Torch device string ('cpu', 'cuda').
            use_embeddings:      Return embeddings from the penultimate layer
                                 in extract_embeddings().
            embed_preprocessing: Attach ZooScanPreprocessor to the model.
                                 When True, raw [0,1] images are accepted at
                                 inference time — no external CLAHE needed.
            arch_name:           Optional timm model name (e.g. Swin-Base teacher).
        """
        self.num_classes = num_classes
        self.input_side = input_size       # scalar for resize
        self.device = device
        self.use_embeddings = use_embeddings
        self.embed_preprocessing = embed_preprocessing
        self.arch_name = arch_name or 'mobilenetv4_conv_small.e2400_r224_in1k'
        self.model_type = "Unknown"

        # Build backbone
        self.model = self._build_model()

        # Preprocessing head (registered here, not inside backbone so that
        # self.model.features / avgpool / classifier are still accessible)
        self.preprocessor: Optional[ZooScanPreprocessor] = (
            ZooScanPreprocessor() if embed_preprocessing else None
        )

        # Load weights if provided
        if model_path is not None and Path(model_path).exists():
            self._load_weights(model_path)

        self.model.to(device)
        self.model.eval()
        if self.preprocessor is not None:
            self.preprocessor.to(device)
            self.preprocessor.eval()

        # Inference transform:
        #   - embed_preprocessing=True  → just resize + to_tensor
        #     (model preprocessor handles CLAHE + normalization)
        #   - embed_preprocessing=False → resize + CLAHE + normalize
        self.transform = self._build_transform(train=False)

        # input_size kept as tuple for backward-compat with get_model_info()
        self.input_size = (input_size, input_size, 3)

        # Class names mapping
        self.class_names: Dict[int, str] = {}

    # ── Construction helpers ────────────────────────────────────────────────

    def _build_model(self) -> nn.Module:
        """Build timm backbone (MobileNetV4 default or custom teacher) or fallback to MobileNetV3-Small."""
        try:
            import timm
            model = timm.create_model(
                self.arch_name,
                pretrained=True,
                num_classes=self.num_classes
            )
            self.model_type = (
                "MobileNetV4-Conv-Small"
                if self.arch_name == 'mobilenetv4_conv_small.e2400_r224_in1k'
                else self.arch_name
            )
            return model
        except Exception as e:
            print(f"timm / {self.arch_name} load failed ({e}), falling back to MobileNetV3-Small")
            self.model_type = "MobileNetV3-Small"
            model = models.mobilenet_v3_small(weights="DEFAULT")
            model.classifier = nn.Sequential(
                nn.Linear(576, 1024),
                nn.Hardswish(),
                nn.Dropout(p=0.2),
                nn.Linear(1024, self.num_classes),
            )
            return model

    def _build_transform(self, train: bool = False) -> transforms.Compose:
        """
        Build the image transform applied before the model.

        When embed_preprocessing is True, CLAHE and normalization are handled
        by the in-model ZooScanPreprocessor, so they are omitted here.
        """
        steps = [transforms.ToPILImage()]

        if train:
            steps += [
                transforms.Resize((self.input_side, self.input_side)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        else:
            steps.append(transforms.Resize((self.input_side, self.input_side)))

        steps.append(transforms.ToTensor())  # → [0, 1] float

        if not self.embed_preprocessing:
            # Legacy path: apply CLAHE-like contrast + ImageNet normalisation
            # outside the model (original behaviour).
            steps += [
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                )
            ]

        return transforms.Compose(steps)

    def _load_weights(self, model_path: str):
        try:
            ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                self.model.load_state_dict(ckpt["model_state_dict"])
                if self.preprocessor is not None and ckpt.get("preprocessor_state_dict"):
                    self.preprocessor.load_state_dict(ckpt["preprocessor_state_dict"])
            else:
                self.model.load_state_dict(ckpt)
            print(f"Loaded weights from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load weights: {e}")

    # ── Inference ───────────────────────────────────────────────────────────

    def _preprocess_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply preprocessor (if embedded) to a batch tensor."""
        if self.preprocessor is not None:
            return self.preprocessor(tensor)
        return tensor

    def classify(self, image: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Classify a single image.

        Args:
            image: BGR or grayscale uint8 numpy array.
            top_k: Number of top predictions to return.

        Returns:
            List of (class_id, confidence) tuples ordered by confidence desc.
        """
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        tensor = self._preprocess_tensor(tensor)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs = F.softmax(outputs, dim=1)

        top_probs, top_indices = torch.topk(probs, top_k)
        return [(int(i.cpu()), float(p.cpu())) for p, i in zip(top_probs[0], top_indices[0])]

    def classify_batch(
        self,
        images: List[np.ndarray],
        batch_size: int = 16,
        top_k: int = 5,
    ) -> List[List[Tuple[int, float]]]:
        """Classify a list of images in batches."""
        all_predictions = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            batch_tensors = []
            for img in batch:
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                batch_tensors.append(self.transform(img_rgb))

            batch_tensor = torch.stack(batch_tensors).to(self.device)
            batch_tensor = self._preprocess_tensor(batch_tensor)

            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probs = F.softmax(outputs, dim=1)

            top_probs, top_indices = torch.topk(probs, top_k)
            for j in range(len(batch)):
                preds = [
                    (int(top_indices[j][k].cpu()), float(top_probs[j][k].cpu()))
                    for k in range(top_k)
                ]
                all_predictions.append(preds)

        return all_predictions

    # ── Embedding extraction ────────────────────────────────────────────────

    def extract_embeddings(self, image: np.ndarray) -> np.ndarray:
        """Extract feature embeddings from the penultimate layer."""
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        tensor = self._preprocess_tensor(tensor)

        with torch.no_grad():
            if "MobileNetV4" in self.model_type:
                embeddings = self.model.forward_head(self.model.forward_features(tensor), pre_logits=True)
            else:
                features = self.model.features(tensor)
                features = self.model.avgpool(features)
                embeddings = torch.flatten(features, 1)
                if self.use_embeddings:
                    embeddings = self.model.classifier[:3](embeddings)  # up to Dropout

        return embeddings.cpu().numpy().flatten()

    def extract_embeddings_batch(
        self, images: List[np.ndarray], batch_size: int = 16
    ) -> np.ndarray:
        """Extract embeddings for a list of images."""
        all_embeddings = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            batch_tensors = []
            for img in batch:
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                batch_tensors.append(self.transform(img_rgb))

            batch_tensor = torch.stack(batch_tensors).to(self.device)
            batch_tensor = self._preprocess_tensor(batch_tensor)

            with torch.no_grad():
                if "MobileNetV4" in self.model_type:
                    embeddings = self.model.forward_head(self.model.forward_features(batch_tensor), pre_logits=True)
                else:
                    features = self.model.features(batch_tensor)
                    features = self.model.avgpool(features)
                    embeddings = torch.flatten(features, 1)
                    if self.use_embeddings:
                        embeddings = self.model.classifier[:3](embeddings)

            all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings)

    # ── Class name helpers ──────────────────────────────────────────────────

    def set_class_names(self, class_names: Dict[int, str]):
        self.class_names = class_names

    def get_class_name(self, class_id: int) -> str:
        return self.class_names.get(class_id, f"Class_{class_id}")

    def classify_with_names(
        self, image: np.ndarray, top_k: int = 5
    ) -> List[Tuple[str, float]]:
        return [
            (self.get_class_name(cid), conf)
            for cid, conf in self.classify(image, top_k)
        ]

    def classify_hierarchical(self, image: np.ndarray, hierarchy_mapping: Dict[str, str], top_k: int = 5) -> Dict[str, List[Tuple[str, float]]]:
        """
        Classifies the image and aggregates probabilities by higher-level taxa 
        (e.g. summing Copepoda species probabilities to get a Copepoda probability).
        Provides a safe fallback for edge deployment if species confidence is low.
        """
        if not self.class_names:
            raise ValueError("class_names mapping not set")
            
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        tensor = self._preprocess_tensor(tensor)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs = F.softmax(outputs, dim=1)[0].cpu().numpy()

        # Species level
        species_probs = [(self.get_class_name(i), float(p)) for i, p in enumerate(probs)]
        species_probs.sort(key=lambda x: x[1], reverse=True)
        
        # Higher level
        higher_probs = {}
        for i, p in enumerate(probs):
            cls_name = self.get_class_name(i)
            higher_name = hierarchy_mapping.get(cls_name, "Unknown")
            higher_probs[higher_name] = higher_probs.get(higher_name, 0.0) + float(p)
            
        higher_probs_list = list(higher_probs.items())
        higher_probs_list.sort(key=lambda x: x[1], reverse=True)
        
        return {
            "species": species_probs[:top_k],
            "higher_taxa": higher_probs_list[:top_k]
        }

    # ── Pruning ─────────────────────────────────────────────────────────────

    def prune(
        self,
        sparsity: float = 0.3,
        structured: bool = False,
        make_permanent: bool = True,
    ) -> Dict:
        """
        Prune model weights to reduce computation for edge deployment.

        Two modes:
          structured=False  Global L1 unstructured pruning.
                            Zeroes out the lowest-magnitude weights across all
                            layers simultaneously.  Sparsity is exact.
                            Compressed representation requires sparse-aware
                            runtime (e.g. XNNPACK on Raspberry Pi).

          structured=True   Per-layer structured (filter) pruning.
                            Removes entire output filters with the lowest L1
                            norm, physically reducing tensor dimensions.
                            Reduces FLOPs and model size without sparse runtime.
                            Note: depthwise conv groups are left untouched to
                            avoid shape mismatches in MobileNetV3.

        Call fine_tune_pruned() after this to recover accuracy.

        Args:
            sparsity:        Fraction of weights to remove (0.0 – 1.0).
            structured:      Use structured (channel) pruning if True.
            make_permanent:  Remove masks and bake zeros into weights.
                             Required before ONNX/TFLite export.

        Returns:
            Dict with sparsity statistics.
        """
        self.model.train()  # prune needs grad-enabled mode internally

        # Collect prunable layers — skip the final classification layer so
        # output shape is preserved.
        if "MobileNetV4" in self.model_type:
            # timm models: get_classifier() returns the final Linear layer
            final_linear = self.model.get_classifier()
        else:
            final_linear = self.model.classifier[-1]
        params_to_prune = []
        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if module is final_linear:
                    continue
                # Skip depthwise convs in structured mode (groups != 1)
                if structured and isinstance(module, nn.Conv2d) and module.groups > 1:
                    continue
                params_to_prune.append((module, "weight"))

        if not params_to_prune:
            print("Warning: No prunable layers found.")
            return {}

        if structured:
            for module, _ in params_to_prune:
                if isinstance(module, nn.Conv2d):
                    prune_utils.ln_structured(
                        module, name="weight", amount=sparsity, n=1, dim=0
                    )
                else:
                    prune_utils.l1_unstructured(module, name="weight", amount=sparsity)
        else:
            prune_utils.global_unstructured(
                params_to_prune,
                pruning_method=prune_utils.L1Unstructured,
                amount=sparsity,
            )

        if make_permanent:
            for module, param in params_to_prune:
                try:
                    prune_utils.remove(module, param)
                except ValueError:
                    pass

        self.model.eval()

        # Compute achieved sparsity
        stats = self.get_sparsity()
        stats["requested_sparsity"] = sparsity
        stats["structured"] = structured

        print(
            f"Pruning complete  ({stats['achieved_sparsity']:.1%} sparsity, "
            f"mode={'structured' if structured else 'unstructured'})"
        )
        print(
            f"  {stats['zero_params']:,} / {stats['total_params']:,} "
            "backbone weights zeroed"
        )
        return stats

    def get_sparsity(self) -> Dict:
        """Return current weight sparsity statistics for the backbone."""
        total, zeros = 0, 0
        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                w = module.weight
                total += w.numel()
                zeros += int((w == 0).sum())
        sparsity = zeros / total if total > 0 else 0.0
        return {
            "total_params": total,
            "zero_params": zeros,
            "achieved_sparsity": sparsity,
        }

    # ── Training ─────────────────────────────────────────────────────────────

    def _set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze backbone while keeping classifier head and preprocessor trainable."""
        if hasattr(self.model, "get_classifier"):
            head = self.model.get_classifier()
        elif hasattr(self.model, "classifier"):
            head = self.model.classifier
        else:
            head = None

        head_params = set(head.parameters()) if head is not None else set()
        for param in self.model.parameters():
            param.requires_grad = trainable or (param in head_params)
        if self.preprocessor is not None:
            for param in self.preprocessor.parameters():
                param.requires_grad = True

    def train(
        self,
        train_loader,
        val_loader,
        epochs: int = 50,
        learning_rate: float = 5e-4,
        weight_decay: float = 0.02,
        warmup_epochs: int = 3,
        head_warmup_epochs: int = 3,
        mixup_alpha: float = 0.2,
        label_smoothing: float = 0.05,
        class_weights: Optional[torch.Tensor] = None,
        grad_clip: float = 1.0,
        ema_decay: float = 0.9999,
        save_path: Optional[str] = None,
        last_checkpoint_path: Optional[str] = None,
        resume_from: Optional[str] = None,
        use_amp: bool = True,
        checkpoint_metric: str = "macro_f1",
        teacher: Optional["MobileNetClassifier"] = None,
        distill_alpha: float = 0.3,
        distill_temp: float = 4.0,
    ) -> Dict[str, float]:
        """
        Train the classifier with two-phase transfer learning, AdamW, cosine LR,
        gradient clipping, EMA weights, Mixup, Macro-F1 checkpointing, resume support,
        and optional online Knowledge Distillation from a frozen teacher.
        """
        if teacher is not None:
            teacher.model.eval()
            for p in teacher.model.parameters():
                p.requires_grad = False
            if teacher.preprocessor is not None:
                teacher.preprocessor.eval()
                for p in teacher.preprocessor.parameters():
                    p.requires_grad = False
        params = list(self.model.parameters())
        if self.preprocessor is not None:
            params += list(self.preprocessor.parameters())

        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True

        criterion = FocalLoss(
            gamma=2.0,
            weight=class_weights,
            label_smoothing=label_smoothing,
        )
        optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)

        def _lr_lambda(ep: int) -> float:
            if warmup_epochs > 0 and ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            progress = (ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
            return 0.5 * (1.0 + np.cos(np.pi * min(1.0, max(0.0, progress))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        amp_enabled = use_amp and self.device == "cuda"
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        ema = ModelEMA(self.model, decay=ema_decay) if ema_decay > 0 else None

        start_epoch = 0
        best_metric = -1.0
        self.last_val_logits = None
        self.last_val_labels = None

        if resume_from and Path(resume_from).exists():
            ckpt = torch.load(resume_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt.get("raw_model_state_dict", ckpt["model_state_dict"]))
            if self.preprocessor is not None and ckpt.get("preprocessor_state_dict"):
                self.preprocessor.load_state_dict(ckpt["preprocessor_state_dict"])
            if ema is not None and ckpt.get("ema_state_dict"):
                ema.load_state_dict(ckpt["ema_state_dict"])
            if ckpt.get("optimizer_state_dict"):
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if ckpt.get("scheduler_state_dict"):
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_metric = float(ckpt.get("best_metric", -1.0))
            print(f"Resumed from {resume_from} at epoch {start_epoch} (best_{checkpoint_metric}={best_metric:.4f})")

        last_metrics = {"accuracy": 0.0, "macro_f1": 0.0, "macro_f05": 0.0}

        for epoch in range(start_epoch, epochs):
            self._set_backbone_trainable(epoch >= head_warmup_epochs)
            self.model.train()
            if self.preprocessor is not None:
                self.preprocessor.train()

            train_loss, train_correct, train_total = 0.0, 0, 0

            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                raw_inputs = inputs

                use_mixup = mixup_alpha > 0.0 and inputs.size(0) > 1
                if use_mixup:
                    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                    perm = torch.randperm(inputs.size(0), device=self.device)
                    raw_inputs = lam * raw_inputs + (1.0 - lam) * raw_inputs[perm]
                    targets_a, targets_b = labels, labels[perm]

                student_inputs = self.preprocessor(raw_inputs) if self.preprocessor is not None else raw_inputs

                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    outputs = self.model(student_inputs)
                    if use_mixup:
                        hard_loss = lam * criterion(outputs, targets_a) + (1.0 - lam) * criterion(outputs, targets_b)
                    else:
                        hard_loss = criterion(outputs, labels)

                    if teacher is not None:
                        with torch.no_grad():
                            t_in = teacher.preprocessor(raw_inputs) if teacher.preprocessor is not None else raw_inputs
                            teacher_logits = teacher.model(t_in)
                        t_temp = float(distill_temp)
                        kd_loss = F.kl_div(
                            F.log_softmax(outputs / t_temp, dim=1),
                            F.softmax(teacher_logits / t_temp, dim=1),
                            reduction="batchmean",
                        ) * (t_temp * t_temp)
                        loss = distill_alpha * hard_loss + (1.0 - distill_alpha) * kd_loss
                    else:
                        loss = hard_loss

                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, grad_clip)
                scaler.step(optimizer)
                scaler.update()

                if ema is not None:
                    ema.update(self.model)

                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()

            train_loss /= max(1, len(train_loader))
            train_acc = 100.0 * train_correct / max(1, train_total)
            scheduler.step()

            # ── Validation phase (using EMA weights if enabled) ─────────────
            self.model.eval()
            if self.preprocessor is not None:
                self.preprocessor.eval()
            backup_state = ema.apply_to(self.model) if ema is not None else None

            val_loss = 0.0
            all_preds, all_labels, all_logits = [], [], []

            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    if self.preprocessor is not None:
                        inputs = self.preprocessor(inputs)
                    with torch.cuda.amp.autocast(enabled=amp_enabled):
                        outputs = self.model(inputs)
                        loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    all_logits.append(outputs.float().cpu().numpy())
                    all_preds.append(outputs.argmax(dim=1).cpu().numpy())
                    all_labels.append(labels.cpu().numpy())

            val_loss /= max(1, len(val_loader))
            preds_np = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
            labels_np = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
            logits_np = np.concatenate(all_logits, axis=0) if all_logits else None

            last_metrics = compute_classification_metrics(preds_np, labels_np, self.num_classes)
            current_score = last_metrics.get(checkpoint_metric, last_metrics["macro_f1"])

            print(
                f"Epoch {epoch+1}/{epochs}  "
                f"train_loss={train_loss:.4f} acc={train_acc:.1f}%  "
                f"val_loss={val_loss:.4f} acc={last_metrics['accuracy']:.1f}% "
                f"macro_f1={last_metrics['macro_f1']:.4f} macro_f05={last_metrics['macro_f05']:.4f}"
            )
            if self.preprocessor is not None:
                gamma = self.preprocessor.log_gamma.exp().item()
                print(f"  preprocessor γ = {gamma:.4f}")

            prep_state = self.preprocessor.state_dict() if self.preprocessor is not None else None

            if save_path and current_score > best_metric:
                best_metric = current_score
                self.last_val_logits = logits_np
                self.last_val_labels = labels_np
                best_ckpt = {
                    "epoch": epoch,
                    "best_metric": best_metric,
                    "metric_name": checkpoint_metric,
                    "model_state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                    "preprocessor_state_dict": {k: v.cpu() for k, v in prep_state.items()} if prep_state else None,
                }
                torch.save(best_ckpt, save_path)
                print(f"  Saved best model ({checkpoint_metric}={best_metric:.4f}) → {save_path}")

            # Restore raw training weights after EMA validation
            if backup_state is not None:
                self.model.load_state_dict(backup_state)

            if last_checkpoint_path:
                Path(last_checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                last_ckpt = {
                    "epoch": epoch,
                    "best_metric": best_metric,
                    "metric_name": checkpoint_metric,
                    "model_state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                    "raw_model_state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                    "preprocessor_state_dict": {k: v.cpu() for k, v in prep_state.items()} if prep_state else None,
                    "ema_state_dict": ema.state_dict() if ema is not None else None,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                }
                torch.save(last_ckpt, last_checkpoint_path)

            if self.last_val_logits is None:
                self.last_val_logits = logits_np
                self.last_val_labels = labels_np

        if save_path and Path(save_path).exists():
            self._load_weights(save_path)

        self.model.eval()
        if self.preprocessor is not None:
            self.preprocessor.eval()
        return last_metrics

    def fine_tune_pruned(
        self,
        train_loader,
        val_loader,
        epochs: int = 5,
        learning_rate: float = 0.0001,
        save_path: Optional[str] = None,
    ):
        """
        Short fine-tuning pass to recover accuracy after pruning.

        Uses a low learning rate to avoid disturbing the pruning structure.
        """
        print(f"\nFine-tuning pruned model for {epochs} epochs (lr={learning_rate})...")
        self.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            learning_rate=learning_rate,
            save_path=save_path,
            use_amp=True,
        )

    # ── Export ──────────────────────────────────────────────────────────────

    @property
    def full_model(self) -> nn.Module:
        """
        Combined preprocessor + backbone as a single nn.Sequential.

        Use this for export:
          torch.onnx.export(classifier.full_model, ...)
        The exported graph accepts raw [0,1] float images and returns logits.
        """
        if self.preprocessor is not None:
            return nn.Sequential(
                OrderedDict([
                    ("preprocessor", self.preprocessor),
                    ("backbone", self.model),
                ])
            )
        return self.model

    def export_to_onnx(self, output_path: str):
        """
        Export the full model (preprocessor + backbone) to ONNX.

        The ONNX graph accepts [1, 3, H, W] float32 in [0, 1].
        Convert to TFLite via: onnx-tf / tf2onnx on the target platform.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        input_h, input_w = self.input_size[0], self.input_size[1]
        dummy = torch.randn(1, 3, input_h, input_w).to(self.device)

        full = self.full_model.eval()
        torch.onnx.export(
            full,
            dummy,
            str(output_path),
            export_params=True,
            opset_version=11,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}},
        )
        print(f"Exported ONNX → {output_path}")

    def export_to_tflite(self, output_path: str, quantize: bool = True):
        """Export via ONNX (see export_to_onnx). TFLite conversion is external."""
        onnx_path = Path(output_path).with_suffix(".onnx")
        self.export_to_onnx(str(onnx_path))
        print("Convert to TFLite with: tf2onnx or onnx-tensorflow")

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def get_model_info(self) -> Dict:
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        prep_params = (
            sum(p.numel() for p in self.preprocessor.parameters())
            if self.preprocessor is not None
            else 0
        )
        sparsity = self.get_sparsity() if "MobileNetV3" in self.model_type else {"achieved_sparsity": 0.0}
        return {
            "model_type": self.model_type,
            "num_classes": self.num_classes,
            "input_size": self.input_size,
            "device": self.device,
            "embed_preprocessing": self.embed_preprocessing,
            "preprocessor_params": prep_params,
            "total_parameters": total,
            "trainable_parameters": trainable,
            "model_size_mb": total * 4 / (1024 ** 2),
            "backbone_sparsity": f"{sparsity['achieved_sparsity']:.1%}",
        }

# ---------------------------------------------------------------------------
# Two-Stage Binary Filter
# ---------------------------------------------------------------------------
class TwoStageBinaryFilter:
    """
    Ultra-lightweight binary classifier (Plankton vs Artifact) to execute 
    BEFORE the heavy 127-class MobileNet. Maximizes edge CPU FPS by dropping garbage.
    """
    def __init__(self, model_path: Optional[str] = None, input_size: int = 128, device: str = "cpu"):
        self.device = device
        self.input_size = input_size
        
        # Tiny backbone for maximum FPS
        self.model = models.mobilenet_v3_small(weights="DEFAULT")
        self.model.classifier = nn.Sequential(
            nn.Linear(576, 128),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 2) # 0 = Artifact/Noise, 1 = Plankton
        )
        self.model.to(device)
        self.model.eval()

        if model_path and Path(model_path).exists():
            self.model.load_state_dict(torch.load(model_path, map_location=device))
            
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def is_plankton(self, image: np.ndarray, threshold: float = 0.5) -> bool:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor)
            probs = F.softmax(outputs, dim=1)
        
        # Return True if class 1 (Plankton) probability > threshold
        return float(probs[0][1].cpu()) > threshold
