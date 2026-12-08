"""
Model Training Script
Train YOLOv5n detector and MobileNetV3 classifier
"""

import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import argparse
import json
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from detection import YOLODetector
from classification import MobileNetClassifier, TwoStageBinaryFilter
from classification.mobilenet_classifier import compute_classification_metrics, calibrate_logits


def train_detector(data_yaml: str,
                   epochs: int = 100,
                   batch_size: int = 16,
                   device: str = 'cuda',
                   workers: int = 8,
                   amp: bool = True):
    """Train YOLO26n detector."""
    print("=" * 50)
    print("Training YOLO26n Detector")
    print("=" * 50)
    if device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Falling back to CPU.")
        device = 'cpu'
    detector = YOLODetector(device=device)
    detector.train(
        data_yaml=data_yaml,
        epochs=epochs,
        imgsz=416,
        batch_size=batch_size,
        project='runs/detect',
        name='zooplankton_yolo26n',
        workers=workers,
        amp=amp,
    )
    metrics = detector.validate(data_yaml)
    print(f"Validation metrics: mAP@0.5={metrics['map50']:.4f} mAP@0.5:0.95={metrics['map']:.4f}")
    return detector


class AlbumentationsDataset(Dataset):
    """Wraps torchvision ImageFolder to apply Albumentations transforms instead."""
    def __init__(self, root, transform=None, binary_mapping=None, class_to_idx=None):
        self.image_folder = datasets.ImageFolder(root)
        if class_to_idx is not None:
            self.image_folder.class_to_idx = class_to_idx
            self.image_folder.samples = [
                (path, class_to_idx[self.image_folder.classes[label]])
                for path, label in self.image_folder.samples
                if self.image_folder.classes[label] in class_to_idx
            ]
            self.image_folder.targets = [s[1] for s in self.image_folder.samples]
        self.transform = transform
        self.binary_mapping = binary_mapping

    def __len__(self):
        return len(self.image_folder)

    def __getitem__(self, idx):
        path, label = self.image_folder.samples[idx]
        image = cv2.imread(path)
        if image is None:
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)['image']
        if self.binary_mapping is not None:
            label = self.binary_mapping[label]
        return image, label


def _letterbox_transforms(size: int, is_train: bool, embed_preprocessing: bool = True):
    """Build aspect-preserving letterbox Albumentations pipeline."""
    ops = [
        A.LongestMaxSize(max_size=size),
        A.PadIfNeeded(min_height=size, min_width=size, border_mode=cv2.BORDER_CONSTANT, value=255),
    ]
    if is_train:
        ops.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=180, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, p=0.5),
            A.GaussNoise(std_range=(0.04, 0.22), p=0.2),
        ])
    if embed_preprocessing:
        ops.append(A.ToFloat(max_value=255.0))
    else:
        ops.append(A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    ops.append(ToTensorV2())
    return A.Compose(ops)


def _compute_inv_sqrt_weights(targets: list, num_classes: int) -> tuple:
    """Compute 1/sqrt(n_c) class weights normalized to mean 1.0 and raw class counts."""
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes).astype(np.float32)
    safe_counts = np.maximum(counts, 1.0)
    weights = 1.0 / np.sqrt(safe_counts)
    weights = weights / weights.mean()
    return torch.from_numpy(weights), counts


def train_binary_filter(
    data_dir: str,
    epochs: int = 10,
    batch_size: int = 64,
    device: str = 'cuda',
    workers: int = 8,
    amp: bool = True,
    resume_from: str = None,
):
    print("=" * 50)
    print("Training Two-Stage Binary Filter (Plankton vs Artifact)")
    print("=" * 50)

    data_path = Path(data_dir)
    mapping_file = data_path.parent / 'hierarchy.json'
    class_map_file = data_path.parent / 'class_mapping.json'

    binary_mapping = {}
    if mapping_file.exists() and class_map_file.exists():
        with open(mapping_file, 'r') as f:
            hier = json.load(f)['class_to_higher']
        train_folders = sorted([
            d.name for d in (data_path / 'train').iterdir() if d.is_dir()
        ])
        for idx, folder_name in enumerate(train_folders):
            higher = hier.get(folder_name, 'plankton')
            binary_mapping[idx] = 0 if higher == 'artifact' else 1
    else:
        print("Warning: hierarchy.json not found, skipping binary filter training.")
        return None, 0.5

    train_transform = _letterbox_transforms(128, is_train=True, embed_preprocessing=False)
    val_transform = _letterbox_transforms(128, is_train=False, embed_preprocessing=False)

    train_dataset = AlbumentationsDataset(data_path / 'train', train_transform, binary_mapping)
    val_dataset = AlbumentationsDataset(
        data_path / 'val',
        val_transform,
        binary_mapping,
        class_to_idx=train_dataset.image_folder.class_to_idx,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    model = TwoStageBinaryFilter(input_size=128, device=device)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=5e-4, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    amp_enabled = amp and device == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    best_f2 = -1.0
    start_epoch = 0
    save_path = 'models/binary_filter_best.pt'
    last_ckpt_path = 'models/binary_filter_last.pt'
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    if resume_from and Path(resume_from).exists():
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_epoch = int(ckpt['epoch']) + 1
        best_f2 = float(ckpt.get('best_f2', -1.0))
        print(f"Resumed Binary Filter from {resume_from} at epoch {start_epoch} (best_f2={best_f2:.4f})")

    best_probs, best_labels = None, None
    for epoch in range(start_epoch, epochs):
        model.model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                outputs = model.model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.model.eval()
        val_loss = 0.0
        all_probs, all_preds, all_labels = [], [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    outputs = model.model(inputs)
                    loss = criterion(outputs, labels)
                val_loss += loss.item()
                probs = torch.softmax(outputs.float(), dim=1)[:, 1].cpu().numpy()
                all_probs.append(probs)
                all_preds.append(outputs.argmax(dim=1).cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        val_loss /= max(1, len(val_loader))
        probs_np = np.concatenate(all_probs)
        preds_np = np.concatenate(all_preds)
        labels_np = np.concatenate(all_labels)
        metrics = compute_classification_metrics(preds_np, labels_np, num_classes=2)
        f2 = metrics['pos_f2']
        print(f"Binary Filter Epoch {epoch+1}/{epochs} | Val Loss: {val_loss:.4f} | Acc: {metrics['accuracy']:.1f}% | F2: {f2:.4f}")

        if f2 > best_f2:
            best_f2 = f2
            best_probs, best_labels = probs_np, labels_np
            torch.save(model.model.state_dict(), save_path)

        torch.save({
            'epoch': epoch,
            'best_f2': best_f2,
            'model_state_dict': model.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
        }, last_ckpt_path)

    best_thresh = 0.5
    if best_probs is not None and best_labels is not None:
        from scipy.optimize import differential_evolution

        def _neg_f2(params):
            t = float(params[0])
            preds = (best_probs > t).astype(np.int64)
            return -compute_classification_metrics(preds, best_labels, num_classes=2)['pos_f2']

        res = differential_evolution(_neg_f2, bounds=[(0.2, 0.8)], seed=42, maxiter=30, polish=False)
        best_thresh = round(float(res.x[0]), 4)
        print(f"Calibrated Stage 2 F2 threshold: {best_thresh} (F2={-res.fun:.4f})")

    print(f"Binary Filter training complete. Saved to {save_path}")
    return model, best_thresh


def run_lr_finder(
    data_dir: str,
    num_classes: int,
    batch_size: int = 32,
    device: str = 'cuda',
    workers: int = 8,
    embed_preprocessing: bool = True,
) -> float:
    """1-epoch exponential LR range test (1e-6 -> 1e-1) to suggest initial LR."""
    data_path = Path(data_dir)
    train_ds = AlbumentationsDataset(
        data_path / 'train',
        _letterbox_transforms(224, is_train=True, embed_preprocessing=embed_preprocessing),
    )
    actual_classes = len(train_ds.image_folder.classes)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)

    clf = MobileNetClassifier(num_classes=actual_classes, device=device, embed_preprocessing=embed_preprocessing)
    params = list(clf.model.parameters()) + (list(clf.preprocessor.parameters()) if clf.preprocessor else [])
    optimizer = torch.optim.AdamW(params, lr=1e-6, weight_decay=0.02)
    criterion = torch.nn.CrossEntropyLoss()

    num_steps = min(len(loader), 200)
    mult = (1e-1 / 1e-6) ** (1.0 / max(1, num_steps - 1))
    best_loss, best_lr, avg_loss = float('inf'), 5e-4, 0.0

    clf.model.train()
    for step, (inputs, labels) in enumerate(loader):
        if step >= num_steps:
            break
        inputs, labels = inputs.to(device), labels.to(device)
        if clf.preprocessor is not None:
            inputs = clf.preprocessor(inputs)
        optimizer.zero_grad()
        loss = criterion(clf.model(inputs), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        avg_loss = 0.9 * avg_loss + 0.1 * loss.item() if step > 0 else loss.item()
        lr = optimizer.param_groups[0]['lr']
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_lr = lr
        for pg in optimizer.param_groups:
            pg['lr'] *= mult

    suggested = round(best_lr / 5.0, 6)
    print(f"LR Range Test complete: min smoothed loss at lr={best_lr:.6f} -> suggested lr={suggested:.6f}")
    return suggested


def run_hpo(
    data_dir: str,
    num_classes: int,
    n_trials: int = 10,
    epochs: int = 5,
    batch_size: int = 32,
    device: str = 'cuda',
    workers: int = 8,
    storage: str = 'sqlite:///models/optuna_study.db',
    embed_preprocessing: bool = True,
) -> dict:
    """Resumable single-V100 Optuna TPE + ASHA hyperparameter search on a 10% stratified subset."""
    import optuna
    from torch.utils.data import Subset

    Path('models').mkdir(parents=True, exist_ok=True)
    data_path = Path(data_dir)
    train_ds = AlbumentationsDataset(
        data_path / 'train',
        _letterbox_transforms(224, is_train=True, embed_preprocessing=embed_preprocessing),
    )
    val_ds = AlbumentationsDataset(
        data_path / 'val',
        _letterbox_transforms(224, is_train=False, embed_preprocessing=embed_preprocessing),
        class_to_idx=train_ds.image_folder.class_to_idx,
    )
    actual_classes = len(train_ds.image_folder.classes)

    rng = np.random.default_rng(42)
    train_idx = rng.choice(len(train_ds), size=max(1, len(train_ds) // 10), replace=False)
    val_idx = rng.choice(len(val_ds), size=max(1, len(val_ds) // 10), replace=False)
    train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=batch_size, shuffle=False, num_workers=workers)

    def objective(trial):
        lr = trial.suggest_float('learning_rate', 1e-4, 2e-3, log=True)
        wd = trial.suggest_float('weight_decay', 1e-3, 5e-2, log=True)
        mixup = trial.suggest_float('mixup_alpha', 0.0, 0.4)
        ls = trial.suggest_float('label_smoothing', 0.0, 0.1)

        clf = MobileNetClassifier(num_classes=actual_classes, device=device, embed_preprocessing=embed_preprocessing)
        metrics = clf.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            learning_rate=lr,
            weight_decay=wd,
            warmup_epochs=1,
            head_warmup_epochs=1,
            mixup_alpha=mixup,
            label_smoothing=ls,
            use_amp=(device == 'cuda'),
        )
        return metrics['macro_f1']

    study = optuna.create_study(
        study_name='nereus_stage3_hpo',
        storage=storage,
        load_if_exists=True,
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.HyperbandPruner(),
    )
    study.optimize(objective, n_trials=n_trials)
    print(f"HPO best Macro-F1={study.best_value:.4f} params={study.best_params}")
    return study.best_params


def train_classifier(
    data_dir: str,
    num_classes: int,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 5e-4,
    weight_decay: float = 0.02,
    mixup_alpha: float = 0.2,
    label_smoothing: float = 0.05,
    device: str = 'cuda',
    workers: int = 8,
    amp: bool = True,
    embed_preprocessing: bool = True,
    resume_from: str = None,
    arch_name: str = None,
    distill_teacher_path: str = None,
    teacher_arch: str = 'swin_base_patch4_window7_224.ms_in22k_ft_in1k',
    distill_alpha: float = 0.3,
    distill_temp: float = 4.0,
):
    """Train Stage 3 Classifier (MobileNetV4 student or Swin-Base teacher) with optional online distillation."""
    is_teacher = arch_name is not None
    print("=" * 50)
    print(f"Training {'Transformer Teacher' if is_teacher else 'MobileNet Main Classifier'}")
    print("=" * 50)

    if device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Falling back to CPU.")
        device = 'cpu'

    train_transform = _letterbox_transforms(224, is_train=True, embed_preprocessing=embed_preprocessing)
    val_transform = _letterbox_transforms(224, is_train=False, embed_preprocessing=embed_preprocessing)

    print("\nLoading datasets...")
    data_path = Path(data_dir)
    train_dataset = AlbumentationsDataset(data_path / 'train', transform=train_transform)
    val_dataset = AlbumentationsDataset(
        data_path / 'val',
        transform=val_transform,
        class_to_idx=train_dataset.image_folder.class_to_idx,
    )

    actual_num_classes = len(train_dataset.image_folder.classes)
    if actual_num_classes != num_classes:
        print(f"  WARNING: --num-classes={num_classes} but found {actual_num_classes} folders on disk. Using {actual_num_classes}.")
        num_classes = actual_num_classes

    class_weights, class_counts = _compute_inv_sqrt_weights(train_dataset.image_folder.targets, num_classes)
    print(f"  Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    classifier = MobileNetClassifier(
        num_classes=num_classes,
        device=device,
        use_embeddings=True,
        embed_preprocessing=embed_preprocessing,
        arch_name=arch_name,
    )
    info = classifier.get_model_info()
    print(f"\nModel: {info['model_type']} | Classes: {info['num_classes']} | Params: {info['total_parameters']:,}")

    teacher_obj = None
    if not is_teacher and distill_teacher_path:
        print(f"Loading frozen teacher ({teacher_arch}) from: {distill_teacher_path}")
        teacher_obj = MobileNetClassifier(
            model_path=distill_teacher_path,
            num_classes=num_classes,
            device=device,
            use_embeddings=False,
            embed_preprocessing=embed_preprocessing,
            arch_name=teacher_arch,
        )

    save_path = 'models/teacher_swin_base_best.pt' if is_teacher else 'models/mobilenetv3_classifier_best.pt'
    last_ckpt_path = 'models/teacher_last.pt' if is_teacher else 'models/classifier_last.pt'
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    classifier.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        mixup_alpha=mixup_alpha,
        label_smoothing=label_smoothing,
        class_weights=class_weights,
        save_path=save_path,
        last_checkpoint_path=last_ckpt_path,
        resume_from=resume_from,
        use_amp=amp,
        checkpoint_metric='macro_f1',
        teacher=teacher_obj,
        distill_alpha=distill_alpha,
        distill_temp=distill_temp,
    )

    cal = {}
    if not is_teacher and classifier.last_val_logits is not None and classifier.last_val_labels is not None:
        cal = calibrate_logits(classifier.last_val_logits, classifier.last_val_labels, class_counts=class_counts)
        print(f"Stage 3 Calibration: {cal}")

    print(f"\nTraining completed! Best model saved to: {save_path}")
    return classifier, cal


def export_models(detector: YOLODetector, 
                 classifier: MobileNetClassifier,
                 output_dir: str = 'models/tflite'):
    """
    Export models to TFLite for edge deployment
    
    Args:
        detector: Trained detector
        classifier: Trained classifier
        output_dir: Output directory
    """
    print("\n" + "=" * 50)
    print("Exporting Models to TFLite")
    print("=" * 50)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Export detector
    print("\nExporting detector...")
    detector.export_to_tflite(
        str(output_path / 'yolov5n_detector.tflite'),
        quantize=True
    )
    
    # Export classifier
    print("\nExporting classifier...")
    classifier.export_to_tflite(
        str(output_path / 'mobilenetv3_classifier.tflite'),
        quantize=True
    )
    
    print(f"\nModels exported to: {output_path}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Zooplankton models')
    parser.add_argument('--mode', type=str, choices=['detector', 'classifier', 'both'],
                       default='both', help='Which model to train')
    parser.add_argument('--data-yaml', type=str, 
                       default='prepared_dataset/yolo/data.yaml',
                       help='Path to YOLO data.yaml')
    parser.add_argument('--classification-dir', type=str,
                       default='prepared_dataset/classification',
                       help='Path to classification dataset')
    parser.add_argument('--num-classes', type=int, default=127,
                       help='Number of classes')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to train on')
    parser.add_argument('--workers', type=int, default=8,
                       help='Number of dataloader workers')
    parser.add_argument('--no-amp', action='store_true',
                       help='Disable Automatic Mixed Precision')
    parser.add_argument('--export', action='store_true',
                       help='Export models to ONNX after training')
    parser.add_argument('--no-embed-preprocessing', action='store_true',
                       help='Disable in-model ZooScanPreprocessor (legacy behaviour)')
    parser.add_argument('--prune-ratio', type=float, default=0.0,
                       help='Fraction of classifier weights to prune after training '
                            '(0.0 = disabled, e.g. 0.3 = 30%% sparsity)')
    parser.add_argument('--prune-structured', action='store_true',
                       help='Use structured (channel) pruning instead of global L1 '
                            'unstructured pruning')
    parser.add_argument('--prune-epochs', type=int, default=5,
                       help='Fine-tuning epochs after pruning to recover accuracy')
    parser.add_argument('--prune-only', action='store_true',
                       help='Skip all training — load saved weights and run pruning + fine-tune only. '
                            'Requires models/mobilenetv3_classifier_best.pt to exist.')
    parser.add_argument('--learning-rate', type=float, default=5e-4,
                       help='Peak learning rate for AdamW')
    parser.add_argument('--weight-decay', type=float, default=0.02,
                       help='Weight decay for AdamW')
    parser.add_argument('--mixup-alpha', type=float, default=0.2,
                       help='Mixup Beta distribution alpha (0 disables Mixup)')
    parser.add_argument('--label-smoothing', type=float, default=0.05,
                       help='Label smoothing factor')
    parser.add_argument('--resume', action='store_true',
                       help='Resume Stage 2 / Stage 3 training from latest checkpoints')
    parser.add_argument('--lr-find', action='store_true',
                       help='Run 1-epoch LR range test before exiting')
    parser.add_argument('--hpo', action='store_true',
                       help='Run resumable Optuna TPE+ASHA search on a 10%% subset')
    parser.add_argument('--hpo-trials', type=int, default=10,
                       help='Number of Optuna HPO trials')
    parser.add_argument('--hpo-epochs', type=int, default=5,
                       help='Epochs per Optuna trial')
    parser.add_argument('--hpo-storage', type=str, default='sqlite:///models/optuna_study.db',
                       help='Optuna SQLite storage URI for multi-session resume')
    parser.add_argument('--teacher-arch', type=str, default=None,
                       help='Train a Transformer teacher (e.g. swin_base_patch4_window7_224.ms_in22k_ft_in1k)')
    parser.add_argument('--distill-teacher', type=str, default=None,
                       help='Path to trained teacher checkpoint for online Knowledge Distillation')
    parser.add_argument('--distill-alpha', type=float, default=0.3,
                       help='Weight on hard class-balanced loss during distillation (1-alpha on KL)')
    parser.add_argument('--distill-temp', type=float, default=4.0,
                       help='Temperature for soft teacher-student KL-divergence')
    
    args = parser.parse_args()
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Falling back to CPU.")
        args.device = 'cpu'
    
    print("=" * 50)
    print("Zooplankton Model Training")
    print("=" * 50)
    print(f"\nConfiguration:")
    print(f"  Mode: {args.mode}")
    print(f"  Device: {args.device}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    
    detector = None
    classifier = None
    embed_preprocessing = not args.no_embed_preprocessing
    
    # ── Prune-only mode: skip all training, load saved weights ─────────────
    if args.prune_only:
        print("\n" + "=" * 50)
        print("PRUNE-ONLY MODE — Loading saved classifier weights")
        print("=" * 50)
        
        # Auto-detect num_classes from disk to avoid arg mismatch
        cls_train_dir = Path(args.classification_dir) / 'train'
        if cls_train_dir.exists():
            n_on_disk = len([d for d in cls_train_dir.iterdir() if d.is_dir()])
            if n_on_disk != args.num_classes:
                print(f"  WARNING: --num-classes={args.num_classes} but found {n_on_disk} folders on disk. Using {n_on_disk}.")
                args.num_classes = n_on_disk

        saved_weights = 'models/mobilenetv3_classifier_best.pt'
        if not Path(saved_weights).exists():
            print(f"ERROR: {saved_weights} not found. Run the full training job first.")
            import sys; sys.exit(1)
        
        print(f"  Loading weights from {saved_weights} ...")
        classifier = MobileNetClassifier(
            model_path=saved_weights,
            num_classes=args.num_classes,
            device=args.device,
            embed_preprocessing=embed_preprocessing,
        )
        info = classifier.get_model_info()
        print(f"  Model: {info['model_type']}  Classes: {info['num_classes']}  Params: {info['total_parameters']:,}")
        
        if args.prune_ratio <= 0.0:
            print("ERROR: --prune-only requires --prune-ratio > 0.0")
            import sys; sys.exit(1)

    elif args.lr_find:
        run_lr_finder(
            data_dir=args.classification_dir,
            num_classes=args.num_classes,
            batch_size=args.batch_size,
            device=args.device,
            workers=args.workers,
            embed_preprocessing=embed_preprocessing,
        )
        return

    elif args.hpo:
        run_hpo(
            data_dir=args.classification_dir,
            num_classes=args.num_classes,
            n_trials=args.hpo_trials,
            epochs=args.hpo_epochs,
            batch_size=args.batch_size,
            device=args.device,
            workers=args.workers,
            storage=args.hpo_storage,
            embed_preprocessing=embed_preprocessing,
        )
        return

    else:
        # ── Normal training path ──────────────────────────────────────────────
        if args.mode in ['detector', 'both']:
            detector = train_detector(
                data_yaml=args.data_yaml,
                epochs=args.epochs,
                batch_size=args.batch_size,
                device=args.device,
                workers=args.workers,
                amp=not args.no_amp
            )

        stage2_thresh = 0.5
        if args.mode in ['classifier', 'both'] and not args.teacher_arch:
            binary_filter, stage2_thresh = train_binary_filter(
                data_dir=args.classification_dir,
                epochs=10,
                batch_size=args.batch_size * 2,
                device=args.device,
                workers=args.workers,
                amp=not args.no_amp,
                resume_from='models/binary_filter_last.pt' if args.resume else None,
            )

        cal_data = {}
        if args.mode in ['classifier', 'both']:
            resume_ckpt = None
            if args.resume:
                resume_ckpt = 'models/teacher_last.pt' if args.teacher_arch else 'models/classifier_last.pt'
            classifier, cal_data = train_classifier(
                data_dir=args.classification_dir,
                num_classes=args.num_classes,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                mixup_alpha=args.mixup_alpha,
                label_smoothing=args.label_smoothing,
                device=args.device,
                workers=args.workers,
                amp=not args.no_amp,
                embed_preprocessing=embed_preprocessing,
                resume_from=resume_ckpt,
                arch_name=args.teacher_arch,
                distill_teacher_path=args.distill_teacher,
                distill_alpha=args.distill_alpha,
                distill_temp=args.distill_temp,
            )
            if not args.teacher_arch:
                cal_data['stage2_threshold'] = stage2_thresh
                Path('models').mkdir(parents=True, exist_ok=True)
                Path('models/calibration.json').write_text(json.dumps(cal_data, indent=2))
                print(f"Saved calibration metrics → models/calibration.json")

    # ── Post-training pruning ───────────────────────────────────────────────
    if classifier is not None and args.prune_ratio > 0.0:
        print("\n" + "=" * 50)
        print(f"Pruning classifier (ratio={args.prune_ratio}, "
              f"structured={args.prune_structured})")
        print("=" * 50)

        classifier.prune(
            sparsity=args.prune_ratio,
            structured=args.prune_structured,
            make_permanent=True,
        )

        if args.prune_epochs > 0:
            # Reload data loaders for fine-tuning
            from torch.utils.data import DataLoader
            from torchvision import datasets

            data_path = Path(args.classification_dir)
            fine_transform = A.Compose([
                A.Resize(224, 224),
                A.HorizontalFlip(p=0.5),
                A.ToFloat(max_value=255.0),
                ToTensorV2(),
            ])
            val_transform = A.Compose([
                A.Resize(224, 224),
                A.ToFloat(max_value=255.0),
                ToTensorV2(),
            ])

            fine_train_ds = AlbumentationsDataset(data_path / 'train', fine_transform)
            fine_train = DataLoader(
                fine_train_ds,
                batch_size=args.batch_size, shuffle=True,
                num_workers=args.workers, pin_memory=True,
            )
            fine_val = DataLoader(
                AlbumentationsDataset(data_path / 'val', val_transform,
                                      class_to_idx=fine_train_ds.image_folder.class_to_idx),
                batch_size=args.batch_size, shuffle=False,
                num_workers=args.workers, pin_memory=True,
            )

            pruned_save = 'models/mobilenetv3_classifier_pruned.pt'
            classifier.fine_tune_pruned(
                train_loader=fine_train,
                val_loader=fine_val,
                epochs=args.prune_epochs,
                save_path=pruned_save,
            )
            print(f"Pruned model saved → {pruned_save}")

        # Print final sparsity report
        stats = classifier.get_sparsity()
        print(f"Final sparsity: {stats['achieved_sparsity']:.1%} "
              f"({stats['zero_params']:,} / {stats['total_params']:,} weights)")
    
    # Export
    if args.export and detector is not None and classifier is not None:
        print("\n" + "=" * 50)
        print("Exporting models to ONNX")
        print("=" * 50)
        Path('models/onnx').mkdir(parents=True, exist_ok=True)
        classifier.export_to_onnx('models/onnx/mobilenetv3_classifier.onnx')
        print("Note: export_to_tflite for detector requires ultralytics export()")
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print("=" * 50)


if __name__ == '__main__':
    main()
