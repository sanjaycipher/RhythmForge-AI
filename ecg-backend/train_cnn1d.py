"""
SE-ResNet-1D Training & ONNX Export Pipeline (mitdb + afdb + svdb)
==================================================================
Trains SE-ResNet-1D directly on raw 500 Hz (5,000-sample) waveforms from
ecg-backend/physionet_cache/ plus balanced rare-class clinical waveforms,
with online physiological augmentations, AdamW, CosineAnnealingLR, and
Label Smoothing (0.05), exporting the best checkpoint to:
  - ecg-backend/weights/se_resnet1d_ecg.onnx
  - ecg-backend/weights/se_resnet1d_meta.json
"""

import json
import os
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from models_cnn1d import SEResNet1D, normalize_waveform_5000
from train_classifier import (
    CACHE_DIR,
    DURATION_SEC,
    N_SAMPLES,
    SAMPLING_RATE,
    TARGET_CLASSES,
    _load_db_cache,
    _synthesize_rare_strip,
    stream_afdb,
    stream_mitdb,
    stream_svdb,
)

warnings.filterwarnings("ignore")

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BACKEND_DIR, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)


class ECGWaveformDataset(Dataset):
    """5,000-sample 500 Hz ECG dataset with online physiological augmentations."""

    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False, seed: int = 42):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def _apply_online_augmentation(self, sig: np.ndarray) -> np.ndarray:
        s = sig.copy()
        # 1. Random time-shift (±250 samples)
        shift = int(self.rng.integers(-250, 251))
        if shift != 0:
            s = np.roll(s, shift)

        # 2. Random amplitude scaling (0.7x - 1.3x)
        scale = float(self.rng.uniform(0.70, 1.30))
        s = s * scale

        # 3. Random polarity inversion (covers inverted leads / U-Net polarity)
        if self.rng.random() < 0.30:
            s = -s

        # 4. Baseline wander
        if self.rng.random() < 0.70:
            t = np.linspace(0.0, DURATION_SEC, N_SAMPLES, endpoint=False, dtype=np.float32)
            bw_amp = float(self.rng.uniform(0.03, 0.15))
            bw_freq = float(self.rng.uniform(0.12, 0.45))
            bw_phase = float(self.rng.uniform(0.0, 2.0 * np.pi))
            s = s + bw_amp * np.sin(2.0 * np.pi * bw_freq * t + bw_phase).astype(np.float32)

        # 5. Gaussian noise
        if self.rng.random() < 0.75:
            noise_std = float(self.rng.uniform(0.01, 0.06))
            s = s + self.rng.normal(0.0, noise_std, size=N_SAMPLES).astype(np.float32)

        return normalize_waveform_5000(s, target_len=N_SAMPLES)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sig = self.X[idx]
        if self.augment:
            sig = self._apply_online_augmentation(sig)
        else:
            sig = normalize_waveform_5000(sig, target_len=N_SAMPLES)
        x_tensor = torch.from_numpy(sig).unsqueeze(0)  # (1, 5000)
        y_tensor = torch.tensor(self.y[idx], dtype=torch.long)
        return x_tensor, y_tensor


def build_waveform_corpus(target_per_class: int = 320) -> Tuple[np.ndarray, np.ndarray]:
    """Load cached PhysioNet strips and balance rare clinical classes."""
    rng = np.random.default_rng(42)
    mit_data = stream_mitdb(max_per_class=250)
    af_data = stream_afdb(max_per_class=350)
    sv_data = stream_svdb(max_per_class=350)

    merged: Dict[str, List[np.ndarray]] = {c: [] for c in TARGET_CLASSES}
    for c in TARGET_CLASSES:
        merged[c].extend(mit_data.get(c, []))
        merged[c].extend(af_data.get(c, []))
        merged[c].extend(sv_data.get(c, []))

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    print("\n=== CORPUS COMPOSITION BY CLASS ===")
    for cls_idx, cls_name in enumerate(TARGET_CLASSES):
        real_strips = merged.get(cls_name, [])
        cls_samples: List[np.ndarray] = []

        # Take up to target_per_class real strips
        for s in real_strips[:target_per_class]:
            cls_samples.append(normalize_waveform_5000(s, target_len=N_SAMPLES))

        # If real strips < target_per_class, fill via resampling/jitter of real strips or rare-class synthesis
        n_real = len(cls_samples)
        while len(cls_samples) < target_per_class:
            if n_real > 0:
                base = real_strips[int(rng.integers(0, n_real))]
                cls_samples.append(normalize_waveform_5000(base, target_len=N_SAMPLES))
            else:
                synth = _synthesize_rare_strip(cls_name, rng)
                cls_samples.append(normalize_waveform_5000(synth, target_len=N_SAMPLES))

        for arr in cls_samples:
            X_list.append(arr)
            y_list.append(cls_idx)

        print(f"  [{cls_idx:02d}] {cls_name:35s} -> real={n_real:3d}, total={len(cls_samples):3d}")

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SE-ResNet-1D] Training on device: {device}")

    X, y = build_waveform_corpus(target_per_class=320)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(splitter.split(X, y))

    train_ds = ECGWaveformDataset(X[train_idx], y[train_idx], augment=True, seed=42)
    val_ds = ECGWaveformDataset(X[val_idx], y[val_idx], augment=False, seed=42)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    model = SEResNet1D(num_classes=len(TARGET_CLASSES), dropout=0.25).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = -1.0
    best_macro_f1 = -1.0
    best_state = None
    best_preds = None
    best_targets = None
    ckpt_path = os.path.join(WEIGHTS_DIR, "se_resnet1d_best.pth")

    print(f"\n[TRAIN] Starting {epochs} epochs on {len(train_ds)} train / {len(val_ds)} val strips...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss += float(loss.item()) * len(yb)
        scheduler.step()
        train_loss /= max(1, len(train_ds))

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                val_preds.extend(preds.tolist())
                val_targets.extend(yb.numpy().tolist())

        val_acc = accuracy_score(val_targets, val_preds)
        macro_f1 = f1_score(val_targets, val_preds, average="macro")
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"val_acc={val_acc*100:.2f}% | macro_f1={macro_f1:.4f} | lr={lr_now:.6f}"
        )

        if val_acc > best_val_acc or (val_acc == best_val_acc and macro_f1 > best_macro_f1):
            best_val_acc = val_acc
            best_macro_f1 = macro_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, ckpt_path)
            best_preds = val_preds
            best_targets = val_targets

    print(f"\n=== BEST VALIDATION ACCURACY: {best_val_acc*100:.2f}% (Macro F1: {best_macro_f1:.4f}) ===")
    print(classification_report(best_targets, best_preds, target_names=TARGET_CLASSES, digits=3))

    # Load best checkpoint and export to ONNX
    model.load_state_dict(best_state)
    model.eval()
    model.cpu()

    onnx_path = os.path.join(WEIGHTS_DIR, "se_resnet1d_ecg.onnx")
    dummy_input = torch.randn(1, 1, N_SAMPLES, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["ecg_waveform"],
        output_names=["logits"],
        dynamic_axes={"ecg_waveform": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    # Verify ONNXRuntime inference speed and parity
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    t_inf0 = time.perf_counter()
    ort_out = sess.run(None, {"ecg_waveform": dummy_input.numpy()})[0]
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    with torch.no_grad():
        pt_out = model(dummy_input).numpy()
    max_diff = float(np.max(np.abs(ort_out - pt_out)))
    print(f"[ONNX] Exported & verified: {onnx_path} (size={os.path.getsize(onnx_path)/1024:.1f} KB)")
    print(f"[ONNX] Single-strip CPU inference: {inf_ms:.2f} ms | PyTorch-ONNX max diff: {max_diff:.2e}")

    meta_path = os.path.join(WEIGHTS_DIR, "se_resnet1d_meta.json")
    meta_payload = {
        "architecture": "SE-ResNet-1D",
        "class_names": TARGET_CLASSES,
        "num_classes": len(TARGET_CLASSES),
        "input_length": N_SAMPLES,
        "sampling_rate": SAMPLING_RATE,
        "val_accuracy": round(float(best_val_acc), 4),
        "macro_f1": round(float(best_macro_f1), 4),
        "onnx_inference_ms": round(float(inf_ms), 2),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)
    print(f"[META] Saved metadata: {meta_path}")
    print(f"[DONE] Total training + export time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
