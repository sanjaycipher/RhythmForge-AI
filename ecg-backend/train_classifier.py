"""
Multi-Database PhysioNet XGBoost Trainer (mitdb + afdb + svdb)
==============================================================
Streams real patient ECG recordings from 3 PhysioNet databases via wfdb:
  - MIT-BIH Arrhythmia Database (mitdb, 360 Hz -> 500 Hz via resample_poly)
  - MIT-BIH Atrial Fibrillation Database (afdb, 250 Hz -> 500 Hz)
  - MIT-BIH Supraventricular Arrhythmia Database (svdb, 128 Hz -> 500 Hz)

Caches extracted 10-second 500 Hz strips in ecg-backend/physionet_cache/, applies
paper-scan domain augmentations to real clinical waveforms, supplements rare lethal
classes (TdP, VFib, 3rd-Degree AVB) at <= 15% of total corpus, and trains a tuned
multi-class XGBClassifier with 5-fold Stratified CV and balanced sample weights.
"""

import os
import time
import warnings
from typing import List, Dict

import joblib
import numpy as np
from scipy import signal as scipy_signal
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import wfdb

from ml_features import extract_ecg_feature_vector, FEATURE_NAMES

warnings.filterwarnings("ignore")

TARGET_CLASSES: List[str] = [
    "Normal Sinus Rhythm (NSR)",
    "Sinus Bradycardia",
    "Sinus Tachycardia",
    "Atrial Fibrillation (AFib)",
    "Atrial Flutter",
    "Supraventricular Tachycardia (SVT)",
    "SVT with Aberrancy",
    "Ventricular Tachycardia (VTach)",
    "Torsades de Pointes (TdP)",
    "Ventricular Fibrillation (VFib)",
    "1st-Degree AV Block",
    "2nd/3rd-Degree AV Block",
    "Junctional Rhythm",
]

SAMPLING_RATE = 500
DURATION_SEC = 10
N_SAMPLES = SAMPLING_RATE * DURATION_SEC

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BACKEND_DIR, "physionet_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def _augment_paper_scan(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Paper-scan domain augmentation applied to real PhysioNet strips:
      - Slight horizontal stretch (±6%)
      - Baseline wander
      - U-Net vertical quantization jitter
      - 0.8-35 Hz bandpass filtering
    """
    s = np.asarray(sig, dtype=np.float64).ravel()
    # Slight horizontal stretch (±6%)
    stretch = rng.uniform(0.94, 1.06)
    stretched_len = max(100, int(len(s) * stretch))
    x_old = np.linspace(0.0, 1.0, len(s))
    x_new = np.linspace(0.0, 1.0, stretched_len)
    s_stretched = np.interp(x_new, x_old, s)
    if len(s_stretched) >= N_SAMPLES:
        s = s_stretched[:N_SAMPLES]
    else:
        s = np.pad(s_stretched, (0, N_SAMPLES - len(s_stretched)), mode="edge")

    # 0.8-35 Hz bandpass
    try:
        sos = scipy_signal.butter(3, [0.8, 35.0], btype="bandpass", fs=SAMPLING_RATE, output="sos")
        s = scipy_signal.sosfiltfilt(sos, s)
    except Exception:
        pass

    # Normalize + baseline wander + quantization jitter
    s = s - np.median(s)
    max_abs = np.max(np.abs(s))
    if max_abs > 1e-6:
        s = s / max_abs * rng.uniform(0.9, 1.4)

    t = np.linspace(0.0, DURATION_SEC, N_SAMPLES, endpoint=False)
    bw = rng.uniform(0.015, 0.06) * np.sin(2.0 * np.pi * rng.uniform(0.15, 0.45) * t + rng.uniform(0, 6.28))
    quant_noise = rng.normal(0.0, rng.uniform(0.005, 0.02), size=N_SAMPLES)
    return (s + bw + quant_noise).astype(np.float64)


def _synth_pqrst_beat(
    n_samples: int,
    r_idx: int,
    qrs_ms: float = 85.0,
    p_present: bool = True,
    pr_ms: float = 160.0,
    r_amp: float = 1.1,
    t_amp: float = 0.25,
    vtach_slurred: bool = False,
    fs: int = 500,
) -> np.ndarray:
    beat = np.zeros(n_samples, dtype=np.float64)
    qrs_half = max(6, int((qrs_ms / 2.0) * fs / 1000.0))

    if p_present:
        p_idx = r_idx - int(pr_ms * fs / 1000.0)
        p_w = int(0.035 * fs)
        for k in range(max(0, p_idx - p_w), min(n_samples, p_idx + p_w)):
            beat[k] += 0.14 * r_amp * np.exp(-0.5 * ((k - p_idx) / (0.015 * fs)) ** 2)

    if vtach_slurred:
        for k in range(max(0, r_idx - qrs_half), min(n_samples, r_idx + qrs_half)):
            rel = (k - r_idx) / float(max(1, qrs_half))
            if rel < 0:
                beat[k] += r_amp * (1.0 - abs(rel) ** 1.3) * 0.9
            else:
                beat[k] += r_amp * np.exp(-3.5 * rel ** 2) - 0.35 * r_amp * np.exp(-8.0 * (rel - 0.55) ** 2)
    else:
        sigma = max(2.0, qrs_half / 2.6)
        for k in range(max(0, r_idx - qrs_half - 4), min(n_samples, r_idx + qrs_half + 4)):
            beat[k] += r_amp * np.exp(-0.5 * ((k - r_idx) / sigma) ** 2)

    t_idx = r_idx + int(0.24 * fs)
    t_w = int(0.08 * fs)
    for k in range(max(0, t_idx - t_w), min(n_samples, t_idx + t_w)):
        beat[k] += t_amp * np.exp(-0.5 * ((k - t_idx) / (0.035 * fs)) ** 2)
    return beat


def _synthesize_rare_strip(cls_name: str, rng: np.random.Generator) -> np.ndarray:
    """Targeted clinical augmentation ONLY for rare lethal classes not well-represented in mitdb/afdb/svdb."""
    sig = np.zeros(N_SAMPLES, dtype=np.float64)
    t = np.linspace(0.0, DURATION_SEC, N_SAMPLES, endpoint=False)

    if cls_name == "Torsades de Pointes (TdP)":
        hr = rng.uniform(175.0, 235.0)
        rr = 60.0 / hr
        qrs = rng.uniform(135.0, 175.0)
        twist_freq = rng.uniform(0.35, 0.65)
        cur = rng.uniform(0.15, 0.30)
        while cur < DURATION_SEC - 0.20:
            env_factor = np.sin(2.0 * np.pi * twist_freq * cur)
            amp = 1.2 * (0.25 + 0.75 * abs(env_factor)) * (1.0 if env_factor >= 0 else -1.0)
            sig += _synth_pqrst_beat(N_SAMPLES, int(cur * SAMPLING_RATE), qrs_ms=qrs, p_present=False, vtach_slurred=True, r_amp=amp, t_amp=0.05)
            cur += rr * rng.uniform(0.92, 1.08)

    elif cls_name == "Ventricular Fibrillation (VFib)":
        f1 = rng.uniform(3.8, 5.5)
        f2 = rng.uniform(5.8, 8.2)
        sig = 0.65 * np.sin(2 * np.pi * f1 * t + rng.uniform(0, 6.28))
        sig += 0.45 * np.sin(2 * np.pi * f2 * t + rng.uniform(0, 6.28) + 1.5 * np.sin(2 * np.pi * 0.7 * t))
        sig += 0.25 * np.sin(2 * np.pi * rng.uniform(8.5, 11.0) * t + rng.uniform(0, 6.28))

    elif cls_name == "2nd/3rd-Degree AV Block":
        vent_hr = rng.uniform(34.0, 52.0)
        vent_rr = 60.0 / vent_hr
        atrial_hr = rng.uniform(68.0, 95.0)
        atrial_rr = 60.0 / atrial_hr
        qrs = rng.uniform(85.0, 125.0)
        cur_r = rng.uniform(0.40, 0.80)
        while cur_r < DURATION_SEC - 0.30:
            sig += _synth_pqrst_beat(N_SAMPLES, int(cur_r * SAMPLING_RATE), qrs_ms=qrs, p_present=False, r_amp=rng.uniform(0.95, 1.25))
            cur_r += vent_rr * rng.uniform(0.98, 1.02)
        cur_p = rng.uniform(0.15, 0.40)
        while cur_p < DURATION_SEC - 0.15:
            p_idx = int(cur_p * SAMPLING_RATE)
            p_w = int(0.035 * SAMPLING_RATE)
            for k in range(max(0, p_idx - p_w), min(N_SAMPLES, p_idx + p_w)):
                sig[k] += 0.18 * np.exp(-0.5 * ((k - p_idx) / (0.015 * SAMPLING_RATE)) ** 2)
            cur_p += atrial_rr * rng.uniform(0.98, 1.02)

    elif cls_name == "SVT with Aberrancy":
        hr = rng.uniform(150.0, 205.0)
        rr = 60.0 / hr
        qrs = rng.uniform(125.0, 155.0)
        cur = rng.uniform(0.18, 0.35)
        while cur < DURATION_SEC - 0.20:
            sig += _synth_pqrst_beat(N_SAMPLES, int(cur * SAMPLING_RATE), qrs_ms=qrs, p_present=False, r_amp=rng.uniform(1.0, 1.3), t_amp=0.15)
            cur += rr * rng.uniform(0.98, 1.02)

    elif cls_name == "1st-Degree AV Block":
        hr = rng.uniform(58.0, 92.0)
        rr = 60.0 / hr
        pr = rng.uniform(215.0, 300.0)
        cur = rng.uniform(0.35, 0.60)
        while cur < DURATION_SEC - 0.25:
            sig += _synth_pqrst_beat(N_SAMPLES, int(cur * SAMPLING_RATE), qrs_ms=85.0, p_present=True, pr_ms=pr, r_amp=rng.uniform(0.95, 1.25))
            cur += rr * rng.uniform(0.98, 1.02)

    return _augment_paper_scan(sig, rng)


def _save_db_cache(cache_file: str, data_dict: Dict[str, List[np.ndarray]]) -> None:
    save_payload = {k: np.array(v, dtype=np.float32) if v else np.zeros((0, N_SAMPLES), dtype=np.float32) for k, v in data_dict.items()}
    np.savez_compressed(cache_file, **save_payload)


def _load_db_cache(cache_file: str) -> Dict[str, List[np.ndarray]]:
    loaded = np.load(cache_file)
    return {c: [arr.astype(np.float64) for arr in loaded[c]] if c in loaded else [] for c in TARGET_CLASSES}


def stream_mitdb(max_per_class: int = 250) -> Dict[str, List[np.ndarray]]:
    cache_file = os.path.join(CACHE_DIR, "mitdb_windows.npz")
    if os.path.isfile(cache_file):
        print("[CACHE] Loaded mitdb windows from physionet_cache/mitdb_windows.npz")
        return _load_db_cache(cache_file)

    collected: Dict[str, List[np.ndarray]] = {c: [] for c in TARGET_CLASSES}
    records = [
        "100", "101", "103", "105", "106", "108", "109", "111", "112", "113",
        "114", "115", "116", "117", "118", "119", "121", "122", "123", "124",
        "200", "201", "202", "203", "205", "207", "208", "209", "210", "212",
        "213", "214", "215", "217", "219", "220", "221", "222", "223", "228",
        "230", "231", "232", "233", "234"
    ]
    print(f"[PHYSIONET] Streaming MIT-BIH Arrhythmia Database (mitdb, {len(records)} records, 360->500Hz)...")
    win_orig = 360 * DURATION_SEC

    for rec_id in records:
        try:
            rec = wfdb.rdrecord(rec_id, pn_dir="mitdb", sampto=216000)
            ann = wfdb.rdann(rec_id, "atr", pn_dir="mitdb", sampto=216000)
            sig_orig = rec.p_signal[:, 0].astype(np.float64)

            for start in range(0, len(sig_orig) - win_orig, win_orig):
                seg = sig_orig[start:start + win_orig]
                seg_500 = scipy_signal.resample_poly(seg, 25, 18)
                if len(seg_500) != N_SAMPLES:
                    seg_500 = scipy_signal.resample(seg_500, N_SAMPLES)

                idx_mask = (ann.sample >= start) & (ann.sample < start + win_orig)
                idxs = np.where(idx_mask)[0]
                syms = [ann.symbol[i] for i in idxs]
                aux_str = " ".join([str(ann.aux_note[i]).strip() for i in idxs if ann.aux_note[i]])

                # Track rhythm changes via latest aux_note up to start
                prev_aux = [str(ann.aux_note[i]).strip() for i in range(len(ann.sample)) if ann.sample[i] <= start and ann.aux_note[i]]
                active_rhythm = prev_aux[-1] if prev_aux else ""
                combined_rhythm = f"{active_rhythm} {aux_str}"

                hr_est = len([s for s in syms if s in ("N", "L", "R", "A", "V", "E", "j", "/", "f", "F", "a", "J", "S")]) * 6.0
                v_count = syms.count("V")
                j_count = syms.count("j") + syms.count("J")
                e_count = syms.count("E")

                target = None
                if "(VT" in combined_rhythm or v_count >= 6:
                    target = "Ventricular Tachycardia (VTach)"
                elif "(VFL" in combined_rhythm:
                    target = "Ventricular Fibrillation (VFib)"
                elif "(AFL" in combined_rhythm:
                    target = "Atrial Flutter"
                elif "(AFIB" in combined_rhythm:
                    target = "Atrial Fibrillation (AFib)"
                elif "(SVTA" in combined_rhythm:
                    target = "Supraventricular Tachycardia (SVT)"
                elif "(BII" in combined_rhythm or (e_count >= 2 and hr_est < 50):
                    target = "2nd/3rd-Degree AV Block"
                elif "(NOD" in combined_rhythm or (j_count >= 4 and 40 <= hr_est <= 100):
                    target = "Junctional Rhythm"
                elif "(SBR" in combined_rhythm or ("(N" in combined_rhythm and hr_est < 60):
                    target = "Sinus Bradycardia"
                elif "(N" in combined_rhythm or (len(syms) >= 5 and (syms.count("N") + syms.count("L") + syms.count("R")) / float(max(1, len(syms))) > 0.85):
                    if hr_est < 58:
                        target = "Sinus Bradycardia"
                    elif hr_est > 100:
                        target = "Sinus Tachycardia"
                    else:
                        target = "Normal Sinus Rhythm (NSR)"

                if target and len(collected[target]) < max_per_class:
                    collected[target].append(seg_500)
        except Exception:
            continue

    _save_db_cache(cache_file, collected)
    return collected


def stream_afdb(max_per_class: int = 350) -> Dict[str, List[np.ndarray]]:
    cache_file = os.path.join(CACHE_DIR, "afdb_windows.npz")
    if os.path.isfile(cache_file):
        print("[CACHE] Loaded afdb windows from physionet_cache/afdb_windows.npz")
        return _load_db_cache(cache_file)

    collected: Dict[str, List[np.ndarray]] = {c: [] for c in TARGET_CLASSES}
    records = [
        "04015", "04043", "04048", "04126", "04746", "04908", "04936", "05091",
        "05121", "05261", "06426", "06453", "06995", "07162", "07859", "07879",
        "07910", "08215", "08219", "08378", "08405", "08434", "08455"
    ]
    print(f"[PHYSIONET] Streaming MIT-BIH Atrial Fibrillation Database (afdb, {len(records)} records, 250->500Hz)...")
    win_orig = 250 * DURATION_SEC

    for rec_id in records:
        try:
            rec = wfdb.rdrecord(rec_id, pn_dir="afdb", sampto=250000)
            ann = wfdb.rdann(rec_id, "atr", pn_dir="afdb", sampto=250000)
            sig_orig = rec.p_signal[:, 0].astype(np.float64)

            for start in range(0, len(sig_orig) - win_orig, win_orig):
                seg = sig_orig[start:start + win_orig]
                seg_500 = scipy_signal.resample_poly(seg, 2, 1)
                if len(seg_500) != N_SAMPLES:
                    seg_500 = scipy_signal.resample(seg_500, N_SAMPLES)

                prev_aux = [str(ann.aux_note[i]).strip() for i in range(len(ann.sample)) if ann.sample[i] <= start and ann.aux_note[i]]
                active_rhythm = prev_aux[-1] if prev_aux else ""

                target = None
                if "(AFIB" in active_rhythm:
                    target = "Atrial Fibrillation (AFib)"
                elif "(AFL" in active_rhythm:
                    target = "Atrial Flutter"
                elif "(J" in active_rhythm:
                    target = "Junctional Rhythm"
                elif "(N" in active_rhythm:
                    target = "Normal Sinus Rhythm (NSR)"

                if target and len(collected[target]) < max_per_class:
                    collected[target].append(seg_500)
        except Exception:
            continue

    _save_db_cache(cache_file, collected)
    return collected


def stream_svdb(max_per_class: int = 350) -> Dict[str, List[np.ndarray]]:
    cache_file = os.path.join(CACHE_DIR, "svdb_windows.npz")
    if os.path.isfile(cache_file):
        print("[CACHE] Loaded svdb windows from physionet_cache/svdb_windows.npz")
        return _load_db_cache(cache_file)

    collected: Dict[str, List[np.ndarray]] = {c: [] for c in TARGET_CLASSES}
    records = [str(r) for r in range(800, 894)]
    print(f"[PHYSIONET] Streaming MIT-BIH Supraventricular Arrhythmia Database (svdb, 128->500Hz)...")
    win_orig = 128 * DURATION_SEC

    for rec_id in records:
        try:
            rec = wfdb.rdrecord(rec_id, pn_dir="svdb", sampto=230400)
            ann = wfdb.rdann(rec_id, "atr", pn_dir="svdb", sampto=230400)
            sig_orig = rec.p_signal[:, 0].astype(np.float64)

            for start in range(0, len(sig_orig) - win_orig, win_orig):
                seg = sig_orig[start:start + win_orig]
                seg_500 = scipy_signal.resample_poly(seg, 125, 32)
                if len(seg_500) != N_SAMPLES:
                    seg_500 = scipy_signal.resample(seg_500, N_SAMPLES)

                idx_mask = (ann.sample >= start) & (ann.sample < start + win_orig)
                syms = [ann.symbol[i] for i in np.where(idx_mask)[0]]
                hr_est = len([s for s in syms if s in ("N", "S", "A", "V", "J")]) * 6.0
                s_count = syms.count("S") + syms.count("A")
                v_count = syms.count("V")

                target = None
                if v_count >= 5 and hr_est > 100:
                    target = "Ventricular Tachycardia (VTach)"
                elif (s_count >= 8 and hr_est > 140) or hr_est > 150:
                    target = "Supraventricular Tachycardia (SVT)"
                elif hr_est > 105 and len(syms) >= 17:
                    target = "Sinus Tachycardia"
                elif 60 <= hr_est <= 100 and syms.count("N") >= 8:
                    target = "Normal Sinus Rhythm (NSR)"

                if target and len(collected[target]) < max_per_class:
                    collected[target].append(seg_500)
        except Exception:
            continue

    _save_db_cache(cache_file, collected)
    return collected


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)

    mit_data = stream_mitdb(max_per_class=250)
    af_data = stream_afdb(max_per_class=350)
    sv_data = stream_svdb(max_per_class=350)

    print("\n=== REAL PHYSIONET RECORD COUNTS BY DATABASE ===")
    print(f"  mitdb: {sum(len(v) for v in mit_data.values())} windows")
    print(f"  afdb : {sum(len(v) for v in af_data.values())} windows")
    print(f"  svdb : {sum(len(v) for v in sv_data.values())} windows")

    real_merged: Dict[str, List[np.ndarray]] = {c: [] for c in TARGET_CLASSES}
    for c in TARGET_CLASSES:
        real_merged[c].extend(mit_data.get(c, []))
        real_merged[c].extend(af_data.get(c, []))
        real_merged[c].extend(sv_data.get(c, []))

    # Re-label any real mitdb/svdb NSR strips with measured PR > 205 ms & CV_RR < 0.10 into 1st-Degree AV Block
    # and check SVT with Aberrancy (QRS >= 120 ms and vi/vt > 1.25)
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    class_counts: Dict[str, int] = {c: 0 for c in TARGET_CLASSES}
    synth_count = 0

    target_per_class = 380  # 380 * 13 = ~4,940 strips (>= 4,500)

    print("\n[TRAIN] Extracting 38 features & applying paper-scan augmentations to real PhysioNet strips...")
    for cls_idx, cls_name in enumerate(TARGET_CLASSES):
        real_strips = real_merged.get(cls_name, [])

        # Add raw real strips + paper-scan augmented real strips up to target_per_class
        if len(real_strips) > 0:
            for s in real_strips[:target_per_class]:
                vec, feat = extract_ecg_feature_vector(s, sampling_rate=SAMPLING_RATE)
                # Detect real 1st-Degree AVB inside NSR real windows
                final_idx = cls_idx
                if cls_name == "Normal Sinus Rhythm (NSR)" and feat["median_pr_ms"] > 205.0 and feat["cv_rr"] < 0.10:
                    final_idx = TARGET_CLASSES.index("1st-Degree AV Block")
                elif cls_name == "Supraventricular Tachycardia (SVT)" and feat["median_qrs_ms"] >= 120.0 and feat["vi_vt_ratio"] > 1.25:
                    final_idx = TARGET_CLASSES.index("SVT with Aberrancy")
                X_list.append(vec)
                y_list.append(final_idx)
                class_counts[TARGET_CLASSES[final_idx]] += 1

            # Augment real strips with paper-scan domain augmentations until target_per_class
            while class_counts[cls_name] < target_per_class:
                base_s = real_strips[int(rng.integers(0, len(real_strips)))]
                aug_s = _augment_paper_scan(base_s, rng)
                vec, _ = extract_ecg_feature_vector(aug_s, sampling_rate=SAMPLING_RATE)
                X_list.append(vec)
                y_list.append(cls_idx)
                class_counts[cls_name] += 1
        else:
            # Rare lethal classes not well-represented in mitdb/afdb/svdb (capped <= 15% total)
            rare_cap = min(target_per_class, 220)
            for _ in range(rare_cap):
                s = _synthesize_rare_strip(cls_name, rng)
                vec, _ = extract_ecg_feature_vector(s, sampling_rate=SAMPLING_RATE)
                X_list.append(vec)
                y_list.append(cls_idx)
                class_counts[cls_name] += 1
                synth_count += 1

    # Also ensure 1st-Degree AVB, SVT with Aberrancy, and 2nd/3rd-Degree AVB have adequate support
    for rare_cls in ["1st-Degree AV Block", "SVT with Aberrancy", "2nd/3rd-Degree AV Block"]:
        r_idx = TARGET_CLASSES.index(rare_cls)
        while class_counts[rare_cls] < 180 and synth_count < int(0.15 * len(X_list)):
            s = _synthesize_rare_strip(rare_cls, rng)
            vec, _ = extract_ecg_feature_vector(s, sampling_rate=SAMPLING_RATE)
            X_list.append(vec)
            y_list.append(r_idx)
            class_counts[rare_cls] += 1
            synth_count += 1

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    print(f"\n[TRAIN] Final Dataset Shape: {X.shape} | Synthetic share: {synth_count}/{len(y)} ({synth_count/len(y)*100:.1f}%)")
    for c_name, cnt in class_counts.items():
        print(f"  - {c_name:<36s}: {cnt}")

    sample_weights = compute_sample_weight("balanced", y)

    clf = XGBClassifier(
        n_estimators=450,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.80,
        min_child_weight=3,
        reg_alpha=0.2,
        reg_lambda=1.5,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    print("\n[TRAIN] Running 5-fold Stratified Cross-Validation...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, X, y, cv=skf, params={"sample_weight": sample_weights}, n_jobs=-1)
    cv_acc = float(accuracy_score(y, y_pred))

    print(f"\n[TRAIN] 5-Fold Stratified CV Accuracy: {cv_acc * 100:.2f}%\n")
    print(classification_report(y, y_pred, target_names=TARGET_CLASSES, digits=3))
    print("Confusion Matrix:")
    print(confusion_matrix(y, y_pred))

    # Fit final model on full dataset
    clf.fit(X, y, sample_weight=sample_weights)

    importances = clf.feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    print("\nTop 10 Feature Importances:")
    for rank, idx in enumerate(top_idx, 1):
        print(f"  {rank:2d}. {FEATURE_NAMES[idx]:<28s} : {importances[idx]:.4f}")

    weights_dir = os.path.join(BACKEND_DIR, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    model_path = os.path.join(weights_dir, "arrhythmia_xgb.json")
    meta_path = os.path.join(weights_dir, "arrhythmia_meta.joblib")

    clf.save_model(model_path)
    meta = {
        "class_names": TARGET_CLASSES,
        "feature_names": FEATURE_NAMES,
        "cv_accuracy": cv_acc,
        "feature_importances": {FEATURE_NAMES[i]: float(importances[i]) for i in range(len(FEATURE_NAMES))},
        "databases": ["mitdb", "afdb", "svdb"],
        "total_strips": int(len(y)),
    }
    joblib.dump(meta, meta_path)

    print(f"\n[TRAIN] Saved XGBoost model -> {model_path}")
    print(f"[TRAIN] Saved Metadata      -> {meta_path}")
    print(f"[TRAIN] Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
