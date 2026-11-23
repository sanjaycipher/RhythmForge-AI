import cv2
import numpy as np
import scipy.signal as scipy_signal
import sys
sys.path.append("ecg-backend")
from digitizer import get_digitizer
from main import compute_ecg_metrics_and_findings

digitizer = get_digitizer()

def extract_clean_row_signal(mask, target_sampling_rate=500):
    h, w = mask.shape[:2]
    # Detect horizontal lead bands
    row_sum = np.sum(mask > 0.35, axis=1)
    kernel = np.ones(int(h * 0.03)) / (h * 0.03)
    smoothed = np.convolve(row_sum, kernel, mode="same")
    pks, _ = scipy_signal.find_peaks(smoothed, distance=int(h * 0.12), prominence=np.max(smoothed) * 0.25)
    
    if len(pks) > 1:
        # In multi-row ECGs, select the clearest lead band:
        # Evaluate candidate bands to find the one with the cleanest periodic trace
        best_band_mask = None
        best_peak_count = 0
        
        # Test candidate rows (e.g. bottom rhythm strip or middle channel)
        for yc in reversed(pks):
            half_band = int(h / (len(pks) * 2.2))
            y_min = max(0, yc - half_band)
            y_max = min(h, yc + half_band)
            row_mask = mask[y_min:y_max, :]
            active_cols = np.sum(np.any(row_mask > 0.35, axis=0))
            if active_cols > w * 0.65:
                best_band_mask = row_mask
                break
        
        if best_band_mask is None:
            yc = pks[-1]
            half_band = int(h / (len(pks) * 2.2))
            best_band_mask = mask[max(0, yc - half_band):min(h, yc + half_band), :]
        active_mask = best_band_mask
    else:
        crop_top = int(h * 0.12)
        crop_bottom = int(h * 0.88)
        active_mask = mask.copy()
        active_mask[:crop_top, :] = 0
        active_mask[crop_bottom:, :] = 0
    
    raw = []
    aw_h, aw_w = active_mask.shape[:2]
    for x in range(aw_w):
        col = active_mask[:, x]
        idx = np.where(col > 0.35)[0]
        if len(idx) > 0:
            weights = col[idx]
            raw.append(float(np.sum(idx * weights) / max(1e-6, np.sum(weights))))
        else:
            raw.append(np.nan)
    arr = np.array(raw, dtype=np.float64)
    nans = np.isnan(arr)
    indices = np.arange(len(arr))
    if np.any(nans) and not np.all(nans):
        arr[nans] = np.interp(indices[nans], indices[~nans], arr[~nans])
    sig = -arr
    sig = sig - np.median(sig)
    max_abs = float(np.max(np.abs(sig)))
    if max_abs > 1e-6:
        sig = (sig / max_abs) * 1.5
    
    target_samples = target_sampling_rate * 10
    if len(sig) != target_samples:
        sig = scipy_signal.resample(sig, target_samples)
    return sig

for name in ["test_bradycardia.png", "test_svt.png", "test_flutter.png", "test_vtach.png"]:
    img = cv2.imread(name)
    upscaled = digitizer.preprocess_image_lanczos(img, target_width=2000)
    mask = digitizer.segment_trace_mask(upscaled)
    sig = extract_clean_row_signal(mask, 500)
    res = compute_ecg_metrics_and_findings(sig, 500)
    m = res["metrics"]
    diag = res["primary_diagnosis"]
    print(f"{name:22}: HR={m['heart_rate_bpm']:5.1f} | QRS={m['qrs_width_ms']:5.1f}ms | Diagnosis: {diag}")
