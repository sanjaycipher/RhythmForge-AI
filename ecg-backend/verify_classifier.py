import cv2
import numpy as np
import scipy.signal as scipy_signal
import neurokit2 as nk
import wfdb.processing
from digitizer import get_digitizer

print("=" * 70)
print("TESTING TUNED CLASSIFIER ON REAL SCANS")
print("=" * 70)

digitizer = get_digitizer()

cases = [
    ("test_flutter.png", "Atrial Flutter"),
    ("test_svt.png", "Supraventricular Tachycardia (SVT)"),
    ("test_bradycardia.png", "Sinus Bradycardia"),
    ("test_vtach.png", "Ventricular Tachycardia (VTach)")
]

for filename, expected in cases:
    res = digitizer.digitize_image(cv2.imread(filename), filename, 500)
    sig = res["signal"]
    artifacts = res["artifact_windows"]
    
    # 1. Bandpass filter
    sos = scipy_signal.butter(3, [0.8, 35.0], btype="bandpass", fs=500, output="sos")
    pre_cleaned = scipy_signal.sosfiltfilt(sos, sig)
    
    # Process with NeuroKit
    signals, info = nk.ecg_process(pre_cleaned, sampling_rate=500)
    clean_signal = signals["ECG_Clean"].to_numpy() if "ECG_Clean" in signals else pre_cleaned
    raw_rpeaks = info.get("ECG_R_Peaks", np.array([]))
    
    # Pan-Tompkins
    try:
        _, pt_info = nk.ecg_peaks(pre_cleaned, sampling_rate=500, method="pantompkins1985")
        pt_peaks = pt_info.get("ECG_R_Peaks", np.array([]))
    except Exception:
        pt_peaks = np.array([])
        
    # XQRS fallback only if both nk and pt fail to find >= 3 beats
    if len(pt_peaks) < 3 and len(raw_rpeaks) < 3:
        try:
            xqrs_peaks = wfdb.processing.xqrs_detect(sig=pre_cleaned, fs=500, verbose=False)
            xqrs_peaks = np.array(xqrs_peaks)
        except Exception:
            xqrs_peaks = np.array([])
    else:
        xqrs_peaks = np.array([])
        
    candidate_peaks = pt_peaks if len(pt_peaks) >= 3 and (len(pt_peaks) > len(raw_rpeaks) or len(raw_rpeaks) < 4) else (raw_rpeaks if len(raw_rpeaks) >= 3 else xqrs_peaks)
    
    # Refractory filter (physiological limit ~220ms / 272 bpm)
    valid_rpeaks = []
    for r in candidate_peaks:
        if not valid_rpeaks:
            valid_rpeaks.append(int(r))
        else:
            prev = valid_rpeaks[-1]
            if (r - prev) / 500.0 >= 0.22:
                valid_rpeaks.append(int(r))
            else:
                if abs(clean_signal[int(r)]) > abs(clean_signal[int(prev)]):
                    valid_rpeaks[-1] = int(r)
                
    # Calculate RR intervals
    rr_sec = np.diff(valid_rpeaks) / 500.0
    med_rr = float(np.median(rr_sec))
    base_rr = float(np.median(rr_sec[rr_sec <= 1.7 * med_rr])) if len(rr_sec[rr_sec <= 1.7 * med_rr]) >= 2 else med_rr
    hr_bpm = round(60.0 / base_rr, 1) if base_rr > 0 else 70.0
    rr_std = round(float(np.std(rr_sec[rr_sec <= 1.7 * med_rr], ddof=1)), 3) if len(rr_sec[rr_sec <= 1.7 * med_rr]) > 1 else 0.0
    
    # QRS duration measurement
    q_peaks = info.get("ECG_Q_Peaks", [])
    s_peaks = info.get("ECG_S_Peaks", [])
    qs_durations = []
    for q, s in zip(q_peaks, s_peaks):
        if not np.isnan(q) and not np.isnan(s) and s > q:
            dur = (s - q) / 500.0 * 1000.0
            if 40 <= dur <= 140:
                qs_durations.append(dur)
                
    if len(qs_durations) >= max(2, int(len(valid_rpeaks) * 0.4)):
        qrs_ms = round(float(np.nanmedian(qs_durations)), 1)
    else:
        widths = []
        for r in valid_rpeaks:
            r = int(r)
            lb = max(0, r - int(0.09 * 500))
            rb = min(len(clean_signal), r + int(0.09 * 500))
            if r > lb and r < rb:
                l_min = lb + np.argmin(clean_signal[lb:r])
                r_min = r + np.argmin(clean_signal[r:rb])
                dur = (r_min - l_min) / 500.0 * 1000.0
                if 40 <= dur <= 250:
                    widths.append(dur)
        qrs_ms = round(float(np.nanmedian(widths)), 1) if widths else 85.0
    
    # Sawtooth flutter test on clean_signal
    flutter_matches = 0
    valid_segments = 0
    for i in range(len(valid_rpeaks) - 1):
        r1, r2 = int(valid_rpeaks[i]), int(valid_rpeaks[i+1])
        start = r1 + int(0.08 * 500)
        end = r2 - int(0.04 * 500)
        if end > start + int(0.20 * 500):
            valid_segments += 1
            segment = clean_signal[start:end]
            pks, _ = scipy_signal.find_peaks(segment, distance=int(0.10 * 500), prominence=0.03)
            if len(pks) >= 2:
                diffs = np.diff(pks) / 500.0
                amps = segment[pks]
                amp_var = np.std(amps) / (np.mean(amps) + 1e-6)
                if any(0.14 <= d <= 0.38 for d in diffs) and amp_var < 0.45:
                    flutter_matches += 1
    is_flutter = (valid_segments > 0 and flutter_matches / valid_segments >= 0.5)
    
    # Classification rules in strict clinical priority order
    if hr_bpm > 100 and qrs_ms >= 120 and rr_std < 0.12:
        diag = "Ventricular Tachycardia (VTach)"
    elif hr_bpm > 150 and qrs_ms < 120:
        diag = "Supraventricular Tachycardia (SVT)"
    elif is_flutter:
        diag = "Atrial Flutter"
    elif hr_bpm < 60:
        diag = "Sinus Bradycardia"
    elif 60 <= hr_bpm <= 100 and rr_std < 0.12:
        diag = "Normal Sinus Rhythm (NSR)"
    else:
        diag = "Other"
        
    passed = (diag == expected)
    status_str = "PASS [OK]" if passed else "FAIL [X]"
    print(f"{status_str} : {filename:<22} -> Got: '{diag}', Expected: '{expected}' (HR={hr_bpm}, QRS={qrs_ms}, RR_std={rr_std}, Flutter={is_flutter})")

print("=" * 70)
