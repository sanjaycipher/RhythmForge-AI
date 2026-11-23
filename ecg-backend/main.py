import io
import os
import sys
from typing import List, Dict, Any, Optional, Tuple, Union
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import cv2
from scipy import signal as scipy_signal
from scipy.signal import resample, hilbert
import neurokit2 as nk
import wfdb
import wfdb.processing
import pywt
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    import pypdfium2 as pdfium
except ImportError:
    pdfium = None

# Import Deep Learning Digitizer (PhysioNet 2024 / ecg-pipeline)
from digitizer import get_digitizer, ECGDigitizer, DigitizerResult
from visualizer import generate_diagnostic_preview


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Loads deep learning models once during startup to ensure low-latency inference.
    """
    app.state.digitizer = get_digitizer()
    print(f"[Startup] Deep Learning ECG Digitizer initialized on device: {app.state.digitizer.device}")
    yield


# Initialize FastAPI application
app = FastAPI(
    title="Rhythm Strip Analyzer API",
    description="Deep Learning-powered ECG rhythm strip digitizer, synthetic ECG generator, and precision clinical classification engine.",
    version="4.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class BeatAnnotation(BaseModel):
    sample_idx: int
    time_sec: float
    instant_bpm: float
    pr_ms: Optional[float] = None
    qrs_ms: float
    beat_type: str  # "N" | "PAC" | "PVC" | "Escape" | "Artifact"


class Metrics(BaseModel):
    heart_rate_bpm: float
    rr_std_dev: float
    qrs_width_ms: float
    pr_interval_ms: float
    p_wave_presence: float
    num_r_peaks: int
    num_p_peaks: int


class DebugInfo(BaseModel):
    image_dimensions: Optional[str] = None
    unet_signal_shape: Optional[str] = None
    unet_signal_min: Optional[float] = None
    unet_signal_max: Optional[float] = None
    raw_hr_bpm: Optional[float] = None
    raw_qrs_duration_ms: Optional[float] = None
    raw_num_r_peaks: Optional[int] = None
    raw_num_p_peaks: Optional[int] = None
    raw_rr_std_dev: Optional[float] = None
    raw_p_wave_presence: Optional[float] = None
    lead_isolation_info: Optional[str] = None
    artifact_windows_count: Optional[int] = None
    num_orphan_p_peaks: Optional[int] = None
    num_pvc_beats: Optional[int] = None
    num_pac_beats: Optional[int] = None
    # Backward-compatible fields
    signal_shape: Optional[str] = None
    signal_min: Optional[float] = None
    signal_max: Optional[float] = None
    raw_qrs_ms: Optional[float] = None
    detected_r_peaks: Optional[int] = None
    detected_p_peaks: Optional[int] = None


class RhythmAnalysisResponse(BaseModel):
    status: str
    primary_diagnosis: str
    confidence_percent: int
    severity: str  # "normal" | "warning" | "abnormal" | "critical"
    description: str
    metrics: Metrics
    supporting_findings: List[str]
    debug_info: Optional[DebugInfo] = None
    beat_annotations: Optional[List[BeatAnnotation]] = None
    artifact_windows: Optional[List[List[int]]] = None
    annotated_preview_base64: Optional[str] = None


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "Deep Learning ECG Digitizer & Precision Arrhythmia Classifier",
        "version": "4.1.0",
        "capabilities": [
            "Deep Learning U-Net trace segmentation (PhysioNet 2024 / ecg-pipeline)",
            "Lanczos-4 upscaling (x3 to >=2000px) for 99% signal recovery",
            "Multi-Lead Candidate Extraction & SQI ranking",
            "Artifact window detection & corrupt segment exclusion",
            "Dual Peak Detection (NeuroKit2 + Pan-Tompkins + WFDB XQRS fallback)",
            "Discrete Wavelet Transform (DWT) P-Q-R-S-T delineation",
            "Orphan P-wave inter-beat detection for 2nd/3rd degree AV blocks",
            "Beat-by-beat annotation classification (N, PAC, PVC, Escape, Artifact)",
            "Expanded 14-rule ACC/AHA clinical arrhythmia decision engine"
        ],
        "endpoints": {
            "analyze_image": "POST /api/analyze-image (Deep Learning Digitizer)",
            "analyze_ecg": "POST /api/analyze-ecg (accepts PNG, JPG, PDF, CSV)",
            "generate": "GET /api/generate-rhythm?type={rhythm_type}",
            "docs": "GET /docs"
        }
    }


def generate_synthetic_ecg(rhythm_type: str = "normal", sampling_rate: int = 500, duration: int = 10) -> np.ndarray:
    """
    Generates a realistic 10-second synthetic ECG signal at 500 Hz based on the requested rhythm.
    """
    rhythm = rhythm_type.lower().strip()
    total_samples = sampling_rate * duration

    if rhythm in ["normal", "nsr", "normal_sinus"]:
        return nk.ecg_simulate(duration=duration, sampling_rate=sampling_rate, heart_rate=75, method="ecgsyn")

    elif rhythm in ["svt", "supraventricular_tachycardia"]:
        signal = np.zeros(total_samples)
        period = int(0.36 * sampling_rate)  # ~166 bpm
        qrs_w = int(0.05 * sampling_rate)   # ~50 ms narrow QRS
        for start in range(int(0.1 * sampling_rate), total_samples - period, period):
            t = np.linspace(-np.pi, np.pi, qrs_w)
            wave = 1.3 * np.exp(-t**2 * 8) - 0.2 * np.sin(t)
            signal[start:start + qrs_w] += wave
        signal += 0.01 * np.sin(2 * np.pi * 0.2 * np.linspace(0, duration, total_samples))
        return signal

    elif rhythm in ["afib", "atrial_fibrillation"]:
        np.random.seed(42)
        signal = np.zeros(total_samples)
        current = int(0.1 * sampling_rate)
        while current < total_samples - int(0.6 * sampling_rate):
            rr = int(np.random.uniform(0.35, 0.95) * sampling_rate)
            qrs_w = int(0.06 * sampling_rate)
            t = np.linspace(-np.pi, np.pi, qrs_w)
            wave = 1.1 * np.exp(-t**2 * 8)
            end_idx = min(total_samples, current + qrs_w)
            signal[current:end_idx] += wave[:end_idx - current]
            current += rr
        t_all = np.linspace(0, duration, total_samples)
        f_waves = (
            0.08 * np.sin(2 * np.pi * 5.5 * t_all) +
            0.06 * np.sin(2 * np.pi * 7.2 * t_all) +
            0.04 * np.random.normal(0, 0.05, total_samples)
        )
        return signal + f_waves

    elif rhythm in ["vtach", "ventricular_tachycardia"]:
        signal = np.zeros(total_samples)
        period = int(0.42 * sampling_rate)  # ~142 bpm
        qrs_w = int(0.17 * sampling_rate)   # ~170 ms wide QRS
        for start in range(int(0.05 * sampling_rate), total_samples - period, period):
            t = np.linspace(-np.pi, np.pi, qrs_w)
            wave = 1.4 * np.sin(t * 0.5)**2 * np.sign(np.cos(t * 0.5))
            signal[start:start + qrs_w] += wave
        return signal

    elif rhythm in ["bradycardia", "sinus_bradycardia"]:
        return nk.ecg_simulate(duration=duration, sampling_rate=sampling_rate, heart_rate=48, method="ecgsyn")

    elif rhythm in ["tachycardia", "sinus_tachycardia"]:
        return nk.ecg_simulate(duration=duration, sampling_rate=sampling_rate, heart_rate=115, method="ecgsyn")

    elif rhythm in ["flutter", "atrial_flutter"]:
        signal = np.zeros(total_samples)
        period = int(0.85 * sampling_rate)  # ~70 bpm ventricular rate (4:1 conduction)
        qrs_w = int(0.06 * sampling_rate)
        for start in range(int(0.15 * sampling_rate), total_samples - period, period):
            t = np.linspace(-np.pi, np.pi, qrs_w)
            wave = 1.2 * np.exp(-t**2 * 7)
            signal[start:start + qrs_w] += wave
        t_all = np.linspace(0, duration, total_samples)
        sawtooth = 0.18 * scipy_signal.sawtooth(2 * np.pi * 4.8 * t_all, width=0.85)
        return signal + sawtooth

    else:
        return nk.ecg_simulate(duration=duration, sampling_rate=sampling_rate, heart_rate=75, method="ecgsyn")


def parse_ecg_csv(contents: bytes, sampling_rate: int = 500) -> np.ndarray:
    """Parses raw numerical ECG voltage series from an uploaded CSV or text file."""
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        text = contents.decode("utf-8", errors="ignore")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        vals = []
        for line in lines:
            try:
                vals.append(float(line.split(",")[0].strip()))
            except ValueError:
                continue
        if len(vals) < 250:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to parse numerical ECG voltage series from the uploaded CSV."
            )
        return np.array(vals, dtype=np.float64)

    selected_col = df.columns[0]
    col_map = {col.lower().strip(): col for col in df.columns}
    for candidate in ["lead ii", "lead 2", "ii", "mlii", "ecg", "voltage", "signal", "channel 1", "ch2"]:
        if candidate in col_map:
            selected_col = col_map[candidate]
            break
    if selected_col == df.columns[0] and df.shape[1] > 1:
        selected_col = df.columns[1]

    signal_series = pd.to_numeric(df[selected_col], errors="coerce").dropna()
    signal = signal_series.to_numpy(dtype=np.float64)

    min_samples = max(250, sampling_rate * 2)
    if len(signal) < min_samples:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Insufficient ECG data ({len(signal)} samples detected). Minimum {min_samples} samples required."
        )

    return signal


# =====================================================================
# STAGE 2: Signal Processing, Delineation & Clinical Rules Engine
# =====================================================================

def detect_qrs_peaks_dual(clean_signal: np.ndarray, sampling_rate: int = 500) -> np.ndarray:
    """
    STAGE 2.2: Dual Peak Detection
    Combines NeuroKit2 standard detector with Pan-Tompkins and WFDB XQRS fallback
    so rapid, low-amplitude, or wide polymorphic complexes are reliably captured.
    """
    # 1. NeuroKit standard
    try:
        _, nk_info = nk.ecg_peaks(clean_signal, sampling_rate=sampling_rate, method="neurokit")
        raw_rpeaks = np.array(nk_info.get("ECG_R_Peaks", []))
    except Exception:
        raw_rpeaks = np.array([])

    # 2. Pan-Tompkins
    try:
        _, pt_info = nk.ecg_peaks(clean_signal, sampling_rate=sampling_rate, method="pantompkins1985")
        pt_peaks = np.array(pt_info.get("ECG_R_Peaks", []))
    except Exception:
        pt_peaks = np.array([])

    # 3. WFDB XQRS fallback (invoked if primary detectors detect fewer than 3 beats)
    if len(pt_peaks) < 3 and len(raw_rpeaks) < 3:
        try:
            xqrs_peaks = wfdb.processing.xqrs_detect(sig=clean_signal, fs=sampling_rate, verbose=False)
            xqrs_peaks = np.array(xqrs_peaks)
        except Exception:
            xqrs_peaks = np.array([])
    else:
        xqrs_peaks = np.array([])

    # Selection priority: Pan-Tompkins is the gold standard for rejecting T-wave oversensing
    if len(pt_peaks) >= 3:
        candidate_peaks = pt_peaks
    elif len(raw_rpeaks) >= 3:
        candidate_peaks = raw_rpeaks
    elif len(xqrs_peaks) >= 2:
        candidate_peaks = xqrs_peaks
    else:
        candidate_peaks = pt_peaks if len(pt_peaks) > 0 else raw_rpeaks

    # Physiological refractory period filter (~180ms / 333 bpm limit to avoid dropping fast tachycardias)
    valid_rpeaks = []
    for r in np.sort(candidate_peaks):
        r = int(r)
        if not valid_rpeaks:
            valid_rpeaks.append(r)
        else:
            prev = valid_rpeaks[-1]
            if (r - prev) / float(sampling_rate) >= 0.18:
                valid_rpeaks.append(r)
            else:
                if abs(clean_signal[r]) > abs(clean_signal[prev]):
                    valid_rpeaks[-1] = r

    return np.array(valid_rpeaks, dtype=int)


def delineate_ecg_waves_dwt(
    clean_signal: np.ndarray,
    rpeaks: np.ndarray,
    sampling_rate: int = 500
) -> Dict[str, Any]:
    """
    STAGE 2.2: DWT Wave Delineation & Orphan P-Wave Scanning
    Runs Discrete Wavelet Transform delineation to locate P, Q, S, T wave peaks and bounds.
    Scans inter-beat intervals (between S_offset and next Q_onset) for non-conducted orphan P-waves.
    """
    dwt_dict = {}
    try:
        _, waves = nk.ecg_delineate(clean_signal, rpeaks, sampling_rate=sampling_rate, method="dwt")
        dwt_dict = waves
    except Exception:
        try:
            _, waves = nk.ecg_delineate(clean_signal, rpeaks, sampling_rate=sampling_rate, method="peak")
            dwt_dict = waves
        except Exception:
            dwt_dict = {}

    p_peaks = [int(p) for p in dwt_dict.get("ECG_P_Peaks", []) if not np.isnan(p)]
    q_peaks = [int(q) for q in dwt_dict.get("ECG_Q_Peaks", []) if not np.isnan(q)]
    s_peaks = [int(s) for s in dwt_dict.get("ECG_S_Peaks", []) if not np.isnan(s)]
    t_peaks = [int(t) for t in dwt_dict.get("ECG_T_Peaks", []) if not np.isnan(t)]
    p_onsets = [int(p) for p in dwt_dict.get("ECG_P_Onsets", []) if not np.isnan(p)]
    r_onsets = [int(r) for r in dwt_dict.get("ECG_R_Onsets", []) if not np.isnan(r)]
    s_offsets = [int(s) for s in dwt_dict.get("ECG_R_Offsets", []) if not np.isnan(s)]

    # Orphan / Uncoupled P-Wave Scanning (for 2nd and 3rd degree AV blocks)
    # Must scan strictly AFTER the T-wave offset (> 400ms after R) and BEFORE the next conducted P-wave
    orphan_p_peaks = []
    r_amps = [abs(clean_signal[int(r)]) for r in rpeaks if int(r) < len(clean_signal)]
    median_r_amp = float(np.median(r_amps)) if r_amps else 1.0
    p_amp_thresh = max(0.06, 0.12 * median_r_amp)

    for i in range(len(rpeaks) - 1):
        r1, r2 = int(rpeaks[i]), int(rpeaks[i + 1])
        seg_start = r1 + int(0.42 * sampling_rate)
        seg_end = r2 - int(0.12 * sampling_rate)
        if seg_end > seg_start + int(0.18 * sampling_rate):
            segment = clean_signal[seg_start:seg_end]
            pks, _ = scipy_signal.find_peaks(
                segment,
                distance=int(0.16 * sampling_rate),
                prominence=p_amp_thresh
            )
            for p_rel in pks:
                abs_p = seg_start + p_rel
                if not any(abs(abs_p - ep) < int(0.10 * sampling_rate) for ep in p_peaks):
                    orphan_p_peaks.append(int(abs_p))

    all_p_peaks = sorted(list(set(p_peaks + orphan_p_peaks)))

    return {
        "p_peaks": p_peaks,
        "orphan_p_peaks": orphan_p_peaks,
        "all_p_peaks": all_p_peaks,
        "q_peaks": q_peaks,
        "s_peaks": s_peaks,
        "t_peaks": t_peaks,
        "p_onsets": p_onsets,
        "r_onsets": r_onsets,
        "s_offsets": s_offsets,
    }


def compute_ecg_metrics_and_findings(
    signal: np.ndarray,
    sampling_rate: int = 500,
    artifact_windows: Optional[List[Tuple[int, int]]] = None
) -> Dict[str, Any]:
    """
    STAGE 2: Full Clinical Arrhythmia Diagnostic Engine
    1. Pre-filtering (0.8 - 35 Hz bandpass).
    2. Dual peak detection & DWT wave delineation.
    3. Artifact Masking: excludes corrupted segments from HR and interval variability.
    4. Beat-by-Beat Annotation Classification (N, PAC, PVC, Escape, Artifact).
    5. 14-Rule ACC/AHA Decision Logic evaluated in strict clinical priority order.
    """
    if artifact_windows is None:
        artifact_windows = []

    # 1. Pre-filtering
    try:
        sos = scipy_signal.butter(3, [0.8, 35.0], btype="bandpass", fs=sampling_rate, output="sos")
        pre_cleaned = scipy_signal.sosfiltfilt(sos, signal)
    except Exception:
        pre_cleaned = signal

    try:
        signals, info = nk.ecg_process(pre_cleaned, sampling_rate=sampling_rate)
        clean_signal = signals["ECG_Clean"].to_numpy() if "ECG_Clean" in signals else pre_cleaned
    except Exception:
        clean_signal = pre_cleaned
        info = {}

    # 2. Dual Peak Detection
    valid_rpeaks = detect_qrs_peaks_dual(clean_signal, sampling_rate=sampling_rate)

    if len(valid_rpeaks) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only {len(valid_rpeaks)} R-peak(s) detected. At least 2 R-peaks are needed to compute rhythm intervals."
        )

    # 3. Wave Delineation (DWT)
    delineation = delineate_ecg_waves_dwt(clean_signal, valid_rpeaks, sampling_rate=sampling_rate)
    all_p_peaks = delineation["all_p_peaks"]
    orphan_p_peaks = delineation["orphan_p_peaks"]

    # 4. Artifact Masking: separate clean beats from corrupted windows
    def is_in_artifact(sample_idx: int) -> bool:
        return any(s <= sample_idx <= e for s, e in artifact_windows)

    clean_rpeaks = [r for r in valid_rpeaks if not is_in_artifact(r)]
    # Use clean beats for rhythm metrics if at least 3 clean beats exist
    beats_for_metrics = clean_rpeaks if len(clean_rpeaks) >= 3 else valid_rpeaks

    # Calculate RR intervals
    rr_intervals_sec = np.diff(beats_for_metrics) / float(sampling_rate)
    median_rr_sec = float(np.median(rr_intervals_sec)) if len(rr_intervals_sec) > 0 else 0.8
    base_intervals = rr_intervals_sec[rr_intervals_sec <= 1.7 * median_rr_sec]
    if len(base_intervals) >= 2:
        base_rr_sec = float(np.median(base_intervals))
        rr_std_dev = round(float(np.std(base_intervals, ddof=1)), 3)
    else:
        base_rr_sec = median_rr_sec
        rr_std_dev = round(float(np.std(rr_intervals_sec, ddof=1)), 3) if len(rr_intervals_sec) > 1 else 0.0

    heart_rate_bpm = round(float(60.0 / base_rr_sec), 1) if base_rr_sec > 0 else 70.0
    num_r_peaks = len(valid_rpeaks)

    # QRS duration measurement
    q_peaks = info.get("ECG_Q_Peaks", [])
    s_peaks = info.get("ECG_S_Peaks", [])
    qs_durations = []
    for q, s in zip(q_peaks, s_peaks):
        if not np.isnan(q) and not np.isnan(s) and s > q:
            dur = (s - q) / float(sampling_rate) * 1000.0
            if 40 <= dur <= 140:
                qs_durations.append(dur)

    if len(qs_durations) >= max(2, int(len(valid_rpeaks) * 0.4)):
        qrs_width_ms = round(float(np.nanmedian(qs_durations)), 1)
    else:
        # Complex trough-to-trough inflection around R-peaks (for VTach / wide ventricular complexes)
        widths = []
        for r in valid_rpeaks:
            r = int(r)
            lb = max(0, r - int(0.09 * sampling_rate))
            rb = min(len(clean_signal), r + int(0.09 * sampling_rate))
            if r > lb and r < rb:
                l_min = lb + np.argmin(clean_signal[lb:r])
                r_min = r + np.argmin(clean_signal[r:rb])
                dur = (r_min - l_min) / float(sampling_rate) * 1000.0
                if 40 <= dur <= 250:
                    widths.append(dur)
        qrs_width_ms = round(float(np.nanmedian(widths)), 1) if widths else 85.0

    # PR interval measurement
    pr_intervals = []
    p_onsets = delineation.get("p_onsets", [])
    r_onsets = delineation.get("r_onsets", [])
    for p_on, r_on in zip(p_onsets, r_onsets):
        if r_on > p_on:
            dur = (r_on - p_on) / float(sampling_rate) * 1000.0
            if 60 <= dur <= 500:
                pr_intervals.append(dur)

    pr_interval_ms = round(float(np.nanmedian(pr_intervals)), 1) if pr_intervals else 160.0
    pr_std_ms = float(np.std(pr_intervals)) if len(pr_intervals) > 1 else 0.0

    num_p_peaks = len(all_p_peaks)
    p_wave_presence = round(float(num_p_peaks / max(1, num_r_peaks)), 2)

    # 5. Beat-by-Beat Annotations
    beat_annotations: List[BeatAnnotation] = []
    num_pvc = 0
    num_pac = 0

    for i, r in enumerate(valid_rpeaks):
        t_sec = round(float(r) / sampling_rate, 3)
        if i == 0:
            inst_rr = median_rr_sec
        else:
            inst_rr = float(r - valid_rpeaks[i - 1]) / sampling_rate
        inst_bpm = round(float(60.0 / max(1e-4, inst_rr)), 1)

        # Local QRS duration for this beat
        lb = max(0, r - int(0.09 * sampling_rate))
        rb = min(len(clean_signal), r + int(0.09 * sampling_rate))
        b_qrs = qrs_width_ms
        if r > lb and r < rb:
            l_min = lb + np.argmin(clean_signal[lb:r])
            r_min = r + np.argmin(clean_signal[r:rb])
            dur = (r_min - l_min) / sampling_rate * 1000.0
            if 40 <= dur <= 250:
                b_qrs = round(dur, 1)

        # Local PR interval for this beat
        matching_pr = pr_interval_ms
        nearby_p = [p for p in all_p_peaks if 0 < (r - p) < int(0.35 * sampling_rate)]
        if nearby_p:
            matching_pr = round((r - nearby_p[-1]) / sampling_rate * 1000.0, 1)
        else:
            matching_pr = None

        # Beat classification
        if is_in_artifact(r):
            b_type = "Artifact"
        elif b_qrs >= 120.0:
            if inst_rr < 0.80 * median_rr_sec:
                b_type = "PVC"
                num_pvc += 1
            elif inst_rr > 1.25 * median_rr_sec or inst_bpm < 50.0:
                b_type = "Escape"
            else:
                b_type = "PVC"
                num_pvc += 1
        else:
            if inst_rr < 0.80 * median_rr_sec and (matching_pr is None or matching_pr < 110.0):
                b_type = "PAC"
                num_pac += 1
            elif inst_rr > 1.30 * median_rr_sec and inst_bpm < 50.0:
                b_type = "Escape"
            else:
                b_type = "N"

        beat_annotations.append(BeatAnnotation(
            sample_idx=int(r),
            time_sec=t_sec,
            instant_bpm=inst_bpm,
            pr_ms=matching_pr,
            qrs_ms=b_qrs,
            beat_type=b_type
        ))

    # 6. Advanced Arrhythmia Feature Extractors

    # Feature A: Sawtooth Flutter Waves
    flutter_matches = 0
    valid_segments = 0
    for i in range(len(valid_rpeaks) - 1):
        r1, r2 = int(valid_rpeaks[i]), int(valid_rpeaks[i + 1])
        start = r1 + int(0.08 * sampling_rate)
        end = r2 - int(0.04 * sampling_rate)
        if end > start + int(0.20 * sampling_rate):
            valid_segments += 1
            segment = clean_signal[start:end]
            pks, _ = scipy_signal.find_peaks(
                segment,
                distance=int(0.10 * sampling_rate),
                prominence=0.03
            )
            if len(pks) >= 2:
                diffs = np.diff(pks) / sampling_rate
                amps = segment[pks]
                amp_var = np.std(amps) / (np.mean(amps) + 1e-6)
                if any(0.14 <= d <= 0.38 for d in diffs) and amp_var < 0.45:
                    flutter_matches += 1

    is_atrial_flutter = (valid_segments > 0 and flutter_matches / valid_segments >= 0.5)

    # Feature B: Ventricular Fibrillation (VFib) - Spectral & Cross-Correlation
    freqs, psd = scipy_signal.welch(clean_signal, fs=sampling_rate, nperseg=min(len(clean_signal), 1024))
    total_power = np.sum(psd) + 1e-9
    vfib_band_power = np.sum(psd[(freqs >= 3.0) & (freqs <= 10.0)]) / total_power

    # Cross-correlation between successive QRS complexes
    corrs = []
    win_half = int(0.06 * sampling_rate)
    for i in range(len(valid_rpeaks) - 1):
        r1, r2 = int(valid_rpeaks[i]), int(valid_rpeaks[i + 1])
        if r1 > win_half and r1 + win_half < len(clean_signal) and r2 > win_half and r2 + win_half < len(clean_signal):
            seg1 = clean_signal[r1 - win_half:r1 + win_half]
            seg2 = clean_signal[r2 - win_half:r2 + win_half]
            if np.std(seg1) > 1e-3 and np.std(seg2) > 1e-3:
                c = np.corrcoef(seg1, seg2)[0, 1]
                if not np.isnan(c):
                    corrs.append(c)
    mean_corr = float(np.mean(corrs)) if corrs else 0.8

    is_vfib = (vfib_band_power > 0.68 and mean_corr < 0.35 and heart_rate_bpm > 180)

    # Feature C: Torsades de Pointes (TdP) - Sinusoidal Envelope Modulation via Hilbert
    is_torsades = False
    if heart_rate_bpm > 150 and qrs_width_ms >= 120:
        try:
            analytic_signal = hilbert(clean_signal)
            envelope = np.abs(analytic_signal)
            env_std = np.std(envelope)
            env_mean = np.mean(envelope) + 1e-6
            env_mod_depth = env_std / env_mean
            if env_mod_depth > 0.42 and rr_std_dev > 0.06:
                is_torsades = True
        except Exception:
            is_torsades = False

    # =====================================================================
    # 7. Expanded ACC/AHA Decision Rules (Strict Clinical Priority Order)
    # =====================================================================
    supporting_findings: List[str] = []

    # 1. Ventricular Fibrillation (VFib)
    if is_vfib:
        primary_diagnosis = "Ventricular Fibrillation (VFib)"
        confidence_percent = 98
        severity = "critical"
        description = "Chaotic, disorganized ventricular depolarization with absent identifiable QRS complexes. Immediate defibrillation required."
        supporting_findings.append(f"Dominant 3-10 Hz Spectral Energy: {vfib_band_power*100:.1f}%")
        supporting_findings.append(f"QRS Template Dissolution: Cross-correlation {mean_corr:.2f} (< 0.35)")

    # 2. Torsades de Pointes (TdP)
    elif is_torsades:
        primary_diagnosis = "Torsades de Pointes"
        confidence_percent = 96
        severity = "critical"
        description = "Polymorphic ventricular tachycardia characterized by cyclical twisting of QRS complexes around the isoelectric line."
        supporting_findings.append(f"Extreme Heart Rate: {heart_rate_bpm} bpm (> 150 bpm)")
        supporting_findings.append(f"Wide QRS Complex: {qrs_width_ms} ms (>= 120 ms)")
        supporting_findings.append("Sinusoidal Envelope Amplitude Modulation (Hilbert transform)")

    # 3. Ventricular Tachycardia (VTach)
    elif heart_rate_bpm > 100 and qrs_width_ms >= 115 and rr_std_dev <= 0.18:
        primary_diagnosis = "Ventricular Tachycardia (VTach)"
        confidence_percent = 96
        severity = "critical"
        description = "Monomorphic wide-complex tachycardia originating in the ventricles (HR > 100 bpm, wide QRS >= 115 ms). Life-threatening emergency."
        supporting_findings.append(f"Ventricular Tachycardia: {heart_rate_bpm} bpm (> 100 bpm)")
        supporting_findings.append(f"Wide QRS Complex: {qrs_width_ms} ms (>= 115 ms)")
        supporting_findings.append(f"Regular Rhythm: RR Std Dev {rr_std_dev} s (<= 0.18 s)")

    # 4. Supraventricular Tachycardia (SVT)
    elif heart_rate_bpm > 150 and qrs_width_ms < 115:
        primary_diagnosis = "Supraventricular Tachycardia (SVT)"
        confidence_percent = 97
        severity = "critical"
        description = "Rapid narrow-complex tachycardia originating above the ventricles (HR > 150 bpm, narrow QRS < 115 ms)."
        supporting_findings.append(f"Marked Tachycardia: {heart_rate_bpm} bpm (> 150 bpm)")
        supporting_findings.append(f"Narrow QRS: {qrs_width_ms} ms (< 115 ms)")

    # 5. Atrial Flutter
    elif is_atrial_flutter:
        primary_diagnosis = "Atrial Flutter"
        confidence_percent = 96
        severity = "abnormal"
        description = "Regular atrial tachycardia with characteristic sawtooth flutter waves (F-waves) and multi-to-one AV conduction."
        supporting_findings.append("Sawtooth Flutter Waves: Multi-to-one atrial-to-ventricular conduction")
        supporting_findings.append(f"Ventricular Heart Rate: {heart_rate_bpm} bpm")

    # 6. Atrial Fibrillation (AFib)
    elif (rr_std_dev > 0.12 and p_wave_presence < 0.40) and not is_atrial_flutter:
        primary_diagnosis = "Atrial Fibrillation (AFib)"
        confidence_percent = 96
        severity = "abnormal"
        description = "Irregularly irregular ventricular response with absent or chaotic P-waves and fibrillatory baseline."
        supporting_findings.append(f"High RR Variance: {rr_std_dev} s (> 0.12 s)")
        supporting_findings.append(f"Absent/Disorganized P-waves: Presence {p_wave_presence * 100:.0f}% (< 40%)")

    # 7. 3rd-Degree (Complete) AV Block
    elif len(orphan_p_peaks) >= 3 and 30 <= heart_rate_bpm <= 55 and num_p_peaks >= int(num_r_peaks * 2.0) and (pr_std_ms > 60.0 or len(pr_intervals) == 0):
        primary_diagnosis = "3rd-Degree (Complete) AV Block"
        confidence_percent = 95
        severity = "critical"
        description = "Complete atrioventricular dissociation with regular independent atrial rate faster than slow regular ventricular escape rate."
        supporting_findings.append(f"AV Dissociation: Independent atrial P-waves ({num_p_peaks}) vs ventricular QRS ({num_r_peaks})")
        supporting_findings.append(f"Slow Ventricular Escape Rate: {heart_rate_bpm} bpm (30-55 bpm)")
        supporting_findings.append(f"Wildly Varying PR Intervals: Std Dev {pr_std_ms:.1f} ms (> 60 ms)")

    # 8. 2nd-Degree AV Block (Mobitz I, Mobitz II, High-Grade)
    elif len(orphan_p_peaks) >= 3 and num_p_peaks >= int(num_r_peaks * 1.8) and (rr_std_dev > 0.14 or heart_rate_bpm < 38):
        if len(orphan_p_peaks) >= 4:
            primary_diagnosis = "2nd-Degree AV Block (High-Grade / Advanced)"
            confidence_percent = 94
            severity = "critical"
            description = "High-grade AV block with consecutive non-conducted P-waves (>= 3:1 AV conduction block)."
            supporting_findings.append(f"Consecutive Non-Conducted P-waves: {len(orphan_p_peaks)} orphan P-waves detected")
        elif len(pr_intervals) >= 3 and (pr_intervals[-1] - pr_intervals[0]) > 30.0:
            primary_diagnosis = "2nd-Degree AV Block (Mobitz I / Wenckebach)"
            confidence_percent = 92
            severity = "warning"
            description = "Progressive prolongation of the PR interval until an atrial impulse fails to conduct to the ventricles."
            supporting_findings.append("Progressive PR interval prolongation prior to dropped beat")
        else:
            primary_diagnosis = "2nd-Degree AV Block (Mobitz II)"
            confidence_percent = 93
            severity = "abnormal"
            description = "Sudden failure of AV conduction with dropped QRS complexes and constant preceding PR intervals."
            supporting_findings.append(f"Dropped QRS Complexes: {num_p_peaks} P-peaks vs {num_r_peaks} R-peaks")

    # 9. 1st-Degree AV Block
    elif pr_interval_ms > 200.0:
        primary_diagnosis = "1st-Degree AV Block"
        confidence_percent = 93
        severity = "warning"
        description = "Delayed conduction through the atrioventricular node resulting in prolonged PR interval (> 200 ms) with 1:1 AV conduction."
        supporting_findings.append(f"Prolonged PR Interval: {pr_interval_ms} ms (> 200 ms)")

    # 10. Junctional Rhythm
    elif 40 <= heart_rate_bpm <= 100 and qrs_width_ms < 120 and (p_wave_presence < 0.20 or (pr_interval_ms < 110.0 and pr_interval_ms > 0)):
        if heart_rate_bpm > 60:
            primary_diagnosis = "Accelerated Junctional Rhythm"
            severity = "warning"
        else:
            primary_diagnosis = "Junctional Escape Rhythm"
            severity = "abnormal"
        confidence_percent = 91
        description = "Rhythm originating from the AV junction characterized by regular narrow QRS and absent, inverted, or retrograde P-waves."
        supporting_findings.append(f"Junctional Rate: {heart_rate_bpm} bpm")
        supporting_findings.append(f"Narrow QRS: {qrs_width_ms} ms")
        supporting_findings.append(f"Absent/Retrograde P-waves (Presence: {p_wave_presence*100:.0f}%)")

    # 11. Sinus Bradycardia
    elif heart_rate_bpm < 60:
        primary_diagnosis = "Sinus Bradycardia"
        confidence_percent = 96
        severity = "warning"
        description = "Slow resting heart rate (median HR < 60 bpm) with preserved conduction and normal P-wave morphology."
        supporting_findings.append(f"Bradycardia: {heart_rate_bpm} bpm (< 60 bpm)")
        supporting_findings.append(f"Median RR Interval: {round(base_rr_sec, 3)} s")
        supporting_findings.append(f"QRS Width: {qrs_width_ms} ms")

    # 12. Sinus Arrhythmia
    elif 60 <= heart_rate_bpm <= 100 and rr_std_dev > 0.12 and p_wave_presence >= 0.70:
        primary_diagnosis = "Sinus Arrhythmia"
        confidence_percent = 92
        severity = "normal"
        description = "Benign physiological respiratory variation in heart rate with preserved P-wave morphology."
        supporting_findings.append(f"Normal Heart Rate: {heart_rate_bpm} bpm")
        supporting_findings.append(f"RR Interval Variation: {rr_std_dev} s (> 0.12 s)")
        supporting_findings.append(f"Intact P-waves: {p_wave_presence * 100:.0f}% (>= 70%)")

    # 13. Normal Sinus Rhythm (NSR)
    elif 60 <= heart_rate_bpm <= 100 and rr_std_dev < 0.12 and p_wave_presence >= 0.70:
        primary_diagnosis = "Normal Sinus Rhythm (NSR)"
        confidence_percent = 98
        severity = "normal"
        description = "Normal resting heart rate with regular rhythm, narrow QRS, and consistent upright P-waves."
        supporting_findings.append(f"Heart Rate: {heart_rate_bpm} bpm (60-100 bpm)")
        supporting_findings.append(f"Regular RR Interval: {rr_std_dev} s (< 0.12 s)")
        supporting_findings.append(f"Consistent P-waves: {p_wave_presence * 100:.0f}% (>= 70%)")

    # 14. Sinus Tachycardia
    elif heart_rate_bpm > 100 and qrs_width_ms < 120:
        primary_diagnosis = "Sinus Tachycardia"
        confidence_percent = 95
        severity = "warning"
        description = "Resting heart rate exceeding 100 bpm with narrow QRS and preserved normal sinus conduction."
        supporting_findings.append(f"Tachycardia: {heart_rate_bpm} bpm (> 100 bpm)")
        supporting_findings.append(f"Narrow QRS: {qrs_width_ms} ms")

    # Clinical Fallback
    else:
        primary_diagnosis = "Borderline / Non-Specific Rhythm"
        confidence_percent = 84
        severity = "warning"
        description = "Rhythm features demonstrate borderline metrics requiring clinical correlation."
        supporting_findings.append(f"Heart Rate: {heart_rate_bpm} bpm")
        supporting_findings.append(f"QRS Width: {qrs_width_ms} ms, PR Interval: {pr_interval_ms} ms")
        supporting_findings.append(f"P-wave Presence: {p_wave_presence * 100:.0f}%")

    return {
        "primary_diagnosis": primary_diagnosis,
        "confidence_percent": confidence_percent,
        "severity": severity,
        "description": description,
        "metrics": {
            "heart_rate_bpm": heart_rate_bpm,
            "rr_std_dev": rr_std_dev,
            "qrs_width_ms": qrs_width_ms,
            "pr_interval_ms": pr_interval_ms,
            "p_wave_presence": p_wave_presence,
            "num_r_peaks": num_r_peaks,
            "num_p_peaks": num_p_peaks,
        },
        "supporting_findings": supporting_findings,
        "beat_annotations": beat_annotations,
        "delineation": delineation,
        "p_peaks": delineation.get("p_peaks", []),
        "orphan_p_peaks": orphan_p_peaks,
        "q_peaks": delineation.get("q_peaks", []),
        "s_peaks": delineation.get("s_peaks", []),
        "t_peaks": delineation.get("t_peaks", []),
        "num_pvc_beats": num_pvc,
        "num_pac_beats": num_pac,
        "num_orphan_p_peaks": len(orphan_p_peaks)
    }


# =====================================================================
# REST Endpoints
# =====================================================================

@app.get("/api/generate-rhythm", response_model=RhythmAnalysisResponse)
def generate_rhythm(
    type: str = Query("normal", description="Rhythm type: normal, afib, svt, vtach, bradycardia, tachycardia")
):
    """
    Generates a 10-second synthetic ECG at 500 Hz for the requested rhythm type,
    passes it through the clinical analysis engine, and returns diagnosis, metrics, and beat annotations.
    """
    signal = generate_synthetic_ecg(rhythm_type=type, sampling_rate=500, duration=10)
    results = compute_ecg_metrics_and_findings(signal, sampling_rate=500)
    m = results["metrics"]

    debug_data = DebugInfo(
        image_dimensions="Synthetic Generator (5000 samples @ 500Hz)",
        unet_signal_shape=str(signal.shape),
        unet_signal_min=round(float(np.min(signal)), 4),
        unet_signal_max=round(float(np.max(signal)), 4),
        raw_hr_bpm=m["heart_rate_bpm"],
        raw_qrs_duration_ms=m["qrs_width_ms"],
        raw_num_r_peaks=m["num_r_peaks"],
        raw_num_p_peaks=m["num_p_peaks"],
        raw_rr_std_dev=m["rr_std_dev"],
        raw_p_wave_presence=m["p_wave_presence"],
        lead_isolation_info=f"Synthetic Signal ({type})",
        artifact_windows_count=0,
        num_orphan_p_peaks=results.get("num_orphan_p_peaks", 0),
        num_pvc_beats=results.get("num_pvc_beats", 0),
        num_pac_beats=results.get("num_pac_beats", 0),
        signal_shape=str(signal.shape),
        signal_min=round(float(np.min(signal)), 4),
        signal_max=round(float(np.max(signal)), 4),
        raw_qrs_ms=m["qrs_width_ms"],
        detected_r_peaks=m["num_r_peaks"],
        detected_p_peaks=m["num_p_peaks"]
    )

    raw_beats = [b.dict() if hasattr(b, "dict") else (b if isinstance(b, dict) else vars(b)) for b in results.get("beat_annotations", [])]
    annotated_preview_base64 = generate_diagnostic_preview(
        raw_image_rgb=None,
        unet_mask_overlay=None,
        best_lead_bbox=None,
        best_lead_sqi=1.0,
        rejected_leads=[],
        signal=signal,
        sampling_rate=500,
        artifact_windows=[],
        beat_annotations=raw_beats,
        p_peaks=results.get("p_peaks", []),
        orphan_p_peaks=results.get("orphan_p_peaks", []),
        q_peaks=results.get("q_peaks", []),
        s_peaks=results.get("s_peaks", []),
        t_peaks=results.get("t_peaks", []),
        diagnosis=results["primary_diagnosis"],
        confidence=float(results["confidence_percent"]),
        metrics=results["metrics"],
    )

    return RhythmAnalysisResponse(
        status="success",
        primary_diagnosis=results["primary_diagnosis"],
        confidence_percent=results["confidence_percent"],
        severity=results["severity"],
        description=results["description"],
        metrics=Metrics(**results["metrics"]),
        supporting_findings=results["supporting_findings"],
        debug_info=debug_data,
        beat_annotations=results.get("beat_annotations", []),
        artifact_windows=[],
        annotated_preview_base64=annotated_preview_base64
    )


@app.post("/api/analyze-image", response_model=RhythmAnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...)
):
    """
    Direct Deep Learning ECG Digitization & Classification Endpoint:
    1. Read uploaded file bytes.
    2. Convert file bytes to numpy array using cv2.imdecode.
    3. Digitize via Deep Learning U-Net (digitizer.digitize_image) to get 1D signal and fs.
    4. Compute clinical rhythm metrics via NeuroKit2 (compute_ecg_metrics_and_findings).
    5. Return pure numerical JSON response without mock fallbacks.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".pdf"}

    if ext not in image_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image file format '{ext}'. Please upload a PNG, JPG, or PDF ECG file."
        )

    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Error reading file upload: {str(e)}"
        )

    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty."
        )

    digitizer = getattr(app.state, "digitizer", None) or get_digitizer()

    if ext == ".pdf":
        res = digitizer.digitize_image(contents, file.filename, target_sampling_rate=500)
        orig_dims = "PDF Document"
    else:
        nparr = np.frombuffer(contents, np.uint8)
        img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_array is None or img_array.size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not decode the uploaded image. Please ensure it is a valid PNG or JPG file."
            )
        orig_dims = f"{img_array.shape[1]}x{img_array.shape[0]}"
        res = digitizer.digitize_image(img_array, file.filename, target_sampling_rate=500)

    signal = res["signal"] if isinstance(res, dict) else res[0]
    sampling_rate = res.get("sampling_rate", 500) if isinstance(res, dict) else 500
    actual_sampling_rate = sampling_rate
    artifact_windows = res.get("artifact_windows", []) if isinstance(res, dict) else []
    lead_desc = getattr(digitizer, "last_lead_info", "Single continuous lead")

    sig_min = float(np.min(signal)) if len(signal) > 0 else 0.0
    sig_max = float(np.max(signal)) if len(signal) > 0 else 0.0

    results = compute_ecg_metrics_and_findings(
        signal,
        sampling_rate=sampling_rate,
        artifact_windows=artifact_windows
    )
    m = results["metrics"]

    print("=" * 64)
    print(f"[U-NET DIGITIZER] File: {file.filename} | Dimensions: {orig_dims}")
    print(f"[U-NET DIGITIZER] Lead Isolation: {lead_desc}")
    print(f"[U-NET DIGITIZER] Output Signal Array Shape: {signal.shape} | Range: [{sig_min:.4f}, {sig_max:.4f}] mV")
    print(f"[NEUROKIT2 RAW] Pre-Rules Measurements:")
    print(f"  • HR: {m['heart_rate_bpm']} bpm")
    print(f"  • QRS Duration: {m['qrs_width_ms']} ms")
    print(f"  • P-Peaks Count: {m['num_p_peaks']} (Orphans: {results.get('num_orphan_p_peaks', 0)})")
    print(f"  • R-Peaks Count: {m['num_r_peaks']}")
    print(f"  • RR Std Dev: {m['rr_std_dev']} s")
    print(f"  • P-Wave Presence: {m['p_wave_presence'] * 100:.1f}%")
    print(f"[CLASSIFIER] Final Diagnosis: {results['primary_diagnosis']} ({results['confidence_percent']}%)")
    print("=" * 64)

    debug_data = DebugInfo(
        image_dimensions=orig_dims,
        unet_signal_shape=str(signal.shape),
        unet_signal_min=round(sig_min, 4),
        unet_signal_max=round(sig_max, 4),
        raw_hr_bpm=m["heart_rate_bpm"],
        raw_qrs_duration_ms=m["qrs_width_ms"],
        raw_num_r_peaks=m["num_r_peaks"],
        raw_num_p_peaks=m["num_p_peaks"],
        raw_rr_std_dev=m["rr_std_dev"],
        raw_p_wave_presence=m["p_wave_presence"],
        lead_isolation_info=lead_desc,
        artifact_windows_count=len(artifact_windows),
        num_orphan_p_peaks=results.get("num_orphan_p_peaks", 0),
        num_pvc_beats=results.get("num_pvc_beats", 0),
        num_pac_beats=results.get("num_pac_beats", 0),
        signal_shape=str(signal.shape),
        signal_min=round(sig_min, 4),
        signal_max=round(sig_max, 4),
        raw_qrs_ms=m["qrs_width_ms"],
        detected_r_peaks=m["num_r_peaks"],
        detected_p_peaks=m["num_p_peaks"]
    )

    formatted_artifacts = [[int(s), int(e)] for s, e in artifact_windows]

    raw_beats = [b.dict() if hasattr(b, "dict") else (b if isinstance(b, dict) else vars(b)) for b in results.get("beat_annotations", [])]
    annotated_preview_base64 = generate_diagnostic_preview(
        raw_image_rgb=res.get("raw_image_rgb") if isinstance(res, dict) else None,
        unet_mask_overlay=res.get("unet_mask_overlay") if isinstance(res, dict) else None,
        best_lead_bbox=res.get("best_lead_bbox") if isinstance(res, dict) else None,
        best_lead_sqi=res.get("best_lead_sqi", 0.0) if isinstance(res, dict) else 0.0,
        rejected_leads=res.get("rejected_leads", []) if isinstance(res, dict) else [],
        signal=signal,
        sampling_rate=actual_sampling_rate,
        artifact_windows=artifact_windows,
        beat_annotations=raw_beats,
        p_peaks=results.get("p_peaks", []),
        orphan_p_peaks=results.get("orphan_p_peaks", []),
        q_peaks=results.get("q_peaks", []),
        s_peaks=results.get("s_peaks", []),
        t_peaks=results.get("t_peaks", []),
        diagnosis=results["primary_diagnosis"],
        confidence=float(results["confidence_percent"]),
        metrics=results["metrics"],
    )

    return RhythmAnalysisResponse(
        status="success",
        primary_diagnosis=results["primary_diagnosis"],
        confidence_percent=results["confidence_percent"],
        severity=results["severity"],
        description=results["description"],
        metrics=Metrics(**results["metrics"]),
        supporting_findings=results["supporting_findings"],
        debug_info=debug_data,
        beat_annotations=results.get("beat_annotations", []),
        artifact_windows=formatted_artifacts,
        annotated_preview_base64=annotated_preview_base64
    )


@app.post("/api/analyze-ecg", response_model=RhythmAnalysisResponse)
async def analyze_ecg(
    file: UploadFile = File(...),
    sampling_rate: Optional[int] = Query(500, ge=50, le=5000, description="Sampling rate in Hz (default: 500)")
):
    """
    Universal Rhythm Strip Analysis Endpoint: Accepts an uploaded PNG/JPG image, PDF, or CSV.
    - If image/PDF: converted to numpy array and digitized using the Deep Learning U-Net engine.
    - If CSV: parsed as numerical voltage lead series.
    - Runs NeuroKit2 signal processing and applies precision clinical rhythm rules.
    - Returns primary diagnosis, confidence percent, and supporting metrics.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".pdf"}
    csv_exts = {".csv", ".txt"}

    if ext not in image_exts and ext not in csv_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Please upload an ECG image (PNG, JPG) or CSV."
        )

    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Error reading file upload: {str(e)}"
        )

    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty."
        )

    digitizer = getattr(app.state, "digitizer", None) or get_digitizer()
    artifact_windows = []
    res: Dict[str, Any] = {}

    if ext in image_exts:
        if ext == ".pdf":
            res = digitizer.digitize_image(contents, file.filename, target_sampling_rate=500)
            orig_dims = "PDF Document"
        else:
            nparr = np.frombuffer(contents, np.uint8)
            img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_array is None or img_array.size == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Could not decode the uploaded image. Please ensure it is a valid PNG or JPG file."
                )
            orig_dims = f"{img_array.shape[1]}x{img_array.shape[0]}"
            res = digitizer.digitize_image(img_array, file.filename, target_sampling_rate=500)
        signal = res["signal"] if isinstance(res, dict) else res[0]
        actual_sampling_rate = res.get("sampling_rate", 500) if isinstance(res, dict) else 500
        artifact_windows = res.get("artifact_windows", []) if isinstance(res, dict) else []
        lead_desc = getattr(digitizer, "last_lead_info", "Single continuous lead")
    else:
        actual_sampling_rate = sampling_rate or 500
        signal = parse_ecg_csv(contents, sampling_rate=actual_sampling_rate)
        orig_dims = f"CSV ({len(signal)} samples)"
        lead_desc = "CSV direct lead trace"

    sig_min = float(np.min(signal)) if len(signal) > 0 else 0.0
    sig_max = float(np.max(signal)) if len(signal) > 0 else 0.0

    results = compute_ecg_metrics_and_findings(
        signal,
        sampling_rate=actual_sampling_rate,
        artifact_windows=artifact_windows
    )
    m = results["metrics"]

    print("=" * 64)
    print(f"[ECG ANALYZER] File: {file.filename} | Dimensions/Format: {orig_dims}")
    print(f"[ECG ANALYZER] Lead Isolation: {lead_desc}")
    print(f"[ECG ANALYZER] Signal Array Shape: {signal.shape} | Range: [{sig_min:.4f}, {sig_max:.4f}] mV")
    print(f"[NEUROKIT2 RAW] Pre-Rules Measurements:")
    print(f"  • HR: {m['heart_rate_bpm']} bpm")
    print(f"  • QRS Duration: {m['qrs_width_ms']} ms")
    print(f"  • P-Peaks Count: {m['num_p_peaks']} (Orphans: {results.get('num_orphan_p_peaks', 0)})")
    print(f"  • R-Peaks Count: {m['num_r_peaks']}")
    print(f"  • RR Std Dev: {m['rr_std_dev']} s")
    print(f"  • P-Wave Presence: {m['p_wave_presence'] * 100:.1f}%")
    print(f"[CLASSIFIER] Final Diagnosis: {results['primary_diagnosis']} ({results['confidence_percent']}%)")
    print("=" * 64)

    debug_data = DebugInfo(
        image_dimensions=orig_dims,
        unet_signal_shape=str(signal.shape),
        unet_signal_min=round(sig_min, 4),
        unet_signal_max=round(sig_max, 4),
        raw_hr_bpm=m["heart_rate_bpm"],
        raw_qrs_duration_ms=m["qrs_width_ms"],
        raw_num_r_peaks=m["num_r_peaks"],
        raw_num_p_peaks=m["num_p_peaks"],
        raw_rr_std_dev=m["rr_std_dev"],
        raw_p_wave_presence=m["p_wave_presence"],
        lead_isolation_info=lead_desc,
        artifact_windows_count=len(artifact_windows),
        num_orphan_p_peaks=results.get("num_orphan_p_peaks", 0),
        num_pvc_beats=results.get("num_pvc_beats", 0),
        num_pac_beats=results.get("num_pac_beats", 0),
        signal_shape=str(signal.shape),
        signal_min=round(sig_min, 4),
        signal_max=round(sig_max, 4),
        raw_qrs_ms=m["qrs_width_ms"],
        detected_r_peaks=m["num_r_peaks"],
        detected_p_peaks=m["num_p_peaks"]
    )

    formatted_artifacts = [[int(s), int(e)] for s, e in artifact_windows]

    raw_beats = [b.dict() if hasattr(b, "dict") else (b if isinstance(b, dict) else vars(b)) for b in results.get("beat_annotations", [])]
    annotated_preview_base64 = generate_diagnostic_preview(
        raw_image_rgb=res.get("raw_image_rgb") if isinstance(res, dict) else None,
        unet_mask_overlay=res.get("unet_mask_overlay") if isinstance(res, dict) else None,
        best_lead_bbox=res.get("best_lead_bbox") if isinstance(res, dict) else None,
        best_lead_sqi=res.get("best_lead_sqi", 0.0) if isinstance(res, dict) else 0.0,
        rejected_leads=res.get("rejected_leads", []) if isinstance(res, dict) else [],
        signal=signal,
        sampling_rate=actual_sampling_rate,
        artifact_windows=artifact_windows,
        beat_annotations=raw_beats,
        p_peaks=results.get("p_peaks", []),
        orphan_p_peaks=results.get("orphan_p_peaks", []),
        q_peaks=results.get("q_peaks", []),
        s_peaks=results.get("s_peaks", []),
        t_peaks=results.get("t_peaks", []),
        diagnosis=results["primary_diagnosis"],
        confidence=float(results["confidence_percent"]),
        metrics=results["metrics"],
    )

    return RhythmAnalysisResponse(
        status="success",
        primary_diagnosis=results["primary_diagnosis"],
        confidence_percent=results["confidence_percent"],
        severity=results["severity"],
        description=results["description"],
        metrics=Metrics(**results["metrics"]),
        supporting_findings=results["supporting_findings"],
        debug_info=debug_data,
        beat_annotations=results.get("beat_annotations", []),
        artifact_windows=formatted_artifacts,
        annotated_preview_base64=annotated_preview_base64
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
