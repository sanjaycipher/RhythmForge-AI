import io
import json
import os
from contextlib import asynccontextmanager
from typing import List, Dict, Optional, Any, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy.signal import hilbert
import neurokit2 as nk
import wfdb
import wfdb.processing
from fastapi import FastAPI, File, UploadFile, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import joblib
try:
    import onnxruntime as ort
except ImportError:
    ort = None
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

from digitizer import ECGDigitizer, get_digitizer
from visualizer import generate_diagnostic_preview
from ml_features import extract_ecg_feature_vector
from models_cnn1d import normalize_waveform_5000


# =====================================================================
# Pydantic Response & Metric Schemas
# =====================================================================

class DifferentialDiagnosis(BaseModel):
    diagnosis: str
    probability: float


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
    # Enhanced explicit fields
    qrs_duration_ms: Optional[float] = None
    rr_std_sec: Optional[float] = None
    cv_rr: Optional[float] = None
    p_peaks_count: Optional[int] = None
    r_peaks_count: Optional[int] = None
    orphan_p_count: Optional[int] = None
    pause_detected: Optional[bool] = False
    max_pause_sec: Optional[float] = 0.0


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
    confidence_percent: Union[float, int]
    severity: str  # "normal" | "warning" | "abnormal" | "critical"
    description: str
    metrics: Metrics
    supporting_findings: List[str]
    debug_info: Optional[DebugInfo] = None
    beat_annotations: Optional[List[BeatAnnotation]] = None
    artifact_windows: Optional[List[List[int]]] = None
    annotated_preview_base64: Optional[str] = None
    differential_diagnoses: Optional[List[DifferentialDiagnosis]] = None
    classification_engine: Optional[str] = "Hybrid XGBoost + ACC/AHA Guardrails"
    triggered_criteria: Optional[List[str]] = None
    rule_based_diagnosis: Optional[str] = None


_cnn1d_session = None
_cnn1d_meta = None
_xgb_model = None
_xgb_meta = None


def get_cnn1d_onnx_session() -> Tuple[Any, Any]:
    global _cnn1d_session, _cnn1d_meta
    if _cnn1d_session is not None and _cnn1d_meta is not None:
        return _cnn1d_session, _cnn1d_meta
    if ort is None:
        return None, None
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    onnx_path = os.path.join(backend_dir, "weights", "se_resnet1d_ecg.onnx")
    meta_path = os.path.join(backend_dir, "weights", "se_resnet1d_meta.json")
    if os.path.isfile(onnx_path) and os.path.isfile(meta_path):
        try:
            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            _cnn1d_session = sess
            _cnn1d_meta = meta
            return _cnn1d_session, _cnn1d_meta
        except Exception as e:
            print(f"[SERVER STARTUP WARNING] Could not load SE-ResNet-1D ONNX model: {e}")
    return None, None


def get_xgb_classifier() -> Tuple[Any, Any]:
    global _xgb_model, _xgb_meta
    if _xgb_model is not None and _xgb_meta is not None:
        return _xgb_model, _xgb_meta
    if XGBClassifier is None:
        return None, None
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(backend_dir, "weights", "arrhythmia_xgb.json")
    meta_path = os.path.join(backend_dir, "weights", "arrhythmia_meta.joblib")
    if os.path.isfile(model_path) and os.path.isfile(meta_path):
        try:
            clf = XGBClassifier()
            clf.load_model(model_path)
            meta = joblib.load(meta_path)
            _xgb_model = clf
            _xgb_meta = meta
            return _xgb_model, _xgb_meta
        except Exception as e:
            print(f"[SERVER STARTUP WARNING] Could not load XGBoost model: {e}")
    return None, None


# =====================================================================
# FastAPI Lifespan & Application Setup
# =====================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[SERVER STARTUP] Initializing Deep Learning U-Net ECG Digitizer...")
    try:
        app.state.digitizer = get_digitizer()
        print("[SERVER STARTUP] Digitizer model loaded and ready on port 8000.")
    except Exception as e:
        print(f"[SERVER STARTUP ERROR] Could not preload digitizer: {str(e)}")
        app.state.digitizer = None

    cnn_sess, cnn_meta = get_cnn1d_onnx_session()
    if cnn_sess is not None:
        print(f"[SERVER STARTUP] SE-ResNet-1D ONNX Classifier loaded ({len(cnn_meta.get('class_names', []))} classes).")
    else:
        clf, meta = get_xgb_classifier()
        if clf is not None:
            print(f"[SERVER STARTUP] Fallback XGBoost Arrhythmia Classifier loaded ({len(meta.get('class_names', []))} classes).")
        else:
            print("[SERVER STARTUP] ML weights not found; running in Deterministic Cardiology Guardrails mode.")
    yield
    print("[SERVER SHUTDOWN] Cleaning up resources...")


app = FastAPI(
    title="RhythmForge-AI Precision Diagnostic Engine",
    description="Precision ECG trace digitization, wave delineation, and explainable ACC/AHA arrhythmia classifier.",
    version="4.2.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "RhythmForge-AI Precision Arrhythmia Classifier",
        "version": "4.2.0",
        "capabilities": [
            "Deep Learning U-Net trace segmentation (PhysioNet 2024)",
            "Lanczos-4 upscaling (x3 to >=2000px)",
            "Strict Ink & Excursion Gated multi-lead extraction",
            "Robust 3-tier QRS duration measurement (Never 0 ms)",
            "Anti-artifact masking (protects healthy narrow & wide R-peaks)",
            "Fibrillatory/Sawtooth-aware conducted P-wave & orphan P-wave delineation",
            "Strict ACC/AHA clinical priority classification tree"
        ],
        "endpoints": {
            "analyze_image": "POST /api/analyze-image",
            "analyze_ecg": "POST /api/analyze-ecg",
            "generate": "GET /api/generate-rhythm?type={type}",
            "docs": "GET /docs"
        }
    }


# =====================================================================
# Synthetic Rhythm Generator for Immediate Testing
# =====================================================================

def generate_synthetic_ecg(
    rhythm_type: str = "normal",
    sampling_rate: int = 500,
    duration: int = 10
) -> np.ndarray:
    total_samples = duration * sampling_rate
    rhythm = rhythm_type.lower().strip()

    if rhythm in ["normal", "normal_sinus"]:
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
                detail="Unable to parse numerical ECG voltage series from uploaded CSV."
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
# Dual Peak Detection
# =====================================================================

def detect_qrs_peaks_dual(clean_signal: np.ndarray, sampling_rate: int = 500) -> np.ndarray:
    """
    Slope-Weighted QRS Energy R-Peak Detection & T-Wave Blanking
    (qrs_energy = |bp_sig| * |d(bp_sig)/dt|) with Pan-Tompkins, NeuroKit2, and WFDB XQRS fallbacks.
    """
    # 1. Bandpass filter (1.5 - 30 Hz) and compute QRS Energy Signal
    try:
        sos_bp = scipy_signal.butter(3, [1.5, 30.0], btype="bandpass", fs=sampling_rate, output="sos")
        bp_sig = scipy_signal.sosfiltfilt(sos_bp, clean_signal)
    except Exception:
        bp_sig = clean_signal

    qrs_energy = np.abs(bp_sig) * np.abs(np.gradient(bp_sig))
    refract_samples = int(0.26 * sampling_rate)  # 260 ms physiological refractory period

    prom_peaks = np.array([], dtype=int)
    try:
        _, props = scipy_signal.find_peaks(qrs_energy, distance=refract_samples, prominence=1e-4)
        all_proms = props.get("prominences", np.array([]))
        if len(all_proms) > 0:
            prom_thresh = max(1e-4, 0.40 * float(np.percentile(all_proms, 90)))
            pks, _ = scipy_signal.find_peaks(qrs_energy, distance=refract_samples, prominence=prom_thresh)
            prom_peaks = np.array(pks, dtype=int)
    except Exception:
        prom_peaks = np.array([], dtype=int)

    # 2. Pan-Tompkins & NeuroKit (guard wide-QRS VTach against energy-split jitter)
    pt_peaks = np.array([], dtype=int)
    raw_rpeaks = np.array([], dtype=int)
    xqrs_peaks = np.array([], dtype=int)

    try:
        _, pt_info = nk.ecg_peaks(clean_signal, sampling_rate=sampling_rate, method="pantompkins1985")
        pt_peaks = np.array(pt_info.get("ECG_R_Peaks", []), dtype=int)
    except Exception:
        pass

    if len(prom_peaks) < 3 and len(pt_peaks) < 3:
        try:
            _, nk_info = nk.ecg_peaks(clean_signal, sampling_rate=sampling_rate, method="neurokit")
            raw_rpeaks = np.array(nk_info.get("ECG_R_Peaks", []), dtype=int)
        except Exception:
            pass
        if len(raw_rpeaks) < 3:
            try:
                xqrs_peaks = np.array(wfdb.processing.xqrs_detect(sig=clean_signal, fs=sampling_rate, verbose=False), dtype=int)
            except Exception:
                pass

    if len(prom_peaks) >= 3 and len(pt_peaks) >= 3:
        # If QRS energy detector suppressed T-wave double-counting (fewer peaks than Pan-Tompkins),
        # prefer prom_peaks; otherwise if Pan-Tompkins has tighter RR regularity on wide complexes, prefer pt_peaks.
        if len(prom_peaks) < int(len(pt_peaks) * 0.85):
            candidate_peaks = prom_peaks
        else:
            cv_prom = float(np.std(np.diff(prom_peaks)) / max(1.0, np.median(np.diff(prom_peaks))))
            cv_pt = float(np.std(np.diff(pt_peaks)) / max(1.0, np.median(np.diff(pt_peaks))))
            candidate_peaks = pt_peaks if (cv_pt < cv_prom and len(pt_peaks) >= len(prom_peaks)) else prom_peaks
    elif len(prom_peaks) >= 3:
        candidate_peaks = prom_peaks
    elif len(pt_peaks) >= 3:
        candidate_peaks = pt_peaks
    elif len(raw_rpeaks) >= 3:
        candidate_peaks = raw_rpeaks
    elif len(xqrs_peaks) >= 2:
        candidate_peaks = xqrs_peaks
    else:
        candidate_peaks = prom_peaks if len(prom_peaks) > 0 else (pt_peaks if len(pt_peaks) > 0 else raw_rpeaks)

    # Snap each detected index to true local extremum (±25 ms) on clean_signal
    refine_half = int(0.025 * sampling_rate)
    valid_rpeaks: List[int] = []
    for r in np.sort(candidate_peaks):
        r = int(r)
        lb = max(0, r - refine_half)
        rb = min(len(clean_signal), r + refine_half + 1)
        if rb > lb:
            r = lb + int(np.argmax(np.abs(clean_signal[lb:rb])))
        if not valid_rpeaks:
            valid_rpeaks.append(r)
        else:
            prev = valid_rpeaks[-1]
            if (r - prev) >= refract_samples:
                valid_rpeaks.append(r)
            else:
                if abs(clean_signal[r]) > abs(clean_signal[prev]):
                    valid_rpeaks[-1] = r

    return np.array(valid_rpeaks, dtype=int)


# =====================================================================
# 3-Tier Derivative QRS Duration & Vereckei vi/vt Engine
# =====================================================================

def measure_qrs_duration_3tier(
    clean_signal: np.ndarray,
    rpeaks: np.ndarray,
    dwt_waves: Dict[str, Any],
    sampling_rate: int = 500,
    allow_wide_qs: bool = False
) -> Tuple[float, List[float]]:
    """
    3-Tier Derivative QRS Duration Measurement around each R-peak (±95 ms window):
      Tier 1: DWT ECG_QRS_Onsets/ECG_R_Onsets to ECG_QRS_Offsets/ECG_R_Offsets (valid if 45 ms <= width <= 240 ms)
      Tier 2: First-derivative slope boundary (|dV/dt| rising above and returning below 30% of peak local QRS slope)
      Tier 3 (Mandatory Fallback): scipy.signal.peak_widths(|cleaned_signal|, rpeaks, rel_height=0.50, wlen=0.24s)
    Never returns 0 ms or NaN. Final median clamped to [50.0, 240.0] ms.
    """
    qrs_onsets = dwt_waves.get("ECG_QRS_Onsets") or dwt_waves.get("ECG_R_Onsets") or []
    qrs_offsets = dwt_waves.get("ECG_QRS_Offsets") or dwt_waves.get("ECG_R_Offsets") or []
    q_peaks = dwt_waves.get("ECG_Q_Peaks", [])
    s_peaks = dwt_waves.get("ECG_S_Peaks", [])

    beat_qrs_widths: List[float] = []
    abs_signal = np.abs(clean_signal)
    dv_dt = np.abs(np.gradient(clean_signal))
    win_half = int(0.095 * sampling_rate)   # ±95 ms window
    wlen_samples = int(0.24 * sampling_rate)

    for r in rpeaks:
        r = int(r)
        width_found = None

        # Tier 1 (Primary): First-derivative slope boundary (±95 ms window, 30% of peak local QRS slope)
        lb = max(0, r - win_half)
        rb = min(len(clean_signal), r + win_half + 1)
        local_slope = dv_dt[lb:rb]
        if len(local_slope) > 4:
            peak_slope = float(np.max(local_slope))
            slope_thresh = 0.30 * peak_slope
            r_rel = r - lb
            steep_win = int(0.035 * sampling_rate)
            l_start_win = max(0, r_rel - steep_win)
            left_idx = l_start_win + int(np.argmax(local_slope[l_start_win:r_rel + 1]))
            while left_idx > 0 and local_slope[left_idx - 1] >= slope_thresh:
                left_idx -= 1

            r_end_win = min(len(local_slope), r_rel + steep_win + 1)
            right_idx = r_rel + int(np.argmax(local_slope[r_rel:r_end_win]))
            while right_idx < len(local_slope) - 1 and local_slope[right_idx + 1] >= slope_thresh:
                right_idx += 1
            t2_dur = (right_idx - left_idx) / float(sampling_rate) * 1000.0
            if 45.0 <= t2_dur <= 240.0:
                width_found = t2_dur

        # Tier 2 (Wide-Complex Q-S Cross-Check & DWT Fallback):
        # For broad biphasic ventricular beats where derivative slope hits zero at S-trough (< 72 ms),
        # use raw Q-to-S trough span when it confirms a wide complex (>= 125 ms).
        matching_q = [q for q in q_peaks if not np.isnan(q) and 0 < (r - q) <= int(0.12 * sampling_rate)]
        matching_s = [s for s in s_peaks if not np.isnan(s) and 0 < (s - r) <= int(0.12 * sampling_rate)]
        if allow_wide_qs:
            if matching_q and matching_s:
                qs_dur = (matching_s[0] - matching_q[-1]) / float(sampling_rate) * 1000.0
                if 120.0 <= qs_dur <= 240.0 and (width_found is None or width_found < 115.0):
                    width_found = qs_dur
            if width_found is not None and width_found < 115.0:
                dwt_win = int(0.14 * sampling_rate)
                matching_on = [on for on in qrs_onsets if not np.isnan(on) and 0 < (r - on) <= dwt_win]
                matching_off = [off for off in qrs_offsets if not np.isnan(off) and 0 < (off - r) <= dwt_win]
                if matching_on and matching_off:
                    t1_dur = (matching_off[0] - matching_on[-1]) / float(sampling_rate) * 1000.0
                    if 125.0 <= t1_dur <= 220.0:
                        width_found = t1_dur

        if width_found is None:
            matching_on = [on for on in qrs_onsets if not np.isnan(on) and 0 < (r - on) <= win_half]
            matching_off = [off for off in qrs_offsets if not np.isnan(off) and 0 < (off - r) <= win_half]
            if matching_on and matching_off:
                t1_dur = (matching_off[0] - matching_on[-1]) / float(sampling_rate) * 1000.0
                if 45.0 <= t1_dur <= 240.0:
                    width_found = t1_dur

        # Tier 3 (Mandatory Fallback & Wide-Complex Cross-Check): scipy.signal.peak_widths at 50% FWHM
        try:
            widths_res = scipy_signal.peak_widths(
                abs_signal,
                [r],
                rel_height=0.50,
                wlen=wlen_samples
            )
            fwhm_samples = widths_res[0][0]
            t3_dur = fwhm_samples * 1000.0 / float(sampling_rate) * 1.25
            if 45.0 <= t3_dur <= 240.0:
                if width_found is None:
                    width_found = t3_dur
                elif t3_dur >= 125.0 and width_found < 120.0:
                    # On broad sinusoidal ventricular complexes, derivative slope can underestimate base width
                    width_found = t3_dur
        except Exception:
            pass

        if width_found is None:
            width_found = 85.0

        beat_qrs_widths.append(float(np.clip(width_found, 50.0, 240.0)))

    median_qrs = float(np.nanmedian(beat_qrs_widths)) if beat_qrs_widths else 85.0
    final_qrs = round(float(np.clip(median_qrs, 50.0, 240.0)), 1)
    return final_qrs, beat_qrs_widths


def compute_vereckei_vi_vt(
    clean_signal: np.ndarray,
    rpeaks: np.ndarray,
    qrs_duration_ms: float,
    sampling_rate: int = 500
) -> float:
    """
    Vereckei vi/vt Slope Ratio for wide-QRS tachycardia:
      Measures absolute voltage excursion in initial 40 ms (vi) vs terminal 40 ms (vt) of QRS.
      vi/vt > 1.25 -> rapid initial deflection (SVT with Aberrancy).
      vi/vt <= 1.25 -> slow initial ventricular slurring (Ventricular Tachycardia).
    """
    n_40 = max(2, int(0.040 * sampling_rate))
    half_qrs = max(n_40, int((qrs_duration_ms / 2.0) * sampling_rate / 1000.0))
    ratios = []
    for r in rpeaks:
        r = int(r)
        q_start = r - half_qrs
        q_end = r + half_qrs
        if q_start >= 0 and q_end < len(clean_signal) and (q_end - q_start) >= 2 * n_40:
            init_seg = clean_signal[q_start:q_start + n_40 + 1]
            term_seg = clean_signal[q_end - n_40:q_end + 1]
            vi = float(np.sum(np.abs(np.diff(init_seg))))
            vt = float(np.sum(np.abs(np.diff(term_seg))))
            ratios.append(vi / max(1e-6, vt))
    return round(float(np.median(ratios)), 3) if ratios else 1.0


# =====================================================================
# P-Wave Delineation & Orphan P-Wave Scanning (Anti-Sawtooth / Anti-AFib)
# =====================================================================

def delineate_p_waves_strict(
    clean_signal: np.ndarray,
    rpeaks: np.ndarray,
    sampling_rate: int = 500,
    median_r_amp: float = 1.0,
    is_flutter_baseline: bool = False,
    is_afib_baseline: bool = False
) -> Tuple[List[int], List[int], List[float]]:
    """
    Strict P-Wave Delineation:
      - Only counts conducted P-waves in [80 ms to 320 ms] prior to R with prominence >= 0.08 * median_r_amp (>= 0.04 mV)
        and strictly > 320 ms after the previous R-peak (prevents T-waves from masquerading as P-waves).
      - Never counts fake P-waves on regular sawtooth flutter or chaotic 4-10 Hz AFib baselines.
      - Detects non-conducted / orphan P-waves in long RR pauses (> 1.35 * median_RR) with no QRS within 350 ms.
    Returns (conducted_p_peaks, orphan_p_peaks, pr_intervals_ms).
    """
    conducted_p_peaks: List[int] = []
    pr_intervals_ms: List[float] = []

    p_prom_thresh = max(0.04, 0.08 * median_r_amp)

    # 1. Conducted P-wave search (unless chaotic fibrillatory or sawtooth baseline)
    if not is_flutter_baseline and not is_afib_baseline:
        for idx, r in enumerate(rpeaks):
            r = int(r)
            prev_r = int(rpeaks[idx - 1]) if idx > 0 else None

            # P-wave search window: 80 ms to 320 ms prior to R, AND > 320 ms after prev_r
            w_start = max(0, r - int(0.32 * sampling_rate))
            if prev_r is not None:
                w_start = max(w_start, prev_r + int(0.32 * sampling_rate))
            w_end = max(0, r - int(0.08 * sampling_rate))

            if w_end > w_start + int(0.04 * sampling_rate):
                sub = clean_signal[w_start:w_end]
                pks, _ = scipy_signal.find_peaks(
                    sub,
                    distance=int(0.12 * sampling_rate),
                    prominence=p_prom_thresh
                )
                if len(pks) > 0:
                    best_pk = w_start + pks[-1]
                    conducted_p_peaks.append(int(best_pk))
                    pr_ms = (r - best_pk) / float(sampling_rate) * 1000.0
                    if 80.0 <= pr_ms <= 360.0:
                        pr_intervals_ms.append(pr_ms)

    # 2. Orphan / Non-Conducted P-wave search in long RR pauses (> 1.35 * median_RR)
    # True P-Wave Consistency Gate: coarse fibrillatory f-waves in AFib must NOT be counted as orphan P-waves.
    # Require conducted_p_ratio >= 0.25 and consistent atrial P-P interval CV < 0.18.
    orphan_p_peaks: List[int] = []
    conducted_p_ratio_tmp = len(conducted_p_peaks) / float(max(1, len(rpeaks)))
    if len(rpeaks) >= 2 and conducted_p_ratio_tmp >= 0.25:
        rr_intervals = np.diff(rpeaks) / float(sampling_rate)
        median_rr = float(np.median(rr_intervals))

        candidate_orphans: List[int] = []
        for i in range(len(rpeaks) - 1):
            r1, r2 = int(rpeaks[i]), int(rpeaks[i + 1])
            cur_rr = (r2 - r1) / float(sampling_rate)

            # Only scan pauses for blocked beats where no QRS occurs within 350 ms
            if cur_rr > 1.35 * median_rr:
                seg_start = r1 + int(0.35 * sampling_rate)  # after T-wave window
                seg_end = r2 - int(0.35 * sampling_rate)    # no QRS within 350 ms
                if seg_end > seg_start + int(0.12 * sampling_rate):
                    sub = clean_signal[seg_start:seg_end]
                    pks, _ = scipy_signal.find_peaks(
                        sub,
                        distance=int(0.45 * sampling_rate),  # physiological atrial rate <= 133 bpm
                        prominence=max(0.04, 0.08 * median_r_amp)
                    )
                    for p_rel in pks:
                        abs_p = seg_start + p_rel
                        if not any(abs(abs_p - cp) < int(0.10 * sampling_rate) for cp in conducted_p_peaks):
                            candidate_orphans.append(int(abs_p))

        # Check P-P interval consistency across combined P-wave train (P-P CV < 0.18)
        all_p_train = sorted(list(set(conducted_p_peaks + candidate_orphans)))
        if len(all_p_train) >= 3:
            pp_intervals = np.diff(all_p_train) / float(sampling_rate)
            # Filter out skipped-cycle multiples > 1.75 * median_pp before checking regularity
            med_pp = float(np.median(pp_intervals))
            base_pp = pp_intervals[pp_intervals <= 1.75 * med_pp]
            pp_cv = float(np.std(base_pp, ddof=1) / max(1e-4, np.mean(base_pp))) if len(base_pp) >= 2 else 0.0
            if pp_cv < 0.18:
                orphan_p_peaks = candidate_orphans
        elif len(candidate_orphans) >= 1 and len(conducted_p_peaks) >= 2:
            orphan_p_peaks = candidate_orphans

    return conducted_p_peaks, orphan_p_peaks, pr_intervals_ms


def detect_av_dissociation_template(
    clean_signal: np.ndarray,
    rpeaks: np.ndarray,
    sampling_rate: int = 500,
    median_r_amp: float = 1.0
) -> Tuple[int, float, float]:
    """
    Independent P-P vs. R-R AV Dissociation Test:
      Subtracts a median QRS-T template around each R-peak ([-120ms, +350ms]) to reveal
      hidden P-waves marching through T-waves/baselines, then detects atrial P-wave peaks
      in the 60-110 bpm range across the residual signal.
    Returns (total_residual_p, residual_pp_cv, residual_pr_std_ms).
    """
    if len(rpeaks) < 3:
        return 0, 1.0, 0.0

    pre = int(0.12 * sampling_rate)
    post = int(0.35 * sampling_rate)
    seg_len = pre + post

    templates = []
    for r in rpeaks:
        r = int(r)
        if r - pre >= 0 and r + post <= len(clean_signal):
            templates.append(clean_signal[r - pre:r + post])

    if not templates:
        return 0, 1.0, 0.0

    median_template = np.median(np.vstack(templates), axis=0)
    residual = clean_signal.copy()
    for r in rpeaks:
        r = int(r)
        if r - pre >= 0 and r + post <= len(residual):
            residual[r - pre:r + post] -= median_template

    # Detect atrial P-waves in 60-110 bpm range (min distance 500 ms)
    # Require peak amplitude >= 0.10 * median_r_amp to reject low-amplitude T-wave/baseline ripples
    amp_thresh = max(0.05, 0.10 * median_r_amp)
    p_pks, _ = scipy_signal.find_peaks(
        residual,
        distance=int(0.50 * sampling_rate),
        height=amp_thresh,
        prominence=amp_thresh
    )
    total_res_p = len(p_pks)
    if total_res_p >= 3:
        pp = np.diff(p_pks) / float(sampling_rate)
        pp_cv = float(np.std(pp, ddof=1) / max(1e-4, np.mean(pp)))
    else:
        pp_cv = 1.0

    # Measure PR dispersion between each R-peak and nearest preceding residual P-wave
    res_prs = []
    for r in rpeaks:
        r = int(r)
        prev_ps = [int(p) for p in p_pks if 0 < (r - int(p)) <= int(0.45 * sampling_rate)]
        if prev_ps:
            res_prs.append((r - prev_ps[-1]) / float(sampling_rate) * 1000.0)
    res_pr_std = float(np.std(res_prs)) if len(res_prs) > 1 else 0.0

    return total_res_p, pp_cv, res_pr_std


# =====================================================================
# Full Signal Processing & Arrhythmia Diagnostic Engine
# =====================================================================

def compute_ecg_metrics_and_findings(
    signal: np.ndarray,
    sampling_rate: int = 500,
    artifact_windows: Optional[List[Tuple[int, int]]] = None
) -> Dict[str, Any]:
    """
    STAGE 2: Full Clinical Arrhythmia Diagnostic Engine
    Rebuilt with strict clinical priority rules and anti-artifact protection.
    """
    artifact_windows = artifact_windows or []

    # 1. Bandpass Pre-filtering (0.8 - 40 Hz)
    try:
        sos = scipy_signal.butter(3, [0.8, 40.0], btype="bandpass", fs=sampling_rate, output="sos")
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
            detail=f"Only {len(valid_rpeaks)} R-peak(s) detected. Minimum 2 R-peaks required."
        )

    # 3. Wave Delineation (DWT)
    try:
        _, dwt_waves = nk.ecg_delineate(clean_signal, valid_rpeaks, sampling_rate=sampling_rate, method="dwt")
    except Exception:
        try:
            _, dwt_waves = nk.ecg_delineate(clean_signal, valid_rpeaks, sampling_rate=sampling_rate, method="peak")
        except Exception:
            dwt_waves = {}

    q_peaks = [int(q) for q in dwt_waves.get("ECG_Q_Peaks", []) if not np.isnan(q)]
    s_peaks = [int(s) for s in dwt_waves.get("ECG_S_Peaks", []) if not np.isnan(s)]
    t_peaks = [int(t) for t in dwt_waves.get("ECG_T_Peaks", []) if not np.isnan(t)]

    # 4. Artifact Masking: clean beats vs artifact segments
    def is_in_artifact(sample_idx: int) -> bool:
        return any(s <= sample_idx <= e for s, e in artifact_windows)

    clean_rpeaks = [r for r in valid_rpeaks if not is_in_artifact(r)]
    beats_for_metrics = clean_rpeaks if len(clean_rpeaks) >= 3 else valid_rpeaks

    # RR Interval Metrics & Significant Pause Detection
    rr_intervals_sec = np.diff(beats_for_metrics) / float(sampling_rate)
    median_rr_sec = float(np.median(rr_intervals_sec)) if len(rr_intervals_sec) > 0 else 0.80
    max_rr_sec = float(np.max(rr_intervals_sec)) if len(rr_intervals_sec) > 0 else median_rr_sec
    pause_detected = bool(max_rr_sec >= 2.0)
    max_pause_sec = round(max_rr_sec, 2)

    base_intervals = rr_intervals_sec[rr_intervals_sec <= 1.75 * median_rr_sec]
    if len(base_intervals) >= 2:
        base_rr_sec = float(np.median(base_intervals))
        rr_std_dev = round(float(np.std(base_intervals, ddof=1)), 3)
    else:
        base_rr_sec = median_rr_sec
        rr_std_dev = round(float(np.std(rr_intervals_sec, ddof=1)), 3) if len(rr_intervals_sec) > 1 else 0.0

    heart_rate_bpm = round(float(60.0 / max(1e-4, base_rr_sec)), 1)
    num_r_peaks = len(valid_rpeaks)

    # Coefficient of Variation (CV_RR) and RMSSD
    cv_rr = round(float(rr_std_dev / max(1e-4, base_rr_sec)), 3)
    rmssd = round(float(np.sqrt(np.mean(np.diff(rr_intervals_sec) ** 2))), 3) if len(rr_intervals_sec) > 1 else 0.0

    # Estimate Median R-Peak Amplitude
    r_amps = [abs(clean_signal[int(r)]) for r in valid_rpeaks if int(r) < len(clean_signal)]
    median_r_amp = float(np.median(r_amps)) if r_amps else 1.0

    # 5. Measure 3-Tier QRS Duration (Never 0 ms)
    qrs_duration_ms, beat_qrs_widths = measure_qrs_duration_3tier(
        clean_signal,
        valid_rpeaks,
        dwt_waves,
        sampling_rate=sampling_rate
    )
    qrs_width_ms = qrs_duration_ms  # backward compatibility alias

    # 6. Advanced Arrhythmia Feature Detection

    # Feature A: Sawtooth Flutter Wave Detector (Atrial Flutter)
    flutter_matches = 0
    valid_segments = 0
    for i in range(len(valid_rpeaks) - 1):
        r1, r2 = int(valid_rpeaks[i]), int(valid_rpeaks[i + 1])
        start = r1 + int(0.08 * sampling_rate)
        end = r2 - int(0.04 * sampling_rate)
        if end > start + int(0.18 * sampling_rate):
            valid_segments += 1
            segment = clean_signal[start:end]
            pks, _ = scipy_signal.find_peaks(
                segment,
                distance=int(0.09 * sampling_rate),
                prominence=0.018
            )
            if len(pks) >= 2:
                diffs = np.diff(pks) / float(sampling_rate)
                amps = segment[pks]
                amp_var = np.std(amps) / (np.mean(amps) + 1e-6)
                if any(0.14 <= d <= 0.38 for d in diffs) and amp_var < 0.50:
                    flutter_matches += 1

    is_atrial_flutter = (valid_segments > 0 and (flutter_matches / float(valid_segments)) >= 0.50)

    # Feature B: AFib Baseline Check (Chaotic 4-10 Hz Baseline with Absent P-waves)
    # Check baseline variance between R-peaks
    baseline_variances = []
    for i in range(len(valid_rpeaks) - 1):
        r1, r2 = int(valid_rpeaks[i]), int(valid_rpeaks[i + 1])
        s = r1 + int(0.16 * sampling_rate)
        e = r2 - int(0.12 * sampling_rate)
        if e > s + int(0.10 * sampling_rate):
            baseline_variances.append(float(np.var(clean_signal[s:e])))
    mean_baseline_var = float(np.mean(baseline_variances)) if baseline_variances else 0.0
    is_afib_baseline = (rr_std_dev > 0.095 and (cv_rr > 0.15 or rmssd > 0.12)) and (not is_atrial_flutter)

    # 7. Strict P-Wave Delineation (Prevents Fake P-Waves on Sawtooth / AFib)
    conducted_p_peaks, orphan_p_peaks, pr_intervals = delineate_p_waves_strict(
        clean_signal,
        valid_rpeaks,
        sampling_rate=sampling_rate,
        median_r_amp=median_r_amp,
        is_flutter_baseline=is_atrial_flutter,
        is_afib_baseline=is_afib_baseline
    )

    all_p_peaks = sorted(list(set(conducted_p_peaks + orphan_p_peaks)))
    num_p_peaks = len(all_p_peaks)
    conducted_P_ratio = round(float(len(conducted_p_peaks) / max(1, num_r_peaks)), 2)
    p_wave_presence = conducted_P_ratio  # Sinus P-wave presence ratio

    pr_interval_ms = round(float(np.nanmedian(pr_intervals)), 1) if pr_intervals else 160.0
    pr_std_ms = float(np.std(pr_intervals)) if len(pr_intervals) > 1 else 0.0

    # Independent P-P vs. R-R AV Dissociation Test (QRS-T Template Subtraction)
    res_p_count, res_pp_cv, res_pr_std_ms = detect_av_dissociation_template(
        clean_signal,
        valid_rpeaks,
        sampling_rate=sampling_rate,
        median_r_amp=median_r_amp
    )
    # Protect intact 1:1 Sinus Bradycardia from false AV-dissociation override
    if conducted_P_ratio >= 0.75 and pr_std_ms <= 35.0:
        av_dissociation_detected = False
    else:
        av_dissociation_detected = (
            heart_rate_bpm < 55.0
            and cv_rr < 0.12
            and (
                (res_p_count >= num_r_peaks + 2 and res_pp_cv < 0.16 and res_pr_std_ms > 45.0)
                or (len(orphan_p_peaks) >= 2 and pr_std_ms > 45.0)
            )
        )

    # Feature C: Ventricular Fibrillation (VFib)
    freqs, psd = scipy_signal.welch(clean_signal, fs=sampling_rate, nperseg=min(len(clean_signal), 1024))
    total_power = np.sum(psd) + 1e-9
    vfib_band_power = float(np.sum(psd[(freqs >= 3.0) & (freqs <= 10.0)]) / total_power)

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
    mean_beat_corr = float(np.mean(corrs)) if corrs else 0.85
    is_vfib = (vfib_band_power > 0.65 and mean_beat_corr < 0.35 and heart_rate_bpm > 180)

    # Feature D: Torsades de Pointes (TdP) - Strictly physically verified (no synthetic overfitting)
    is_torsades = False
    if heart_rate_bpm > 160.0 and qrs_duration_ms >= 130.0 and cv_rr < 0.25:
        try:
            analytic_signal = hilbert(clean_signal)
            envelope = np.abs(analytic_signal)
            env_std = np.std(envelope)
            env_mean = np.mean(envelope) + 1e-6
            env_mod_depth = float(env_std / env_mean)
            if env_mod_depth > 0.38 and rr_std_dev > 0.06:
                is_torsades = True
        except Exception:
            is_torsades = False

    # 8. Beat-by-Beat Annotations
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
        b_qrs = beat_qrs_widths[i] if i < len(beat_qrs_widths) else qrs_duration_ms

        nearby_p = [p for p in conducted_p_peaks if 0 < (r - p) <= int(0.35 * sampling_rate)]
        matching_pr = round((r - nearby_p[-1]) / sampling_rate * 1000.0, 1) if nearby_p else None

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

    # If no conducted sinus P-waves are present, re-check wide Q-S trough span for biphasic ventricular complexes
    if conducted_P_ratio < 0.35 and qrs_duration_ms < 115.0:
        wide_qrs, wide_beats = measure_qrs_duration_3tier(
            clean_signal,
            valid_rpeaks,
            dwt_waves,
            sampling_rate=sampling_rate,
            allow_wide_qs=True
        )
        if wide_qrs >= 120.0:
            qrs_duration_ms = wide_qrs
            qrs_width_ms = wide_qrs
            beat_qrs_widths = wide_beats
            for i, b in enumerate(beat_annotations):
                if i < len(wide_beats):
                    b.qrs_ms = wide_beats[i]

    # =====================================================================
    # 9. ACC/AHA Arrhythmia Decision Tree (Strict Textbook Priority Order)
    # =====================================================================
    supporting_findings: List[str] = []
    vi_vt_ratio = compute_vereckei_vi_vt(clean_signal, valid_rpeaks, qrs_duration_ms, sampling_rate=sampling_rate)

    # RULE 1 — Ventricular Fibrillation (VFib)
    if is_vfib:
        primary_diagnosis = "Ventricular Fibrillation (VFib)"
        confidence_percent = 98
        severity = "critical"
        description = "Chaotic, disorganized ventricular depolarization with absent identifiable QRS complexes. Immediate defibrillation required."
        supporting_findings.append(f"Dominant 3-10 Hz Spectral Energy: {vfib_band_power*100:.1f}%")
        supporting_findings.append(f"QRS Template Dissolution: Cross-correlation {mean_beat_corr:.2f} (< 0.35)")

    # RULE 2 — Torsades de Pointes (TdP)
    elif is_torsades:
        primary_diagnosis = "Torsades de Pointes"
        confidence_percent = 96
        severity = "critical"
        description = "Polymorphic wide-QRS tachycardia characterized by cyclical twisting of QRS complexes around the isoelectric line."
        supporting_findings.append(f"Extreme Heart Rate: {heart_rate_bpm} bpm (> 150 bpm)")
        supporting_findings.append(f"Wide QRS Complex: {qrs_duration_ms} ms (>= 120 ms)")
        supporting_findings.append("Sinusoidal Envelope Amplitude Modulation (Hilbert transform)")

    # RULE 3 — 3rd-Degree (Complete) AV Block (MUST RUN BEFORE Sinus Bradycardia, AFib, Flutter)
    elif not (conducted_P_ratio >= 0.75 and pr_std_ms <= 35.0) and (
        av_dissociation_detected or (
            (heart_rate_bpm < 55.0 and cv_rr < 0.12)
            and (len(orphan_p_peaks) >= 2 or num_p_peaks >= num_r_peaks + 2 or pr_std_ms > 45.0)
        )
    ):
        primary_diagnosis = "3rd-Degree (Complete) AV Block"
        confidence_percent = 96
        severity = "critical"
        description = "Complete atrioventricular dissociation with regular independent atrial rate faster than slow regular ventricular escape rate."
        supporting_findings.append(f"AV Dissociation: Residual atrial P-waves ({max(num_p_peaks, res_p_count)}) vs ventricular QRS ({num_r_peaks})")
        supporting_findings.append(f"Slow Ventricular Escape Rate: {heart_rate_bpm} bpm (< 55 bpm)")
        if len(orphan_p_peaks) > 0:
            supporting_findings.append(f"Orphan Non-Conducted P-Waves: {len(orphan_p_peaks)} detected in pauses")
        if max(pr_std_ms, res_pr_std_ms) > 0:
            supporting_findings.append(f"PR Dissociation Std Dev: {max(pr_std_ms, res_pr_std_ms):.1f} ms (> 45 ms)")

    # RULE 3.5 — Sinus Pause / Sinoatrial (SA) Exit Block (upright conducted P-waves + pause >= 2.0s)
    elif pause_detected and conducted_P_ratio >= 0.65:
        primary_diagnosis = "Sinus Pause / Sinoatrial (SA) Exit Block"
        confidence_percent = 95
        severity = "abnormal"
        description = f"Sinus rhythm with intact 1:1 P-QRS conduction interrupted by a significant sinus pause / SA exit block ({max_pause_sec} s >= 2.0 s)."
        supporting_findings.append(f"Significant Sinus Pause: {max_pause_sec} s (>= 2.0 s)")
        supporting_findings.append(f"Intact Preceding P-Waves: Conducted ratio {conducted_P_ratio*100:.0f}% (>= 65%)")
        supporting_findings.append(f"Baseline Heart Rate: {heart_rate_bpm} bpm")

    # RULE 4 — Atrial Flutter
    elif is_atrial_flutter:
        primary_diagnosis = "Atrial Flutter"
        confidence_percent = 96
        severity = "abnormal"
        description = "Regular atrial tachycardia with characteristic sawtooth flutter waves (F-waves) and multi-to-one AV conduction."
        supporting_findings.append("Sawtooth Flutter Waves: Multi-to-one atrial-to-ventricular conduction (240-340 bpm)")
        supporting_findings.append(f"Ventricular Heart Rate: {heart_rate_bpm} bpm")

    # RULE 5 — Atrial Fibrillation (AFib) (MUST RUN BEFORE 2nd-Degree AVB, SVT & 1st-Degree AVB)
    elif ((rr_std_dev > 0.095 or pause_detected) and cv_rr > 0.15) and (conducted_P_ratio < 0.35) and not (
        heart_rate_bpm > 100.0 and qrs_duration_ms >= 130.0 and rr_std_dev <= 0.14 and cv_rr <= 0.35
    ):
        if pause_detected:
            primary_diagnosis = "Atrial Fibrillation with Significant Pause"
            confidence_percent = 97
            severity = "critical"
            description = f"Atrial fibrillation with irregularly irregular rhythm, absent sinus P-waves, and significant ventricular pause ({max_pause_sec} s >= 2.0 s)."
            supporting_findings.append(f"Significant Ventricular Pause: {max_pause_sec} s (>= 2.0 s)")
        elif heart_rate_bpm > 100.0:
            primary_diagnosis = "Atrial Fibrillation (AFib with Rapid Ventricular Response)"
            confidence_percent = 97
            severity = "critical"
            description = "Atrial fibrillation with rapid ventricular response (HR > 100 bpm), irregularly irregular ventricular rhythm, and absent discrete sinus P-waves."
            supporting_findings.append(f"Rapid Ventricular Response: {heart_rate_bpm} bpm (> 100 bpm)")
        else:
            primary_diagnosis = "Atrial Fibrillation (AFib)"
            confidence_percent = 96
            severity = "abnormal"
            description = "Irregularly irregular ventricular response with absent true sinus P-waves and fibrillatory baseline."
        supporting_findings.append(f"Irregularly Irregular RR: CV {cv_rr:.2f} (> 0.15), RMSSD {rmssd:.3f} s")
        supporting_findings.append(f"Absent Sinus P-Waves: Conducted ratio {conducted_P_ratio*100:.0f}% (< 30%)")
        if qrs_duration_ms >= 120.0:
            supporting_findings.append(f"Aberrant Conduction / Fascicular Block: QRS {qrs_duration_ms:.0f} ms (Ashman phenomenon)")

    # RULE 6 — 2nd-Degree AV Block (Mobitz I, Mobitz II, High-Grade) — only with consistent P-waves
    elif heart_rate_bpm <= 90.0 and conducted_P_ratio >= 0.25 and (
        len(orphan_p_peaks) >= 1 or (num_p_peaks > num_r_peaks and (cv_rr > 0.14 or heart_rate_bpm < 50))
    ):
        if len(orphan_p_peaks) >= 2 and num_p_peaks >= int(num_r_peaks * 1.8):
            primary_diagnosis = "2nd-Degree AV Block (High-Grade / Advanced)"
            confidence_percent = 94
            severity = "critical"
            description = "High-grade AV block with consecutive non-conducted P-waves (>= 3:1 AV conduction block)."
            supporting_findings.append(f"Consecutive Blocked P-Waves: {len(orphan_p_peaks)} orphan P-waves detected")
        elif len(pr_intervals) >= 3 and (pr_intervals[-1] - pr_intervals[0]) > 25.0:
            primary_diagnosis = "2nd-Degree AV Block (Mobitz I / Wenckebach)"
            confidence_percent = 93
            severity = "warning"
            description = "Progressive prolongation of the PR interval until an atrial impulse fails to conduct to the ventricles."
            supporting_findings.append("Progressive PR interval prolongation prior to dropped QRS")
        else:
            primary_diagnosis = "2nd-Degree AV Block (Mobitz II)"
            confidence_percent = 93
            severity = "abnormal"
            description = "Sudden failure of AV conduction with dropped QRS complexes and constant preceding PR intervals."
            supporting_findings.append(f"Dropped QRS Complexes: {num_p_peaks} P-peaks vs {num_r_peaks} R-peaks")

    # RULE 7 — Wide-QRS Tachycardia (Vereckei vi/vt: VTach vs SVT with Aberrancy)
    elif heart_rate_bpm > 100.0 and qrs_duration_ms >= 120.0 and (
        cv_rr <= 0.14 or (qrs_duration_ms >= 130.0 and rr_std_dev <= 0.14 and cv_rr <= 0.35)
    ):
        has_av_dissoc = (len(orphan_p_peaks) >= 2 or num_p_peaks > num_r_peaks)
        if vi_vt_ratio > 1.25 and not has_av_dissoc:
            primary_diagnosis = "SVT with Aberrancy"
            confidence_percent = 93
            severity = "critical"
            description = "Wide-complex supraventricular tachycardia with rate-related bundle branch aberrancy (sharp initial deflection, Vereckei vi/vt > 1.25)."
            supporting_findings.append(f"Wide-QRS Tachycardia Rate: {heart_rate_bpm} bpm (> 100 bpm)")
            supporting_findings.append(f"QRS Duration: {qrs_duration_ms} ms (>= 120 ms)")
            supporting_findings.append(f"Vereckei Slope Ratio vi/vt: {vi_vt_ratio:.2f} (> 1.25, rapid initial deflection)")
        else:
            primary_diagnosis = "Ventricular Tachycardia (VTach)"
            confidence_percent = 96
            severity = "critical"
            description = "Monomorphic wide-complex tachycardia originating in the ventricles (HR > 100 bpm, wide QRS >= 120 ms). Life-threatening emergency."
            supporting_findings.append(f"Ventricular Tachycardia Rate: {heart_rate_bpm} bpm (> 100 bpm)")
            supporting_findings.append(f"Wide QRS Complex: {qrs_duration_ms} ms (>= 120 ms)")
            supporting_findings.append(f"Vereckei Slope Ratio vi/vt: {vi_vt_ratio:.2f} (<= 1.25, initial ventricular slurring)")

    # RULE 8 — Supraventricular Tachycardia (SVT)
    elif heart_rate_bpm > 150.0 and qrs_duration_ms < 120.0 and rr_std_dev <= 0.095 and not pause_detected:
        primary_diagnosis = "Supraventricular Tachycardia (SVT)"
        confidence_percent = 97
        severity = "critical"
        description = "Rapid regular narrow-complex tachycardia originating above the ventricles (HR > 150 bpm, narrow QRS < 120 ms)."
        supporting_findings.append(f"Marked Tachycardia: {heart_rate_bpm} bpm (> 150 bpm)")
        supporting_findings.append(f"Narrow QRS Duration: {qrs_duration_ms} ms (< 120 ms)")
        supporting_findings.append(f"Regular Rhythm: CV_RR {cv_rr:.2f} (<= 0.14)")

    # RULE 9 — 1st-Degree AV Block (reserve primary 1st-Degree AVB for PR > 235 ms or HR >= 55 bpm with PR > 200 ms)
    elif cv_rr <= 0.10 and conducted_P_ratio >= 0.70 and (
        pr_interval_ms > 235.0 or (heart_rate_bpm >= 55.0 and pr_interval_ms > 200.0)
    ):
        primary_diagnosis = "1st-Degree AV Block"
        confidence_percent = 93
        severity = "warning"
        description = "Delayed conduction through the atrioventricular node resulting in prolonged PR interval (> 200 ms) with 1:1 AV conduction."
        supporting_findings.append(f"Prolonged PR Interval: {pr_interval_ms} ms (> 200 ms)")

    # RULE 10 — Junctional Rhythm / Accelerated Junctional Rhythm
    elif 40.0 <= heart_rate_bpm <= 100.0 and qrs_duration_ms < 120.0 and (conducted_P_ratio < 0.25 or (0 < pr_interval_ms < 115.0)):
        if heart_rate_bpm > 60.0:
            primary_diagnosis = "Accelerated Junctional Rhythm"
            severity = "warning"
        else:
            primary_diagnosis = "Junctional Rhythm"
            severity = "abnormal"
        confidence_percent = 91
        description = "Rhythm originating from the AV junction with regular narrow QRS and absent, inverted, or retrograde P-waves."
        supporting_findings.append(f"Junctional Rate: {heart_rate_bpm} bpm")
        supporting_findings.append(f"Narrow QRS: {qrs_duration_ms} ms")

    # RULE 11 — Sinus Rhythms (1:1 P-QRS conduction, Sinus Bradycardia primary over borderline PR 200-235 ms)
    elif heart_rate_bpm < 60.0:
        primary_diagnosis = "Sinus Bradycardia"
        confidence_percent = 96
        severity = "warning"
        description = "Slow resting heart rate (HR < 60 bpm) with preserved 1:1 sinus conduction and normal P-wave morphology."
        supporting_findings.append(f"Sinus Bradycardia: {heart_rate_bpm} bpm (< 60 bpm)")
        supporting_findings.append(f"Preserved P-Wave Conduction: {p_wave_presence*100:.0f}%")
        supporting_findings.append(f"QRS Width: {qrs_duration_ms} ms")
        if 200.0 < pr_interval_ms <= 235.0:
            supporting_findings.append(f"Borderline Prolonged PR Interval: {pr_interval_ms} ms (200-235 ms)")

    elif 60.0 <= heart_rate_bpm <= 100.0:
        primary_diagnosis = "Normal Sinus Rhythm (NSR)"
        confidence_percent = 98
        severity = "normal"
        description = "Normal resting heart rate with regular rhythm, narrow QRS, and consistent upright sinus P-waves."
        supporting_findings.append(f"Normal Heart Rate: {heart_rate_bpm} bpm (60-100 bpm)")
        supporting_findings.append(f"Regular RR Interval: {rr_std_dev} s (< 0.12 s)")
        supporting_findings.append(f"Intact Sinus P-Waves: {p_wave_presence*100:.0f}%")

    elif heart_rate_bpm > 100.0 and qrs_duration_ms < 120.0:
        primary_diagnosis = "Sinus Tachycardia"
        confidence_percent = 95
        severity = "warning"
        description = "Resting heart rate exceeding 100 bpm with narrow QRS and preserved normal sinus conduction."
        supporting_findings.append(f"Sinus Tachycardia: {heart_rate_bpm} bpm (> 100 bpm)")
        supporting_findings.append(f"Narrow QRS: {qrs_duration_ms} ms")
        supporting_findings.append(f"Intact P-Waves: {p_wave_presence*100:.0f}%")

    else:
        primary_diagnosis = "Borderline / Non-Specific Rhythm"
        confidence_percent = 84
        severity = "warning"
        description = "Rhythm features demonstrate borderline metrics requiring clinical correlation."
        supporting_findings.append(f"Heart Rate: {heart_rate_bpm} bpm")
        supporting_findings.append(f"QRS Duration: {qrs_duration_ms} ms, PR Interval: {pr_interval_ms} ms")
        supporting_findings.append(f"P-Wave Presence: {p_wave_presence*100:.0f}%")

    # =====================================================================
    # 10. SE-ResNet-1D ONNX Raw Waveform Inference + Top-3 Differentials
    # =====================================================================
    differential_diagnoses: List[Dict[str, Any]] = []
    ml_primary_class: Optional[str] = None
    ml_confidence: float = 0.0
    triggered_criteria: List[str] = []
    classification_engine_label = "SE-ResNet-1D ONNX + ACC/AHA Guardrails"

    cnn_sess, cnn_meta = get_cnn1d_onnx_session()
    if cnn_sess is not None and cnn_meta is not None:
        try:
            wf = normalize_waveform_5000(clean_signal, target_len=5000).reshape(1, 1, 5000)
            input_name = cnn_sess.get_inputs()[0].name
            logits = cnn_sess.run(None, {input_name: wf})[0][0]
            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / np.sum(exp_logits)
            class_names = cnn_meta.get("class_names", [])
            if len(probs) == len(class_names):
                top_indices = np.argsort(probs)[::-1][:3]
                for idx in top_indices:
                    differential_diagnoses.append({
                        "diagnosis": class_names[int(idx)],
                        "probability": round(float(probs[int(idx)] * 100.0), 1),
                    })
                ml_primary_class = class_names[int(top_indices[0])]
                ml_confidence = float(probs[int(top_indices[0])])
                supporting_findings.append(
                    f"SE-ResNet-1D ONNX Consensus: {ml_primary_class} ({ml_confidence*100:.1f}%)"
                )
        except Exception as e:
            print(f"[ONNX INFERENCE WARNING] Falling back: {e}")

    if not differential_diagnoses:
        xgb_model, xgb_meta = get_xgb_classifier()
        if xgb_model is not None and xgb_meta is not None:
            try:
                classification_engine_label = "Hybrid XGBoost + ACC/AHA Guardrails"
                feat_vec, _ = extract_ecg_feature_vector(clean_signal, sampling_rate=sampling_rate)
                probs = xgb_model.predict_proba(feat_vec.reshape(1, -1))[0]
                class_names = xgb_meta.get("class_names", [])
                if len(probs) == len(class_names):
                    top_indices = np.argsort(probs)[::-1][:3]
                    for idx in top_indices:
                        differential_diagnoses.append({
                            "diagnosis": class_names[int(idx)],
                            "probability": round(float(probs[int(idx)] * 100.0), 1),
                        })
                    ml_primary_class = class_names[int(top_indices[0])]
                    ml_confidence = float(probs[int(top_indices[0])])
                    supporting_findings.append(
                        f"ML Differential Consensus: {ml_primary_class} ({ml_confidence*100:.1f}%)"
                    )
            except Exception as e:
                print(f"[ML INFERENCE WARNING] Falling back to deterministic guardrails: {e}")

    # =====================================================================
    # 11. Authoritative ML Differential Consensus Primary Decision
    # =====================================================================
    rule_based_diagnosis = primary_diagnosis
    triggered_criteria.append(f"ACC/AHA Rule Context: {rule_based_diagnosis}")
    triggered_criteria.append(f"HR = {heart_rate_bpm} bpm, QRS = {qrs_duration_ms} ms, PR = {pr_interval_ms} ms, CV_RR = {cv_rr:.3f}")
    if pause_detected:
        triggered_criteria.append(f"Max pause = {max_pause_sec} s (>= 2.0 s)")
    if conducted_P_ratio < 0.35:
        triggered_criteria.append(f"Absent/low sinus P-waves (ratio = {conducted_P_ratio*100:.0f}%)")
    if av_dissociation_detected:
        triggered_criteria.append(f"AV dissociation (res_P = {res_p_count}, P-P CV = {res_pp_cv:.2f}, PR std = {res_pr_std_ms:.1f} ms)")

    def _ml_sanity_rejection_reason(diag_name: str) -> Optional[str]:
        if diag_name == "Torsades de Pointes (TdP)":
            if heart_rate_bpm < 145.0 or qrs_duration_ms < 120.0:
                return f"Sanity gate rejected {diag_name} (HR={heart_rate_bpm} bpm, QRS={qrs_duration_ms} ms)"
        elif diag_name == "Ventricular Tachycardia (VTach)":
            if heart_rate_bpm < 100.0:
                return f"Sanity gate rejected {diag_name} (HR={heart_rate_bpm} bpm < 100.0 bpm)"
            if qrs_duration_ms < 118.0:
                return f"Sanity gate rejected {diag_name} (narrow QRS={qrs_duration_ms} ms < 118.0 ms)"
            if conducted_P_ratio >= 0.75 and (115.0 <= pr_interval_ms <= 205.0) and qrs_duration_ms < 130.0:
                return (
                    f"Sanity gate rejected {diag_name} "
                    f"(1:1 sinus P-waves: ratio={conducted_P_ratio*100:.0f}%, PR={pr_interval_ms} ms, QRS={qrs_duration_ms} ms)"
                )
        elif diag_name == "1st-Degree AV Block":
            if heart_rate_bpm > 120.0 or pr_interval_ms <= 200.0 or conducted_P_ratio < 0.50:
                return f"Sanity gate rejected {diag_name} (HR={heart_rate_bpm} bpm, PR={pr_interval_ms} ms, P-ratio={conducted_P_ratio*100:.0f}%)"
        elif diag_name == "Ventricular Fibrillation (VFib)":
            if (not is_vfib) and (heart_rate_bpm < 120.0 or cv_rr < 0.15):
                return f"Sanity gate rejected {diag_name} (organized rhythm: HR={heart_rate_bpm} bpm, CV_RR={cv_rr:.3f})"
        elif diag_name == "SVT with Aberrancy":
            if heart_rate_bpm < 105.0 or qrs_duration_ms < 118.0:
                return f"Sanity gate rejected {diag_name} (HR={heart_rate_bpm} bpm, narrow QRS={qrs_duration_ms} ms)"
        elif "SVT" in diag_name:
            if heart_rate_bpm < 105.0:
                return f"Sanity gate rejected {diag_name} (HR={heart_rate_bpm} bpm < 105.0 bpm)"
        elif diag_name == "Atrial Fibrillation (AFib)":
            if conducted_P_ratio >= 0.65 or (cv_rr <= 0.08 and rmssd <= 0.06):
                return f"Sanity gate rejected {diag_name} (regular/sinus P-waves: P-ratio={conducted_P_ratio*100:.0f}%, CV_RR={cv_rr:.3f})"
        elif diag_name == "Junctional Rhythm":
            if qrs_duration_ms >= 130.0:
                return f"Sanity gate rejected {diag_name} (wide QRS={qrs_duration_ms} ms >= 130.0 ms)"
            if conducted_P_ratio >= 0.65 and pr_interval_ms >= 115.0:
                return f"Sanity gate rejected {diag_name} (intact sinus P-waves: ratio={conducted_P_ratio*100:.0f}%, PR={pr_interval_ms} ms)"
        elif diag_name in ("Normal Sinus Rhythm (NSR)", "Sinus Bradycardia", "Sinus Tachycardia"):
            if conducted_P_ratio < 0.20:
                return f"Sanity gate rejected {diag_name} (absent sinus P-waves: ratio={conducted_P_ratio*100:.0f}%)"
        return None

    if differential_diagnoses:
        selected_ml = None
        for idx, cand in enumerate(differential_diagnoses):
            cand_name = str(cand["diagnosis"])
            reject_reason = _ml_sanity_rejection_reason(cand_name)
            if reject_reason is None:
                selected_ml = cand
                if idx > 0:
                    triggered_criteria.insert(
                        0,
                        f"Promoted ML Differential #{idx + 1}: {cand_name} ({round(float(cand['probability']), 1)}%)"
                    )
                break
            else:
                triggered_criteria.insert(0, reject_reason)

        if selected_ml is not None:
            primary_diagnosis = str(selected_ml["diagnosis"])
            confidence_percent = round(float(selected_ml["probability"]), 1)

            if pause_detected and "Atrial Fibrillation" in primary_diagnosis:
                primary_diagnosis = "Atrial Fibrillation with Significant Pause"

            # Assign clinical severity for the authoritative ML diagnosis
            diag_lower = primary_diagnosis.lower()
            if any(k in diag_lower for k in ("ventricular", "torsades", "svt", "significant pause", "3rd-degree", "2nd/3rd")):
                severity = "critical"
            elif any(k in diag_lower for k in ("atrial fibrillation", "atrial flutter", "junctional", "2nd-degree")):
                severity = "abnormal"
            elif any(k in diag_lower for k in ("bradycardia", "tachycardia", "1st-degree")):
                severity = "warning"
            elif "normal sinus" in diag_lower:
                severity = "normal"

            triggered_criteria.insert(0, f"ML Differential Consensus: {primary_diagnosis} ({confidence_percent}%)")
        else:
            primary_diagnosis = rule_based_diagnosis
            triggered_criteria.insert(0, f"All top ML candidates failed physiological sanity bounds; using ACC/AHA class: {primary_diagnosis}")

    # Refine beat labels to match primary rhythm (e.g. AFib, Aberrant) without clutter
    if "Atrial Fibrillation" in primary_diagnosis:
        for b in beat_annotations:
            if b.beat_type == "N":
                b.beat_type = "AFib"
            elif b.beat_type == "PVC" and b.qrs_ms < 135.0:
                b.beat_type = "Aberrant"
    elif "SVT with Aberrancy" in primary_diagnosis:
        for b in beat_annotations:
            if b.beat_type != "Artifact":
                b.beat_type = "Aberrant"

    # Metrics dictionary with complete key set for visualizer and frontend compatibility
    metrics_dict = {
        "heart_rate_bpm": heart_rate_bpm,
        "qrs_duration_ms": qrs_duration_ms,
        "qrs_width_ms": qrs_duration_ms,
        "pr_interval_ms": pr_interval_ms,
        "rr_std_sec": rr_std_dev,
        "rr_std_dev": rr_std_dev,
        "cv_rr": cv_rr,
        "p_wave_presence": p_wave_presence,
        "num_r_peaks": num_r_peaks,
        "num_p_peaks": num_p_peaks,
        "p_peaks_count": num_p_peaks,
        "r_peaks_count": num_r_peaks,
        "orphan_p_count": len(orphan_p_peaks),
        "pause_detected": pause_detected,
        "max_pause_sec": max_pause_sec,
    }

    return {
        "primary_diagnosis": primary_diagnosis,
        "confidence_percent": confidence_percent,
        "severity": severity,
        "description": description,
        "metrics": metrics_dict,
        "supporting_findings": supporting_findings,
        "beat_annotations": beat_annotations,
        "delineation": dwt_waves,
        "p_peaks": conducted_p_peaks,
        "orphan_p_peaks": orphan_p_peaks,
        "q_peaks": q_peaks,
        "s_peaks": s_peaks,
        "t_peaks": t_peaks,
        "num_pvc_beats": num_pvc,
        "num_pac_beats": num_pac,
        "num_orphan_p_peaks": len(orphan_p_peaks),
        "differential_diagnoses": differential_diagnoses,
        "classification_engine": classification_engine_label,
        "triggered_criteria": triggered_criteria,
        "rule_based_diagnosis": rule_based_diagnosis,
    }


# =====================================================================
# REST Endpoints
# =====================================================================

@app.get("/api/generate-rhythm", response_model=RhythmAnalysisResponse)
def generate_rhythm(
    type: str = Query("normal", description="Rhythm type: normal, afib, svt, vtach, bradycardia, tachycardia")
):
    signal = generate_synthetic_ecg(rhythm_type=type, sampling_rate=500, duration=10)
    results = compute_ecg_metrics_and_findings(signal, sampling_rate=500)
    m = results["metrics"]

    debug_data = DebugInfo(
        image_dimensions="Synthetic Generator (5000 samples @ 500Hz)",
        unet_signal_shape=str(signal.shape),
        unet_signal_min=round(float(np.min(signal)), 4),
        unet_signal_max=round(float(np.max(signal)), 4),
        raw_hr_bpm=m["heart_rate_bpm"],
        raw_qrs_duration_ms=m["qrs_duration_ms"],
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
        raw_qrs_ms=m["qrs_duration_ms"],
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
        annotated_preview_base64=annotated_preview_base64,
        differential_diagnoses=[DifferentialDiagnosis(**d) for d in results.get("differential_diagnoses", [])],
        classification_engine=results.get("classification_engine", "Hybrid XGBoost + ACC/AHA Guardrails"),
        triggered_criteria=results.get("triggered_criteria", []),
        rule_based_diagnosis=results.get("rule_based_diagnosis"),
    )


@app.post("/api/analyze-batch")
async def analyze_batch(
    files: List[UploadFile] = File(...)
):
    """
    Processes multiple uploaded ECG strip images/PDFs in a single batch request.
    Isolates per-file errors so one corrupt file never crashes remaining strips.
    """
    batch_results: List[Dict[str, Any]] = []
    for upload in files:
        fname = upload.filename or "unknown_strip"
        try:
            analysis = await analyze_image(upload)
            batch_results.append({
                "filename": fname,
                "status": "success",
                "analysis": analysis.model_dump() if hasattr(analysis, "model_dump") else analysis.dict(),
            })
        except HTTPException as he:
            batch_results.append({
                "filename": fname,
                "status": "error",
                "error": he.detail,
            })
        except Exception as e:
            batch_results.append({
                "filename": fname,
                "status": "error",
                "error": str(e),
            })

    return {
        "total_processed": len(batch_results),
        "results": batch_results,
    }


@app.post("/api/analyze-image", response_model=RhythmAnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...)
):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".pdf"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image file format '{ext}'. Please upload a PNG, JPG, or PDF file."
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
    print(f"  • QRS Duration: {m['qrs_duration_ms']} ms")
    print(f"  • P-Peaks Count: {m['num_p_peaks']} (Orphans: {results.get('num_orphan_p_peaks', 0)})")
    print(f"  • R-Peaks Count: {m['num_r_peaks']}")
    print(f"  • RR Std Dev: {m['rr_std_dev']} s (CV: {m['cv_rr']})")
    print(f"  • P-Wave Presence: {m['p_wave_presence'] * 100:.1f}%")
    print(f"[CLASSIFIER] Final Diagnosis: {results['primary_diagnosis']} ({results['confidence_percent']}%)")
    print("=" * 64)

    debug_data = DebugInfo(
        image_dimensions=orig_dims,
        unet_signal_shape=str(signal.shape),
        unet_signal_min=round(sig_min, 4),
        unet_signal_max=round(sig_max, 4),
        raw_hr_bpm=m["heart_rate_bpm"],
        raw_qrs_duration_ms=m["qrs_duration_ms"],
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
        raw_qrs_ms=m["qrs_duration_ms"],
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
        annotated_preview_base64=annotated_preview_base64,
        differential_diagnoses=[DifferentialDiagnosis(**d) for d in results.get("differential_diagnoses", [])],
        classification_engine=results.get("classification_engine", "Hybrid XGBoost + ACC/AHA Guardrails"),
        triggered_criteria=results.get("triggered_criteria", []),
        rule_based_diagnosis=results.get("rule_based_diagnosis"),
    )


@app.post("/api/analyze-batch")
async def analyze_batch(
    files: List[UploadFile] = File(...)
):
    """
    Processes multiple uploaded ECG strip images/PDFs in a single batch request.
    Isolates per-file errors so one corrupt file never crashes remaining strips.
    """
    batch_results: List[Dict[str, Any]] = []
    for upload in files:
        fname = upload.filename or "unknown_strip"
        try:
            analysis = await analyze_image(upload)
            batch_results.append({
                "filename": fname,
                "status": "success",
                "analysis": analysis.model_dump() if hasattr(analysis, "model_dump") else analysis.dict(),
            })
        except HTTPException as he:
            batch_results.append({
                "filename": fname,
                "status": "error",
                "error": he.detail,
            })
        except Exception as e:
            batch_results.append({
                "filename": fname,
                "status": "error",
                "error": str(e),
            })

    return {
        "total_processed": len(batch_results),
        "results": batch_results,
    }


@app.post("/api/analyze-ecg", response_model=RhythmAnalysisResponse)
async def analyze_ecg(
    file: UploadFile = File(...),
    sampling_rate: Optional[int] = Query(500, ge=50, le=5000, description="Sampling rate in Hz (default: 500)")
):
    ext = os.path.splitext(file.filename)[1].lower()
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".pdf"}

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
        artifact_windows = []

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
    print(f"  • QRS Duration: {m['qrs_duration_ms']} ms")
    print(f"  • P-Peaks Count: {m['num_p_peaks']} (Orphans: {results.get('num_orphan_p_peaks', 0)})")
    print(f"  • R-Peaks Count: {m['num_r_peaks']}")
    print(f"  • RR Std Dev: {m['rr_std_dev']} s (CV: {m['cv_rr']})")
    print(f"  • P-Wave Presence: {m['p_wave_presence'] * 100:.1f}%")
    print(f"[CLASSIFIER] Final Diagnosis: {results['primary_diagnosis']} ({results['confidence_percent']}%)")
    print("=" * 64)

    debug_data = DebugInfo(
        image_dimensions=orig_dims,
        unet_signal_shape=str(signal.shape),
        unet_signal_min=round(sig_min, 4),
        unet_signal_max=round(sig_max, 4),
        raw_hr_bpm=m["heart_rate_bpm"],
        raw_qrs_duration_ms=m["qrs_duration_ms"],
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
        raw_qrs_ms=m["qrs_duration_ms"],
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
        annotated_preview_base64=annotated_preview_base64,
        differential_diagnoses=[DifferentialDiagnosis(**d) for d in results.get("differential_diagnoses", [])],
        classification_engine=results.get("classification_engine", "Hybrid XGBoost + ACC/AHA Guardrails"),
        triggered_criteria=results.get("triggered_criteria", []),
        rule_based_diagnosis=results.get("rule_based_diagnosis"),
    )


@app.post("/api/analyze-batch")
async def analyze_batch(
    files: List[UploadFile] = File(...)
):
    """
    Processes multiple uploaded ECG strip images/PDFs in a single batch request.
    Isolates per-file errors so one corrupt file never crashes remaining strips.
    """
    batch_results: List[Dict[str, Any]] = []
    for upload in files:
        fname = upload.filename or "unknown_strip"
        try:
            analysis = await analyze_image(upload)
            batch_results.append({
                "filename": fname,
                "status": "success",
                "analysis": analysis.model_dump() if hasattr(analysis, "model_dump") else analysis.dict(),
            })
        except HTTPException as he:
            batch_results.append({
                "filename": fname,
                "status": "error",
                "error": he.detail,
            })
        except Exception as e:
            batch_results.append({
                "filename": fname,
                "status": "error",
                "error": str(e),
            })

    return {
        "total_processed": len(batch_results),
        "results": batch_results,
    }
