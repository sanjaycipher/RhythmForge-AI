"""
Shared 38-Feature Electrophysiology & Wavelet Extractor for RhythmForge-AI
=========================================================================
Extracts a deterministic 38-element float32 feature vector (zero NaN/Inf)
from any 10-second 500 Hz ECG signal.
"""

from typing import Tuple, Dict, Any, List
import numpy as np
import pywt
from scipy import signal as scipy_signal
from scipy.signal import hilbert
from scipy.stats import skew, kurtosis
import neurokit2 as nk


FEATURE_NAMES: List[str] = [
    # 1. Heart Rate & R-R Variability (10)
    "mean_hr",
    "min_inst_hr",
    "max_inst_hr",
    "mean_rr_sec",
    "rr_std_sec",
    "cv_rr",
    "rmssd_sec",
    "pnn50",
    "rr_iqr_sec",
    "rr_skewness",
    # 2. QRS Morphology & Vereckei vi/vt Aberrancy Features (10)
    "median_qrs_ms",
    "qrs_std_ms",
    "vi_vt_ratio",
    "r_peak_amp_median",
    "r_peak_amp_cv",
    "qrs_area_median",
    "s_to_r_ratio",
    "qrs_kurtosis",
    "qrs_skew",
    "max_dv_dt",
    # 3. Atrial / P-Wave & Conduction Coupling Features (8)
    "conducted_p_ratio",
    "orphan_p_count",
    "median_pr_ms",
    "pr_std_ms",
    "p_wave_amp_ratio",
    "inter_beat_f_wave_peaks",
    "atrial_rate_bpm",
    "p_r_coupling_score",
    # 4. Spectral Power & Wavelet Sub-Band Energies (10)
    "power_0_5_3hz",
    "power_3_10hz",
    "power_4_9hz",
    "power_10_25hz",
    "power_25_45hz",
    "spectral_entropy",
    "hilbert_envelope_cv",
    "wavelet_d2_energy",
    "wavelet_d3_energy",
    "wavelet_d4_energy",
]


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return f
    except Exception:
        return default


def _detect_rpeaks_fast(clean_sig: np.ndarray, sampling_rate: int = 500) -> np.ndarray:
    """Slope-weighted QRS Energy R-peak detector (suppresses broad T-waves) with Pan-Tompkins fallback."""
    try:
        sos_bp = scipy_signal.butter(3, [1.5, 30.0], btype="bandpass", fs=sampling_rate, output="sos")
        bp_sig = scipy_signal.sosfiltfilt(sos_bp, clean_sig)
    except Exception:
        bp_sig = clean_sig

    qrs_energy = np.abs(bp_sig) * np.abs(np.gradient(bp_sig))
    refract = int(0.26 * sampling_rate)  # 260 ms refractory period

    prom_peaks = np.array([], dtype=int)
    try:
        _, props = scipy_signal.find_peaks(qrs_energy, distance=refract, prominence=1e-4)
        all_proms = props.get("prominences", np.array([]))
        if len(all_proms) > 0:
            thresh = max(1e-4, 0.35 * float(np.percentile(all_proms, 80)))
            pks, _ = scipy_signal.find_peaks(qrs_energy, distance=refract, prominence=thresh)
            prom_peaks = np.array(pks, dtype=int)
    except Exception:
        pass

    pt_peaks = np.array([], dtype=int)
    try:
        _, pt_info = nk.ecg_peaks(clean_sig, sampling_rate=sampling_rate, method="pantompkins1985")
        pt_peaks = np.array(pt_info.get("ECG_R_Peaks", []), dtype=int)
    except Exception:
        pass

    if len(prom_peaks) >= 3 and len(pt_peaks) >= 3:
        if len(prom_peaks) < int(len(pt_peaks) * 0.85):
            cand = prom_peaks
        else:
            cv_prom = float(np.std(np.diff(prom_peaks)) / max(1.0, np.median(np.diff(prom_peaks))))
            cv_pt = float(np.std(np.diff(pt_peaks)) / max(1.0, np.median(np.diff(pt_peaks))))
            cand = pt_peaks if (cv_pt < cv_prom and len(pt_peaks) >= len(prom_peaks)) else prom_peaks
    elif len(prom_peaks) >= 3:
        cand = prom_peaks
    elif len(pt_peaks) >= 3:
        cand = pt_peaks
    else:
        cand = prom_peaks if len(prom_peaks) > 0 else pt_peaks

    refine_half = int(0.025 * sampling_rate)  # ±25 ms snap to true extremum
    valid: List[int] = []
    for r in np.sort(cand):
        r = int(r)
        lb = max(0, r - refine_half)
        rb = min(len(clean_sig), r + refine_half + 1)
        if rb > lb:
            r = lb + int(np.argmax(np.abs(clean_sig[lb:rb])))
        if not valid:
            valid.append(r)
        else:
            if (r - valid[-1]) >= refract:
                valid.append(r)
            elif abs(clean_sig[r]) > abs(clean_sig[valid[-1]]):
                valid[-1] = r
    return np.array(valid, dtype=int)


def extract_ecg_feature_vector(
    signal_500hz: np.ndarray,
    sampling_rate: int = 500
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extracts a deterministic 38-element float32 feature vector (zero NaN/Inf)
    and named feature dictionary from a 10-second 500 Hz ECG waveform.
    """
    sig = np.asarray(signal_500hz, dtype=np.float64).ravel()
    if len(sig) < sampling_rate:
        sig = np.pad(sig, (0, max(0, sampling_rate - len(sig))), mode="constant")
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)

    # Bandpass clean (0.8 - 40 Hz)
    try:
        sos = scipy_signal.butter(3, [0.8, 40.0], btype="bandpass", fs=sampling_rate, output="sos")
        clean_sig = scipy_signal.sosfiltfilt(sos, sig)
    except Exception:
        clean_sig = sig - np.median(sig)

    rpeaks = _detect_rpeaks_fast(clean_sig, sampling_rate=sampling_rate)

    # =================================================================
    # 1. Heart Rate & R-R Variability (10 features)
    # =================================================================
    if len(rpeaks) >= 2:
        rr_sec = np.diff(rpeaks) / float(sampling_rate)
        rr_sec = rr_sec[rr_sec > 0.15]
    else:
        rr_sec = np.array([], dtype=np.float64)

    if len(rr_sec) >= 1:
        mean_rr_sec = float(np.mean(rr_sec))
        med_rr_sec = float(np.median(rr_sec))
        mean_hr = float(60.0 / max(1e-4, med_rr_sec))
        inst_hrs = 60.0 / np.maximum(1e-4, rr_sec)
        min_inst_hr = float(np.min(inst_hrs))
        max_inst_hr = float(np.max(inst_hrs))
        rr_std_sec = float(np.std(rr_sec, ddof=1)) if len(rr_sec) > 1 else 0.0
        cv_rr = float(rr_std_sec / max(1e-4, mean_rr_sec))
        rmssd_sec = float(np.sqrt(np.mean(np.diff(rr_sec) ** 2))) if len(rr_sec) > 1 else 0.0
        pnn50 = float(np.mean(np.abs(np.diff(rr_sec)) > 0.050)) if len(rr_sec) > 1 else 0.0
        rr_iqr_sec = float(np.percentile(rr_sec, 75) - np.percentile(rr_sec, 25)) if len(rr_sec) > 1 else 0.0
        rr_skewness = float(skew(rr_sec)) if len(rr_sec) > 2 and rr_std_sec > 1e-6 else 0.0
    else:
        mean_hr, min_inst_hr, max_inst_hr = 75.0, 75.0, 75.0
        mean_rr_sec, rr_std_sec, cv_rr = 0.80, 0.0, 0.0
        rmssd_sec, pnn50, rr_iqr_sec, rr_skewness = 0.0, 0.0, 0.0, 0.0

    # =================================================================
    # 2. QRS Morphology & Vereckei vi/vt Aberrancy Features (10 features)
    # =================================================================
    dv_dt = np.abs(np.gradient(clean_sig))
    win_half = int(0.12 * sampling_rate)
    n_40 = max(2, int(0.040 * sampling_rate))

    qrs_widths = []
    vi_vt_list = []
    r_amps = []
    qrs_areas = []
    s_to_r_list = []
    qrs_kurts = []
    qrs_skews = []
    max_slopes = []

    for r in rpeaks:
        r = int(r)
        lb = max(0, r - win_half)
        rb = min(len(clean_sig), r + win_half + 1)
        seg = clean_sig[lb:rb]
        local_slope = dv_dt[lb:rb]

        r_val = float(clean_sig[r]) if r < len(clean_sig) else 0.0
        r_amps.append(abs(r_val))

        if len(local_slope) > 4:
            peak_slope = float(np.max(local_slope))
            max_slopes.append(peak_slope)
            slope_thresh = 0.15 * peak_slope
            r_rel = r - lb
            steep_win = int(0.035 * sampling_rate)
            l_start = max(0, r_rel - steep_win)
            left_idx = l_start + int(np.argmax(local_slope[l_start:r_rel + 1]))
            while left_idx > 0 and local_slope[left_idx - 1] >= slope_thresh:
                left_idx -= 1
            r_end = min(len(local_slope), r_rel + steep_win + 1)
            right_idx = r_rel + int(np.argmax(local_slope[r_rel:r_end]))
            while right_idx < len(local_slope) - 1 and local_slope[right_idx + 1] >= slope_thresh:
                right_idx += 1
            dur_ms = (right_idx - left_idx) / float(sampling_rate) * 1000.0
            # Check wider base for broad ventricular beats
            try:
                wr = scipy_signal.peak_widths(np.abs(clean_sig), [r], rel_height=0.70, wlen=int(0.28 * sampling_rate))
                w_ms = float(wr[0][0]) * 1000.0 / float(sampling_rate) * 1.25
                if w_ms >= 125.0 and dur_ms < 120.0:
                    dur_ms = w_ms
            except Exception:
                pass
            qrs_widths.append(float(np.clip(dur_ms, 50.0, 240.0)))
        else:
            qrs_widths.append(85.0)
            max_slopes.append(0.0)

        # QRS area & shape
        q_half_samp = max(n_40, int((qrs_widths[-1] / 2.0) * sampling_rate / 1000.0))
        qs = max(0, r - q_half_samp)
        qe = min(len(clean_sig), r + q_half_samp)
        q_seg = clean_sig[qs:qe]
        if len(q_seg) >= 2 * n_40:
            qrs_areas.append(float(np.sum(np.abs(q_seg)) / float(sampling_rate)))
            vi = float(np.sum(np.abs(np.diff(q_seg[:n_40 + 1]))))
            vt = float(np.sum(np.abs(np.diff(q_seg[-n_40 - 1:]))))
            vi_vt_list.append(vi / max(1e-6, vt))
        elif len(seg) > 4:
            qrs_areas.append(float(np.sum(np.abs(seg)) / float(sampling_rate)))

        if len(q_seg) > 5 and np.std(q_seg) > 1e-6:
            qrs_kurts.append(float(kurtosis(q_seg)))
            qrs_skews.append(float(skew(q_seg)))

        pos_r = float(np.max(seg)) if len(seg) > 0 else 0.0
        neg_s = float(abs(np.min(seg))) if len(seg) > 0 else 0.0
        s_to_r_list.append(neg_s / max(1e-4, abs(pos_r)))

    median_qrs_ms = float(np.median(qrs_widths)) if qrs_widths else 85.0
    qrs_std_ms = float(np.std(qrs_widths)) if len(qrs_widths) > 1 else 0.0
    vi_vt_ratio = float(np.median(vi_vt_list)) if vi_vt_list else 1.0
    r_peak_amp_median = float(np.median(r_amps)) if r_amps else 1.0
    r_peak_amp_cv = float(np.std(r_amps) / max(1e-4, np.mean(r_amps))) if len(r_amps) > 1 else 0.0
    qrs_area_median = float(np.median(qrs_areas)) if qrs_areas else 0.05
    s_to_r_ratio = float(np.median(s_to_r_list)) if s_to_r_list else 0.5
    qrs_kurtosis_val = float(np.median(qrs_kurts)) if qrs_kurts else 0.0
    qrs_skew_val = float(np.median(qrs_skews)) if qrs_skews else 0.0
    max_dv_dt = float(np.median(max_slopes)) if max_slopes else 0.0

    # =================================================================
    # 3. Atrial / P-Wave & Conduction Coupling Features (8 features)
    # =================================================================
    p_prom_thresh = max(0.04, 0.08 * r_peak_amp_median)
    conducted_p_count = 0
    pr_list = []
    p_amps = []

    for idx, r in enumerate(rpeaks):
        r = int(r)
        prev_r = int(rpeaks[idx - 1]) if idx > 0 else None
        w_start = max(0, r - int(0.32 * sampling_rate))
        if prev_r is not None:
            w_start = max(w_start, prev_r + int(0.32 * sampling_rate))
        w_end = max(0, r - int(0.08 * sampling_rate))
        if w_end > w_start + int(0.04 * sampling_rate):
            sub = clean_sig[w_start:w_end]
            pks, _ = scipy_signal.find_peaks(sub, distance=int(0.12 * sampling_rate), prominence=p_prom_thresh)
            if len(pks) > 0:
                best_p = w_start + pks[-1]
                conducted_p_count += 1
                pr_list.append((r - best_p) / float(sampling_rate) * 1000.0)
                p_amps.append(float(abs(clean_sig[best_p])))

    orphan_p_count = 0
    f_wave_peaks_total = 0
    inter_beat_segments = 0
    if len(rpeaks) >= 2:
        med_rr = float(np.median(np.diff(rpeaks) / float(sampling_rate)))
        for i in range(len(rpeaks) - 1):
            r1, r2 = int(rpeaks[i]), int(rpeaks[i + 1])
            cur_rr = (r2 - r1) / float(sampling_rate)
            if cur_rr > 1.35 * med_rr:
                s0 = r1 + int(0.35 * sampling_rate)
                e0 = r2 - int(0.35 * sampling_rate)
                if e0 > s0 + int(0.12 * sampling_rate):
                    opks, _ = scipy_signal.find_peaks(
                        clean_sig[s0:e0],
                        distance=int(0.16 * sampling_rate),
                        prominence=max(0.04, 0.06 * r_peak_amp_median)
                    )
                    orphan_p_count += len(opks)

            fs_start = r1 + int(0.08 * sampling_rate)
            fs_end = r2 - int(0.04 * sampling_rate)
            if fs_end > fs_start + int(0.18 * sampling_rate):
                inter_beat_segments += 1
                fpks, _ = scipy_signal.find_peaks(
                    clean_sig[fs_start:fs_end],
                    distance=int(0.09 * sampling_rate),
                    prominence=0.018
                )
                f_wave_peaks_total += len(fpks)

    conducted_p_ratio = float(conducted_p_count / max(1, len(rpeaks)))
    median_pr_ms = float(np.median(pr_list)) if pr_list else 160.0
    pr_std_ms = float(np.std(pr_list)) if len(pr_list) > 1 else 0.0
    p_wave_amp_ratio = float(np.median(p_amps) / max(1e-4, r_peak_amp_median)) if p_amps else 0.0
    inter_beat_f_wave_peaks = float(f_wave_peaks_total / max(1, inter_beat_segments))

    # Estimate dominant atrial rate via inter-P / F-wave spectral band (0.5 - 6 Hz)
    atrial_rate_bpm = mean_hr * max(1.0, (conducted_p_count + orphan_p_count) / max(1, len(rpeaks)))
    if inter_beat_f_wave_peaks >= 2.0:
        atrial_rate_bpm = max(atrial_rate_bpm, 250.0)
    p_r_coupling_score = float(conducted_p_ratio * np.exp(-pr_std_ms / 60.0))

    # =================================================================
    # 4. Spectral Power & Wavelet Sub-Band Energies (10 features)
    # =================================================================
    freqs, psd = scipy_signal.welch(clean_sig, fs=sampling_rate, nperseg=min(len(clean_sig), 1024))
    total_psd = float(np.sum(psd)) + 1e-9

    power_0_5_3hz = float(np.sum(psd[(freqs >= 0.5) & (freqs < 3.0)]) / total_psd)
    power_3_10hz = float(np.sum(psd[(freqs >= 3.0) & (freqs < 10.0)]) / total_psd)
    power_4_9hz = float(np.sum(psd[(freqs >= 4.0) & (freqs <= 9.0)]) / total_psd)
    power_10_25hz = float(np.sum(psd[(freqs >= 10.0) & (freqs < 25.0)]) / total_psd)
    power_25_45hz = float(np.sum(psd[(freqs >= 25.0) & (freqs <= 45.0)]) / total_psd)

    psd_norm = psd / total_psd
    psd_pos = psd_norm[psd_norm > 1e-12]
    spectral_entropy = float(-np.sum(psd_pos * np.log2(psd_pos)) / max(1e-6, np.log2(len(psd_norm)))) if len(psd_pos) > 0 else 0.0

    try:
        env = np.abs(hilbert(clean_sig))
        hilbert_envelope_cv = float(np.std(env) / max(1e-6, np.mean(env)))
    except Exception:
        hilbert_envelope_cv = 0.0

    try:
        coeffs = pywt.wavedec(clean_sig, "db4", level=4)
        energies = [float(np.sum(c ** 2)) for c in coeffs]
        tot_w_energy = sum(energies) + 1e-9
        # coeffs = [cA4, cD4, cD3, cD2, cD1]
        wavelet_d4_energy = energies[1] / tot_w_energy if len(energies) > 1 else 0.0
        wavelet_d3_energy = energies[2] / tot_w_energy if len(energies) > 2 else 0.0
        wavelet_d2_energy = energies[3] / tot_w_energy if len(energies) > 3 else 0.0
    except Exception:
        wavelet_d2_energy, wavelet_d3_energy, wavelet_d4_energy = 0.0, 0.0, 0.0

    values = [
        mean_hr, min_inst_hr, max_inst_hr, mean_rr_sec, rr_std_sec,
        cv_rr, rmssd_sec, pnn50, rr_iqr_sec, rr_skewness,
        median_qrs_ms, qrs_std_ms, vi_vt_ratio, r_peak_amp_median, r_peak_amp_cv,
        qrs_area_median, s_to_r_ratio, qrs_kurtosis_val, qrs_skew_val, max_dv_dt,
        conducted_p_ratio, float(orphan_p_count), median_pr_ms, pr_std_ms, p_wave_amp_ratio,
        inter_beat_f_wave_peaks, atrial_rate_bpm, p_r_coupling_score,
        power_0_5_3hz, power_3_10hz, power_4_9hz, power_10_25hz, power_25_45hz,
        spectral_entropy, hilbert_envelope_cv, wavelet_d2_energy, wavelet_d3_energy, wavelet_d4_energy,
    ]

    clean_values = [_safe_float(v, 0.0) for v in values]
    vec = np.array(clean_values, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    feat_dict = {name: float(val) for name, val in zip(FEATURE_NAMES, vec)}
    return vec, feat_dict
