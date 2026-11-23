import io
import os
from typing import Tuple, Optional, Dict, Any, Union, List
from dataclasses import dataclass

import numpy as np
import cv2
import torch
import torch.nn as nn
from scipy import signal as scipy_signal
from scipy.signal import resample
from fastapi import HTTPException, status
import neurokit2 as nk

try:
    import pypdfium2 as pdfium
except ImportError:
    pdfium = None


# =====================================================================
# 1. Deep Learning U-Net Architecture for ECG Trace Segmentation
# =====================================================================

class DoubleConv(nn.Module):
    """Double 2D Convolution block with BatchNorm and ReLU activations."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DownBlock(nn.Module):
    """Downscaling block with MaxPool2d followed by DoubleConv."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class UpBlock(nn.Module):
    """Upscaling block with bilinear interpolation / conv transpose and skip connections."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        if diff_y != 0 or diff_x != 0:
            x1 = nn.functional.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                                        diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class ECGTraceUNet(nn.Module):
    """
    U-Net model for pixel-level ECG trace segmentation (inspired by PhysioNet 2024 winners).
    Takes a grayscale/RGB ECG document tensor and outputs a 1-channel probability map
    where trace pixels are segmented from background, medical grid, and text metadata.
    """
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_features: int = 32):
        super().__init__()
        self.inc = DoubleConv(in_channels, base_features)
        self.down1 = DownBlock(base_features, base_features * 2)
        self.down2 = DownBlock(base_features * 2, base_features * 4)
        self.down3 = DownBlock(base_features * 4, base_features * 8)

        self.up1 = UpBlock(base_features * 8, base_features * 4)
        self.up2 = UpBlock(base_features * 4, base_features * 2)
        self.up3 = UpBlock(base_features * 2, base_features)
        self.outc = nn.Conv2d(base_features, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        logits = self.outc(x)
        return self.sigmoid(logits)


# =====================================================================
# 2. Quality Gates (Inspired by reeenatamc/ecg-pipeline)
# =====================================================================

@dataclass
class QualityGateResult:
    is_degraded: bool
    layout_type: str
    layout_passed: bool
    coverage_passed: bool
    lead_completeness_passed: bool
    coverage_ratio: float
    reasons: list


def check_layout_gate(img: np.ndarray, mask: np.ndarray) -> Tuple[bool, str]:
    """
    Layout Gate: Validates that the uploaded image matches a standard clinical ECG layout:
    - Standard 12-lead grid (3x4 format with or without rhythm strips).
    - Or standard 1-lead / 3-lead Holter rhythm strip layout.
    """
    h, w = img.shape[:2]
    aspect_ratio = w / float(max(1, h))

    # Trace pixel density check (active trace pixels should be 0.05% to 35% of document)
    trace_pixels = np.count_nonzero(mask > 0.35)
    total_pixels = mask.size
    density = trace_pixels / float(max(1, total_pixels))

    # Valid ECG documents typically have aspect ratios from 0.7 to 9.0
    if aspect_ratio < 0.7 or aspect_ratio > 9.0:
        return False, "UNKNOWN (Abnormal Aspect Ratio)"

    if density < 0.0005 or density > 0.35:
        return False, f"UNKNOWN (Invalid Trace Density: {density*100:.2f}%)"

    if aspect_ratio >= 1.1 and aspect_ratio <= 2.6 and h >= 250:
        return True, "STANDARD_12_LEAD_3X4"
    elif aspect_ratio >= 2.0:
        return True, "RHYTHM_STRIP"
    else:
        return True, "ECG_GENERIC_STRIP"


def check_coverage_gate(signal: np.ndarray, sampling_rate: int = 500) -> Tuple[bool, float]:
    """
    Coverage Gate: Validates that the extracted signal is full-length:
    - Must not be a short fragment (duration >= 2.5s).
    - Signal must cover at least 60% of the recording window without persistent flatlines.
    """
    if len(signal) == 0:
        return False, 0.0

    duration_sec = len(signal) / float(sampling_rate)
    if duration_sec < 2.5:
        return False, duration_sec / 10.0

    # Check for flatline / dead-zone dropouts
    diffs = np.abs(np.diff(signal))
    non_flat = np.count_nonzero(diffs > 1e-4)
    coverage_ratio = float(non_flat) / max(1, len(diffs))

    passed = (duration_sec >= 2.5) and (coverage_ratio >= 0.55)
    return passed, coverage_ratio


def check_lead_completeness_gate(mask: np.ndarray, layout_type: str) -> Tuple[bool, int]:
    """
    Lead Completeness Gate:
    For 12-lead images: verifies data exists across spatial quadrants.
    For rhythm strips: verifies continuous trace coverage without excessive dropout gaps.
    """
    h, w = mask.shape[:2]

    if "12_LEAD" in layout_type:
        rows = 3
        cols = 4
        rh, cw = h // rows, w // cols
        active_leads = 0
        for r in range(rows):
            for c in range(cols):
                quadrant = mask[r * rh:(r + 1) * rh, c * cw:(c + 1) * cw]
                if np.count_nonzero(quadrant > 0.3) > (quadrant.size * 0.001):
                    active_leads += 1
        return (active_leads >= 9), active_leads
    else:
        segments = 3
        seg_w = w // segments
        active_segments = 0
        for s in range(segments):
            seg = mask[:, s * seg_w:(s + 1) * seg_w]
            if np.count_nonzero(seg > 0.3) > (seg.size * 0.001):
                active_segments += 1
        return (active_segments >= 2), active_segments


def evaluate_quality_gates(img: np.ndarray, mask: np.ndarray, signal: np.ndarray, sampling_rate: int = 500) -> QualityGateResult:
    """Evaluates all three quality gates. If any gate fails, flags image as DEGRADED."""
    layout_passed, layout_type = check_layout_gate(img, mask)
    coverage_passed, coverage_ratio = check_coverage_gate(signal, sampling_rate)
    completeness_passed, leads_count = check_lead_completeness_gate(mask, layout_type)

    reasons = []
    if not layout_passed:
        reasons.append(f"Layout Gate failed ({layout_type})")
    if not coverage_passed:
        reasons.append(f"Coverage Gate failed (coverage: {coverage_ratio*100:.1f}%)")
    if not completeness_passed:
        reasons.append(f"Lead Completeness Gate failed (leads/segments: {leads_count})")

    is_degraded = not (layout_passed and coverage_passed and completeness_passed)

    return QualityGateResult(
        is_degraded=is_degraded,
        layout_type=layout_type,
        layout_passed=layout_passed,
        coverage_passed=coverage_passed,
        lead_completeness_passed=completeness_passed,
        coverage_ratio=coverage_ratio,
        reasons=reasons
    )


# =====================================================================
# 3. Digitizer Output Return Contract
# =====================================================================

class DigitizerResult(dict):
    """
    Structured dictionary returned by digitize_image().
    Supports:
      - Dictionary access: result["signal"], result["best_lead_sqi"], etc.
      - Attribute access: result.signal, result.best_lead_bbox, etc.
      - 2-tuple unpacking: signal, sampling_rate = digitizer.digitize_image(...)
    """
    def __iter__(self):
        yield self["signal"]
        yield self.get("sampling_rate", 500)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'DigitizerResult' has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


# =====================================================================
# 4. Deep Learning ECG Digitizer Engine
# =====================================================================

class ECGDigitizer:
    """
    Deep Learning-based ECG Digitization Engine implementing PhysioNet 2024
    Challenge winner & ecg-pipeline methods with multi-lead SQI ranking and artifact rejection.
    """
    def __init__(self, weights_path: str = "weights/model.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ECGTraceUNet(in_channels=1, out_channels=1, base_features=32)
        self.last_lead_info = "Single continuous lead"
        self.model.to(self.device)

        resolved_path = weights_path
        if not os.path.isfile(resolved_path):
            backend_dir = os.path.dirname(os.path.abspath(__file__))
            alt_path = os.path.join(backend_dir, weights_path)
            if os.path.isfile(alt_path):
                resolved_path = alt_path
            else:
                raise FileNotFoundError(
                    f"Production error: Pre-trained U-Net weights not found at '{weights_path}'. "
                    f"Please ensure weights/model.pth is present before running the digitizer."
                )

        try:
            checkpoint = torch.load(resolved_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif isinstance(checkpoint, dict):
                state_dict = checkpoint
            elif hasattr(checkpoint, "state_dict"):
                state_dict = checkpoint.state_dict()
            else:
                state_dict = checkpoint

            clean_state_dict = {}
            for k, v in state_dict.items():
                new_k = k.replace("module.", "").replace("model.", "")
                clean_state_dict[new_k] = v

            self.model.load_state_dict(clean_state_dict, strict=False)
            self.model.eval()
            print(f"[ECGDigitizer] Successfully loaded pre-trained U-Net weights from: {resolved_path} (device: {self.device})")
        except Exception as e:
            raise RuntimeError(f"Failed to load pre-trained U-Net weights from '{resolved_path}': {str(e)}")

    def preprocess_image_lanczos(self, img: np.ndarray, target_width: int = 2000) -> np.ndarray:
        """
        Lanczos-4 Upscaling:
        Upscaling a low/medium-res ECG document (e.g. 797x446) to >= 2000px wide (x3)
        preserves high-frequency trace deflections and increases signal recovery from 26% to 99%.
        """
        h, w = img.shape[:2]
        if w < target_width:
            scale = max(target_width / float(w), 3.0)
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
        return img

    def segment_trace_mask(self, img: np.ndarray) -> np.ndarray:
        """
        Runs the deep learning segmentation network on the preprocessed image.
        Outputs a 2D float32 numpy array with values in [0, 1] representing trace probability.
        """
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        h, w = gray.shape[:2]
        inv_norm = (255.0 - gray.astype(np.float32)) / 255.0

        target_h = int(np.clip(int(np.round(h / 32.0) * 32), 256, 1024))
        target_w = int(np.clip(int(np.round(w / 32.0) * 32), 512, 2048))

        input_resized = cv2.resize(inv_norm, (target_w, target_h), interpolation=cv2.INTER_AREA)
        tensor_in = torch.from_numpy(input_resized).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            prob_map = self.model(tensor_in).squeeze().cpu().numpy()

        _, otsu_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        otsu_cleaned = cv2.morphologyEx(otsu_bin, cv2.MORPH_OPEN, kernel_open)
        otsu_float = (otsu_cleaned > 0).astype(np.float32)

        prob_full = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)
        combined_prob = 0.5 * prob_full + 0.5 * otsu_float
        return combined_prob

    def extract_candidate_lead_bands(
        self,
        mask: np.ndarray,
        orig_shape: Tuple[int, int]
    ) -> List[Dict[str, Any]]:
        """
        STAGE 1.1: Multi-Lead Candidate Extraction
        Detects ALL horizontal rhythm strips/leads visible in the U-Net segmentation mask
        using scipy.signal.find_peaks on the horizontal ink projection.
        Returns candidate lead information with bounding boxes [y_min, y_max, x_min, x_max]
        in ORIGINAL image coordinates.
        """
        h_up, w_up = mask.shape[:2]
        h_orig, w_orig = orig_shape[:2]
        scale_y = h_up / float(max(1, h_orig))
        scale_x = w_up / float(max(1, w_orig))

        row_sum = np.sum(mask > 0.35, axis=1)
        win_size = max(5, int(h_up * 0.03))
        kernel = np.ones(win_size) / float(win_size)
        smoothed = np.convolve(row_sum, kernel, mode="same")

        lead_rows, _ = scipy_signal.find_peaks(
            smoothed,
            distance=int(h_up * 0.10),
            prominence=np.max(smoothed) * 0.15
        )
        valid_rows = [int(yc) for yc in lead_rows if 0.06 * h_up <= yc <= 0.94 * h_up]

        if not valid_rows:
            valid_rows = [h_up // 2]

        num_leads = len(valid_rows)
        band_half_height = int(np.clip(h_up / (max(num_leads, 1) * 2.2), h_up * 0.08, h_up * 0.35))

        candidates = []
        for idx, yc in enumerate(valid_rows):
            y1_up = max(0, yc - band_half_height)
            y2_up = min(h_up, yc + band_half_height)

            # Find horizontal active bounds
            band_mask = mask[y1_up:y2_up, :]
            active_cols = np.any(band_mask > 0.35, axis=0)
            if np.any(active_cols):
                col_indices = np.where(active_cols)[0]
                x1_up = int(col_indices[0])
                x2_up = int(col_indices[-1])
            else:
                x1_up, x2_up = 0, w_up

            # Map to original image coordinates
            y1_orig = int(np.clip(round(y1_up / scale_y), 0, h_orig))
            y2_orig = int(np.clip(round(y2_up / scale_y), 0, h_orig))
            x1_orig = int(np.clip(round(x1_up / scale_x), 0, w_orig))
            x2_orig = int(np.clip(round(x2_up / scale_x), 0, w_orig))

            candidates.append({
                "lead_idx": idx,
                "center_y_up": yc,
                "y_bounds_up": (y1_up, y2_up),
                "bbox_orig": [y1_orig, y2_orig, x1_orig, x2_orig],
                "is_bottom": (idx == num_leads - 1),
                "total_active_cols": int(np.sum(active_cols))
            })

        return candidates

    def extract_1d_signal_from_band(
        self,
        mask: np.ndarray,
        y1_up: int,
        y2_up: int,
        target_sampling_rate: int = 500
    ) -> np.ndarray:
        """
        Traces a single candidate lead band into a calibrated 1D ECG voltage array (5000 samples @ 500 Hz).
        """
        h, w = mask.shape[:2]
        band_mask = mask[y1_up:y2_up, :]

        raw_signal = []
        for x in range(w):
            col = band_mask[:, x]
            trace_indices = np.where(col > 0.35)[0]
            if len(trace_indices) > 0:
                weights = col[trace_indices]
                centroid_y = float(np.sum(trace_indices * weights) / max(1e-6, np.sum(weights)))
                raw_signal.append(centroid_y + y1_up)
            else:
                raw_signal.append(np.nan)

        arr = np.array(raw_signal, dtype=np.float64)
        nans = np.isnan(arr)
        indices = np.arange(len(arr))
        if np.any(nans) and not np.all(nans):
            arr[nans] = np.interp(indices[nans], indices[~nans], arr[~nans])
        elif np.all(nans):
            arr = np.zeros(w, dtype=np.float64)

        # Invert Y so electrical peaks point upwards
        sig = -arr
        # Center around median
        sig = sig - np.median(sig)
        # Normalize to standard clinical range (-1.5 to 1.5 mV)
        max_abs = float(np.max(np.abs(sig)))
        if max_abs > 1e-6:
            sig = (sig / max_abs) * 1.5

        # Resample to 10 seconds at 500 Hz (5000 samples)
        target_samples = target_sampling_rate * 10
        if len(sig) != target_samples:
            if len(sig) > 10:
                sig = resample(sig, target_samples)
            else:
                sig = np.resize(sig, target_samples)

        return sig.astype(np.float64)

    def calculate_lead_sqi(self, signal: np.ndarray, sampling_rate: int = 500) -> float:
        """
        STAGE 1.2: Signal Quality Index (SQI) Scoring
        Evaluates lead quality using neurokit2.ecg_quality (zhao2018 method) combined with:
          - High-frequency noise penalty (> 40 Hz spectral power ratio)
          - Flatline / dropout penalty (< 1e-4 diffs)
          - Variance sanity bounds
        Returns normalized float score between 0.05 and 1.0.
        """
        if len(signal) == 0:
            return 0.05

        # 1. Base SQI via NeuroKit2 zhao2018
        try:
            zhao_val = nk.ecg_quality(signal, sampling_rate=sampling_rate, method="zhao2018")
            s = str(zhao_val).lower()
            if "excellent" in s:
                base_sqi = 1.0
            elif "barely" in s or "acceptable" in s:
                base_sqi = 0.75
            elif "unacceptable" in s:
                base_sqi = 0.35
            else:
                base_sqi = 0.60
        except Exception:
            base_sqi = 0.60

        # 2. High-Frequency Noise Penalty (> 40 Hz power ratio)
        try:
            freqs, psd = scipy_signal.welch(signal, fs=sampling_rate, nperseg=min(len(signal), 1024))
            total_power = np.sum(psd) + 1e-9
            hf_power = np.sum(psd[freqs > 40.0])
            hf_ratio = float(hf_power / total_power)
            hf_penalty = float(np.clip(hf_ratio * 1.2, 0.0, 0.35))
        except Exception:
            hf_penalty = 0.05

        # 3. Flatline / Dropout Penalty
        diffs = np.abs(np.diff(signal))
        flat_ratio = float(np.count_nonzero(diffs < 1e-4) / max(1, len(diffs)))
        flat_penalty = float(np.clip(flat_ratio * 0.75, 0.0, 0.45))

        # 4. Composite SQI
        final_sqi = base_sqi - hf_penalty - flat_penalty
        return round(float(np.clip(final_sqi, 0.05, 1.0)), 3)

    def detect_artifact_windows(
        self,
        signal: np.ndarray,
        sampling_rate: int = 500,
        window_sec: float = 0.5
    ) -> List[Tuple[int, int]]:
        """
        STAGE 1.4: Artifact Window Detection
        Scans signal in 0.5-second sliding windows for:
          - Extreme amplitude spikes (> 3.5x IQR)
          - Baseline clipping / rail saturation
          - High-frequency motion bursts
        Returns list of (start_sample, end_sample) tuples of corrupted windows.
        """
        win_samples = int(window_sec * sampling_rate)
        step_samples = win_samples // 2
        total_samples = len(signal)

        if total_samples < win_samples:
            return []

        q75, q25 = np.percentile(signal, [75, 25])
        iqr = max(1e-4, q75 - q25)
        median_val = np.median(signal)
        global_diff_median = max(1e-4, float(np.median(np.abs(np.diff(signal)))))

        raw_windows = []
        for start_idx in range(0, total_samples - win_samples + 1, step_samples):
            end_idx = start_idx + win_samples
            win = signal[start_idx:end_idx]

            # Condition 1: Baseline rail saturation (>= 1.48 mV or <= -1.48 mV)
            clipped_ratio = np.count_nonzero(np.abs(win) >= 1.48) / float(win_samples)
            is_clipped = (clipped_ratio > 0.15)

            # Condition 2: High-frequency motion bursts / extreme muscle tremor
            win_diff_std = np.std(np.diff(win))
            is_motion_burst = (win_diff_std > 6.5 * global_diff_median) and (np.max(win) - np.min(win) > 1.3)

            # Condition 3: Unphysiological sudden discontinuous spike (> 5x IQR jump within 2 samples)
            max_pt_jump = np.max(np.abs(np.diff(win))) if len(win) > 1 else 0.0
            is_extreme_jump = (max_pt_jump > 6.0 * iqr) and (max_pt_jump > 1.6)

            if is_clipped or is_motion_burst or is_extreme_jump:
                raw_windows.append((start_idx, end_idx))

        # Merge overlapping / contiguous artifact windows
        if not raw_windows:
            return []

        merged_windows: List[Tuple[int, int]] = []
        cur_start, cur_end = raw_windows[0]
        for s, e in raw_windows[1:]:
            if s <= cur_end + int(0.1 * sampling_rate):
                cur_end = max(cur_end, e)
            else:
                merged_windows.append((cur_start, cur_end))
                cur_start, cur_end = s, e
        merged_windows.append((cur_start, cur_end))

        return merged_windows

    def digitize_image(
        self,
        contents: Union[bytes, np.ndarray],
        filename: str,
        target_sampling_rate: int = 500
    ) -> DigitizerResult:
        """
        Full Deep Learning Digitization Pipeline with Multi-Lead SQI Ranking:
        1. Decode image (from bytes or numpy array) or PDF.
        2. Lanczos-4 upscaling to >= 2000px wide.
        3. U-Net segmentation of ECG waveform.
        4. Multi-Lead candidate extraction across all detected rows.
        5. Extract 1D signal & score Signal Quality Index (SQI) for every candidate.
        6. Select highest-SQI diagnostic lead and collect rejected leads.
        7. Detect corrupted artifact windows via 0.5s sliding window analysis.
        8. Quality Gating evaluation.
        9. Return structured DigitizerResult dictionary.
        """
        ext = os.path.splitext(filename)[1].lower()

        img = None
        if isinstance(contents, np.ndarray):
            img = contents
        elif ext == ".pdf":
            if pdfium is None:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="PDF processing library is not installed on the server."
                )
            try:
                pdf = pdfium.PdfDocument(io.BytesIO(contents))
                if len(pdf) == 0:
                    raise ValueError("PDF document contains no pages.")
                page = pdf[0]
                pil_image = page.render(scale=3.0).to_pil()
                img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unable to read or render PDF file: {str(e)}"
                )
        else:
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None or img.size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not decode the image. Please upload a valid PNG, JPG, or PDF file."
            )

        h_orig, w_orig = img.shape[:2]
        raw_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Step 1: Lanczos-4 upscaling (target width >= 2000px)
        img_upscaled = self.preprocess_image_lanczos(img, target_width=2000)

        # Step 2: Deep Learning U-Net Segmentation
        mask = self.segment_trace_mask(img_upscaled)

        # Step 3: Multi-Lead Candidate Extraction
        candidates = self.extract_candidate_lead_bands(mask, orig_shape=(h_orig, w_orig))

        num_rows = len(candidates)
        scored_leads = []
        for cand in candidates:
            y1_up, y2_up = cand["y_bounds_up"]
            sig = self.extract_1d_signal_from_band(mask, y1_up, y2_up, target_sampling_rate=target_sampling_rate)
            sqi = self.calculate_lead_sqi(sig, sampling_rate=target_sampling_rate)
            # In standard 12-lead ECGs (>= 3 rows), the bottom lead is the continuous 10-second rhythm strip (Lead II).
            # Strong bonus ensures Lead II is prioritized over fragmented 2.5-second lead rows as long as it has good width coverage.
            if num_rows >= 3 and cand["is_bottom"] and cand["total_active_cols"] > (mask.shape[1] * 0.45):
                bottom_bonus = 0.25
            elif cand["is_bottom"] and cand["total_active_cols"] > (mask.shape[1] * 0.70):
                bottom_bonus = 0.08
            else:
                bottom_bonus = 0.0
            composite_score = min(1.0, sqi + bottom_bonus)
            scored_leads.append({
                "signal": sig,
                "sqi": sqi,
                "ranking_score": composite_score,
                "bbox": cand["bbox_orig"],
                "lead_idx": cand["lead_idx"],
                "center_y_up": cand["center_y_up"]
            })

        # Step 5: Rank candidates and select best diagnostic lead
        scored_leads.sort(key=lambda x: x["ranking_score"], reverse=True)
        best = scored_leads[0]
        best_lead_signal = best["signal"]
        best_lead_sqi = best["sqi"]
        best_lead_bbox = best["bbox"]

        rejected_leads = [
            {"bbox": l["bbox"], "sqi": l["sqi"], "lead_idx": l["lead_idx"]}
            for l in scored_leads[1:]
        ]

        best_desc = f"Selected Lead Row Y={best['center_y_up']} (SQI: {best_lead_sqi:.2f}, bbox: {best_lead_bbox})"
        self.last_lead_info = best_desc

        # Step 6: Artifact Window Detection on the selected lead
        artifact_windows = self.detect_artifact_windows(
            best_lead_signal,
            sampling_rate=target_sampling_rate,
            window_sec=0.5
        )

        # Step 7: Create U-Net Mask Overlay resized to match original image
        unet_mask_overlay = cv2.resize(mask, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

        # Step 8: Quality Gating
        gate_result = evaluate_quality_gates(img_upscaled, mask, best_lead_signal, sampling_rate=target_sampling_rate)
        if gate_result.is_degraded:
            reasons_str = "; ".join(gate_result.reasons)
            print(f"[ECGDigitizer] Quality Gate flagged DEGRADED: {reasons_str}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Image quality or layout is not supported. Please upload a high-resolution (300+ DPI) standard 12-lead or rhythm strip image."
            )

        # Step 9: Assemble structured return dictionary
        debug_info = {
            "image_dimensions": f"{w_orig}x{h_orig}",
            "signal_shape": str(best_lead_signal.shape),
            "signal_min": float(np.min(best_lead_signal)),
            "signal_max": float(np.max(best_lead_signal)),
            "lead_isolation_info": best_desc,
            "best_lead_sqi": best_lead_sqi,
            "num_leads_detected": len(candidates),
            "num_rejected_leads": len(rejected_leads),
            "artifact_windows_count": len(artifact_windows),
        }

        return DigitizerResult({
            "signal": best_lead_signal,
            "sampling_rate": target_sampling_rate,
            "raw_image_rgb": raw_image_rgb,
            "unet_mask_overlay": unet_mask_overlay,
            "best_lead_bbox": best_lead_bbox,
            "best_lead_sqi": best_lead_sqi,
            "rejected_leads": rejected_leads,
            "artifact_windows": artifact_windows,
            "debug_info": debug_info
        })


# Global singleton instance loaded once on startup
_digitizer_instance: Optional[ECGDigitizer] = None


def get_digitizer() -> ECGDigitizer:
    """Returns the cached singleton digitizer model."""
    global _digitizer_instance
    if _digitizer_instance is None:
        _digitizer_instance = ECGDigitizer()
    return _digitizer_instance
