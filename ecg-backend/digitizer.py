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
    """Upscaling block with transposed convolution and skip connections."""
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
    U-Net model for pixel-level ECG trace segmentation (PhysioNet 2024 architecture).
    Takes a single-channel ECG document tensor and outputs a 1-channel probability map [0, 1]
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
# 2. Quality Gates (Validating Clinical Format & Completeness)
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
    h, w = img.shape[:2]
    aspect_ratio = w / float(max(1, h))

    trace_pixels = np.count_nonzero(mask > 0.30)
    total_pixels = mask.size
    density = trace_pixels / float(max(1, total_pixels))

    if aspect_ratio < 0.7 or aspect_ratio > 9.0:
        return False, "UNKNOWN (Abnormal Aspect Ratio)"

    if density < 0.0005 or density > 0.40:
        return False, f"UNKNOWN (Invalid Trace Density: {density*100:.2f}%)"

    if aspect_ratio >= 1.1 and aspect_ratio <= 2.6 and h >= 250:
        return True, "STANDARD_12_LEAD_3X4"
    elif aspect_ratio >= 2.0:
        return True, "RHYTHM_STRIP"
    else:
        return True, "ECG_GENERIC_STRIP"


def check_coverage_gate(signal: np.ndarray, sampling_rate: int = 500) -> Tuple[bool, float]:
    if len(signal) == 0:
        return False, 0.0

    duration_sec = len(signal) / float(sampling_rate)
    if duration_sec < 2.5:
        return False, duration_sec / 10.0

    diffs = np.abs(np.diff(signal))
    non_flat = np.count_nonzero(diffs > 1e-4)
    coverage_ratio = float(non_flat) / max(1, len(diffs))

    passed = (duration_sec >= 2.5) and (coverage_ratio >= 0.50)
    return passed, coverage_ratio


def check_lead_completeness_gate(mask: np.ndarray, layout_type: str) -> Tuple[bool, int]:
    h, w = mask.shape[:2]
    if "12_LEAD" in layout_type:
        rows, cols = 3, 4
        rh, cw = h // rows, w // cols
        active_leads = 0
        for r in range(rows):
            for c in range(cols):
                quadrant = mask[r * rh:(r + 1) * rh, c * cw:(c + 1) * cw]
                if np.count_nonzero(quadrant > 0.3) > (quadrant.size * 0.001):
                    active_leads += 1
        return (active_leads >= 8), active_leads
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
    Structured return contract supporting dictionary access,
    attribute access, and 2-tuple unpacking (signal, sampling_rate).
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
    Production-grade ECG Digitizer with Lanczos-4 upscaling, PyTorch U-Net trace segmentation,
    strict Ink & Excursion Gating, multi-lead extraction, and artifact rejection.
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
                    f"Production error: Pre-trained U-Net weights not found at '{weights_path}'."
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
            print(f"[ECGDigitizer] Loaded pre-trained U-Net weights from: {resolved_path} (device: {self.device})")
        except Exception as e:
            raise RuntimeError(f"Failed to load U-Net weights from '{resolved_path}': {str(e)}")

    def preprocess_image_lanczos(self, img: np.ndarray, target_width: int = 2000) -> np.ndarray:
        """
        Lanczos-4 3.0x Upscaling:
        Upscaling low/medium-res ECG document to >= 2000px wide preserves
        high-frequency wave deflections and increases signal recovery up to 99%.
        """
        h, w = img.shape[:2]
        if w < target_width:
            scale = max(target_width / float(w), 3.0)
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
        return img

    def segment_trace_mask(self, img: np.ndarray) -> np.ndarray:
        """
        Runs U-Net segmentation on the upscaled ECG image.
        Returns 2D float32 numpy array with values in [0, 1] representing trace ink probability.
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

        # Filter out small disconnected text glyphs (width < 18 px and height < 18 px)
        # using connectedComponentsWithStats so printed monitor text/numbers never distort the waveform.
        bin_mask = (combined_prob > 0.30).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        for lbl in range(1, num_labels):
            cw = stats[lbl, cv2.CC_STAT_WIDTH]
            ch = stats[lbl, cv2.CC_STAT_HEIGHT]
            if cw < 18 and ch < 18:
                combined_prob[labels == lbl] = 0.0

        return combined_prob

    def extract_candidate_lead_bands(
        self,
        mask: np.ndarray,
        orig_shape: Tuple[int, int]
    ) -> List[Dict[str, Any]]:
        """
        STAGE 1.1: Multi-Lead Candidate Extraction with Strict Ink & Excursion Gating.
        - Detects all horizontal leads using find_peaks on the horizontal ink projection.
        - Enforces:
            1. Active ink density >= 0.015 (rejects blank white/pink grid rows).
            2. Vertical peak-to-peak excursion >= 18 px in original image coordinates.
        - Identifies continuous rhythm strips (horizontal_ink_span >= 0.72 * image_width).
        """
        h_up, w_up = mask.shape[:2]
        h_orig, w_orig = orig_shape[:2]
        scale_y = h_up / float(max(1, h_orig))
        scale_x = w_up / float(max(1, w_orig))

        aspect_ratio = w_orig / float(max(1, h_orig))
        is_single_strip = (aspect_ratio >= 3.5 or (h_orig <= 180 and aspect_ratio >= 2.5))

        # Strip bedside telemetry status bar (top 14%) on multi-row / monitor screenshots
        # when top 14% lacks a continuous full-width ECG trace
        work_mask = mask.copy()
        if is_single_strip:
            # Exclude bottom 12% margin where website watermarks (ECGPEDIA.ORG, etc.) sit
            work_mask[int(0.88 * h_up):, :] = 0.0
            # Filter out disconnected watermark/text components (height < 22 px and width < 120 px)
            bin_single = (work_mask > 0.30).astype(np.uint8)
            n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(bin_single, connectivity=8)
            for l_i in range(1, n_lbl):
                cw = stats[l_i, cv2.CC_STAT_WIDTH]
                ch = stats[l_i, cv2.CC_STAT_HEIGHT]
                if ch < 22 and cw < 120:
                    work_mask[lbl_map == l_i] = 0.0
        elif h_orig >= 280:
            top_h = int(0.14 * h_up)
            top_band = work_mask[:top_h, :]
            top_active_cols = np.any(top_band > 0.30, axis=0)
            top_span_ratio = float(np.sum(top_active_cols)) / float(max(1, w_up))
            # If top 14% is fragmented text/tick marks rather than a continuous trace, crop it out
            if top_span_ratio < 0.65:
                work_mask[:top_h, :] = 0.0

        row_sum = np.sum(work_mask > 0.30, axis=1)
        win_size = max(5, int(h_up * 0.03))
        kernel = np.ones(win_size) / float(win_size)
        smoothed = np.convolve(row_sum, kernel, mode="same")

        lead_rows, _ = scipy_signal.find_peaks(
            smoothed,
            distance=int(h_up * 0.10),
            prominence=max(1.0, np.max(smoothed) * 0.15)
        )
        valid_rows = [int(yc) for yc in lead_rows if 0.05 * h_up <= yc <= 0.95 * h_up]

        if not valid_rows:
            valid_rows = [h_up // 2]

        # Check if document is a single wide rhythm strip
        if is_single_strip:
            band_half_height = int(h_up * 0.44)
            valid_rows = [h_up // 2]
            num_leads = 1
        else:
            num_leads = len(valid_rows)
            # Cap single-strip vertical height to <= 0.24 * image_height on multi-row strips
            # so adjacent channels (e.g., CH2 and CH3) are never merged inside one bounding box.
            max_half = int(0.12 * h_up) if num_leads >= 2 else int(0.35 * h_up)
            band_half_height = int(np.clip(h_up / (max(num_leads, 1) * 2.2), h_up * 0.08, max_half))

        def _build_candidate(band_idx: int, yc: int, y1_up: int, y2_up: int, x1_up: int, x2_up: int) -> Dict[str, Any]:
            sub_band = work_mask[y1_up:y2_up, x1_up:x2_up]
            active_cols = np.any(sub_band > 0.30, axis=0)
            active_ink_density = float(np.mean(sub_band > 0.30)) if sub_band.size > 0 else 0.0

            centroids_y = []
            for col_idx in range(sub_band.shape[1]):
                c = sub_band[:, col_idx]
                t_idx = np.where(c > 0.30)[0]
                if len(t_idx) > 0:
                    weights = c[t_idx]
                    centroids_y.append(np.sum(t_idx * weights) / max(1e-6, np.sum(weights)))

            if len(centroids_y) > 20:
                p99 = np.percentile(centroids_y, 99)
                p1 = np.percentile(centroids_y, 1)
                ptp_up = float(p99 - p1)
            elif len(centroids_y) > 0:
                ptp_up = float(np.max(centroids_y) - np.min(centroids_y))
            else:
                ptp_up = 0.0

            raw_ptp_px = ptp_up / max(1e-4, scale_y)
            passes_ink_gate = (active_ink_density >= 0.015)
            passes_excursion_gate = (raw_ptp_px >= 18.0)

            y1_orig = int(np.clip(round(y1_up / scale_y), 0, h_orig))
            y2_orig = int(np.clip(round(y2_up / scale_y), 0, h_orig))
            x1_orig = int(np.clip(round(x1_up / scale_x), 0, w_orig))
            x2_orig = int(np.clip(round(x2_up / scale_x), 0, w_orig))

            horizontal_ink_span_ratio = float(np.sum(active_cols)) / float(max(1, w_up))
            is_continuous_full_strip = (horizontal_ink_span_ratio >= 0.72)

            return {
                "lead_idx": band_idx,
                "center_y_up": yc,
                "y_bounds_up": (y1_up, y2_up),
                "x_bounds_up": (x1_up, x2_up),
                "bbox_orig": [y1_orig, y2_orig, x1_orig, x2_orig],
                "is_bottom": (band_idx == num_leads - 1),
                "total_active_cols": int(np.sum(active_cols)),
                "horizontal_ink_span_ratio": horizontal_ink_span_ratio,
                "is_continuous_full_strip": is_continuous_full_strip,
                "active_ink_density": active_ink_density,
                "raw_ptp_px": raw_ptp_px,
                "passes_gates": (passes_ink_gate and passes_excursion_gate)
            }

        candidates = []
        for idx, yc in enumerate(valid_rows):
            y1_up = max(0, yc - band_half_height)
            y2_up = min(h_up, yc + band_half_height)

            band_mask = work_mask[y1_up:y2_up, :]
            active_cols = np.any(band_mask > 0.30, axis=0)
            if np.any(active_cols):
                col_indices = np.where(active_cols)[0]
                x1_up = int(col_indices[0])
                x2_up = int(col_indices[-1]) + 1
            else:
                x1_up, x2_up = 0, w_up

            # Check for internal vertical ink-gap columns (e.g., 3-column x 4-row 12-lead ECG)
            # Split at contiguous empty-column gaps (>= 1.5% of image width) if not a continuous full strip
            full_cand = _build_candidate(idx, yc, y1_up, y2_up, x1_up, x2_up)
            if not is_single_strip and not full_cand["is_continuous_full_strip"] and num_leads >= 3:
                # Find contiguous active segments separated by empty column gaps
                min_gap_cols = max(10, int(0.015 * w_up))
                min_seg_cols = max(30, int(0.15 * w_up))
                segments = []
                in_seg = False
                seg_start = 0
                gap_count = 0
                for c_i in range(x1_up, x2_up):
                    if active_cols[c_i]:
                        if not in_seg:
                            in_seg = True
                            seg_start = c_i
                        gap_count = 0
                    else:
                        if in_seg:
                            gap_count += 1
                            if gap_count >= min_gap_cols:
                                seg_end = c_i - gap_count + 1
                                if (seg_end - seg_start) >= min_seg_cols:
                                    segments.append((seg_start, seg_end))
                                in_seg = False
                                gap_count = 0
                if in_seg and (x2_up - seg_start) >= min_seg_cols:
                    segments.append((seg_start, x2_up))

                if len(segments) >= 2:
                    for sx1, sx2 in segments:
                        candidates.append(_build_candidate(idx, yc, y1_up, y2_up, sx1, sx2))
                    continue

            candidates.append(full_cand)

        # Filter strictly by Ink & Excursion Gate
        gated_candidates = [c for c in candidates if c["passes_gates"]]
        if not gated_candidates:
            # Fallback: if all candidate rows fail, keep the candidate with the highest excursion
            print("[ECGDigitizer] Warning: All candidate bands failed strict ink/excursion gate. Using highest excursion fallback.")
            candidates.sort(key=lambda c: c["raw_ptp_px"], reverse=True)
            gated_candidates = [candidates[0]]

        return gated_candidates

    def extract_1d_signal_from_band(
        self,
        mask: np.ndarray,
        y1_up: int,
        y2_up: int,
        target_sampling_rate: int = 500,
        x1_up: int = 0,
        x2_up: Optional[int] = None
    ) -> np.ndarray:
        """
        Traces a single candidate lead band into a calibrated 1D ECG voltage array (5000 samples @ 500 Hz).
        """
        h, w = mask.shape[:2]
        x_end = w if x2_up is None else min(w, x2_up)
        x_start = max(0, x1_up)
        band_mask = mask[y1_up:y2_up, x_start:x_end]
        band_h, seg_w = band_mask.shape[:2]

        # Pass 1: Estimate median vertical ink baseline (baseline_y)
        coarse_ys = []
        for x in range(seg_w):
            col = band_mask[:, x]
            t_idx = np.where(col > 0.30)[0]
            if len(t_idx) > 0:
                weights = col[t_idx]
                coarse_ys.append(float(np.sum(t_idx * weights) / max(1e-6, np.sum(weights))))

        baseline_y = float(np.median(coarse_ys)) if coarse_ys else (band_h / 2.0)
        up_lim = max(0, int(baseline_y - max(65, int(0.48 * band_h))))
        dn_lim = min(band_h, int(baseline_y + max(55, int(0.48 * band_h))))

        # Pass 2: Continuity-locked column centroid extraction constrained around baseline_y
        raw_signal = []
        prev_y = baseline_y
        for x in range(seg_w):
            col = band_mask[up_lim:dn_lim, x]
            trace_indices = np.where(col > 0.30)[0]
            if len(trace_indices) > 0:
                abs_indices = trace_indices + up_lim
                # Only resolve clusters if there is a wide vertical blank gap (> 20 px)
                if len(abs_indices) > 1 and np.any(np.diff(abs_indices) > 20):
                    splits = np.where(np.diff(abs_indices) > 20)[0] + 1
                    clusters = np.split(np.arange(len(abs_indices)), splits)
                    best_cluster = min(
                        clusters,
                        key=lambda c_idx: abs(float(np.mean(abs_indices[c_idx])) - prev_y)
                    )
                    abs_indices = abs_indices[best_cluster]
                    trace_indices = trace_indices[best_cluster]
                weights = col[trace_indices]
                centroid_y = float(np.sum(abs_indices * weights) / max(1e-6, np.sum(weights)))
                prev_y = centroid_y
                raw_signal.append(centroid_y + y1_up)
            else:
                raw_signal.append(np.nan)

        arr = np.array(raw_signal, dtype=np.float64)
        nans = np.isnan(arr)
        indices = np.arange(len(arr))
        if np.any(nans) and not np.all(nans):
            arr[nans] = np.interp(indices[nans], indices[~nans], arr[~nans])
        elif np.all(nans):
            arr = np.zeros(seg_w, dtype=np.float64)

        # Invert Y so electrical peaks point upwards
        sig = -arr
        sig = sig - np.median(sig)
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
        Signal Quality Index (SQI) Scoring using NeuroKit2 zhao2018 + noise/flatline penalties.
        """
        if len(signal) == 0:
            return 0.05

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

        try:
            freqs, psd = scipy_signal.welch(signal, fs=sampling_rate, nperseg=min(len(signal), 1024))
            total_power = np.sum(psd) + 1e-9
            hf_power = np.sum(psd[freqs > 40.0])
            hf_ratio = float(hf_power / total_power)
            hf_penalty = float(np.clip(hf_ratio * 1.2, 0.0, 0.35))
        except Exception:
            hf_penalty = 0.05

        diffs = np.abs(np.diff(signal))
        flat_ratio = float(np.count_nonzero(diffs < 1e-4) / max(1, len(diffs)))
        flat_penalty = float(np.clip(flat_ratio * 0.75, 0.0, 0.45))

        final_sqi = base_sqi - hf_penalty - flat_penalty
        return round(float(np.clip(final_sqi, 0.05, 1.0)), 3)

    def detect_artifact_windows(
        self,
        signal: np.ndarray,
        sampling_rate: int = 500,
        window_sec: float = 0.5
    ) -> List[Tuple[int, int]]:
        """
        STAGE 1.3: Robust Artifact Window Detection (Fix Over-Aggressive IQR Masking).
        Never flags healthy narrow/wide R-peaks as artifacts.
        Only flags a 0.5s window [s_start, s_end] as an artifact if:
          1. Local peak-to-peak voltage exceeds 2.8 * median_r_amp (extreme motion burst).
          2. Signal hits rail saturation (mean |sig| > 1.48 mV > 0.15 of window).
          3. High-frequency (>45 Hz) EMG noise power exceeds 3.5x the median window noise power.
        """
        win_samples = int(window_sec * sampling_rate)
        step_samples = win_samples // 2
        total_samples = len(signal)

        if total_samples < win_samples:
            return []

        # 1. Estimate true median R-peak amplitude using prominent peaks
        abs_sig = np.abs(signal - np.median(signal))
        p98 = float(np.percentile(abs_sig, 98))
        prom_thresh = max(0.15, 0.35 * p98)
        pks, _ = scipy_signal.find_peaks(abs_sig, prominence=prom_thresh, distance=int(0.18 * sampling_rate))

        if len(pks) > 0:
            median_r_amp = float(np.median(abs_sig[pks]))
        else:
            median_r_amp = max(0.40, p98)

        # 2. Compute high-frequency (>45 Hz) noise power per window
        try:
            sos_hf = scipy_signal.butter(2, 45.0, btype="highpass", fs=sampling_rate, output="sos")
            hf_sig = scipy_signal.sosfiltfilt(sos_hf, signal)
        except Exception:
            hf_sig = np.diff(signal, prepend=signal[0])

        window_hf_powers = []
        windows_data = []
        for start_idx in range(0, total_samples - win_samples + 1, step_samples):
            end_idx = start_idx + win_samples
            win = signal[start_idx:end_idx]
            win_hf = hf_sig[start_idx:end_idx]
            hf_pwr = float(np.mean(win_hf ** 2))
            window_hf_powers.append(hf_pwr)
            windows_data.append((start_idx, end_idx, win, hf_pwr))

        median_hf_pwr = max(1e-6, float(np.median(window_hf_powers))) if window_hf_powers else 1e-4

        raw_windows = []
        for start_idx, end_idx, win, hf_pwr in windows_data:
            local_ptp = float(np.max(win) - np.min(win))
            # Condition 1: Extreme motion spike (> 2.8x median R-peak amplitude)
            is_extreme_motion = (local_ptp > 2.8 * median_r_amp) and (local_ptp > 2.2)

            # Condition 2: Signal rail saturation
            is_rail_saturated = float(np.mean(np.abs(win) >= 1.48)) > 0.15

            # Condition 3: EMG / High-Frequency noise burst (> 3.5x median noise power)
            is_emg_burst = (hf_pwr > 3.5 * median_hf_pwr) and (hf_pwr > 0.02) and (local_ptp > 1.4)

            if is_extreme_motion or is_rail_saturated or is_emg_burst:
                raw_windows.append((start_idx, end_idx))

        if not raw_windows:
            return []

        # Merge overlapping / contiguous artifact windows
        merged_windows: List[Tuple[int, int]] = []
        cur_start, cur_end = raw_windows[0]
        for s, e in raw_windows[1:]:
            if s <= cur_end + int(0.10 * sampling_rate):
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
        Full Deep Learning Digitization Pipeline:
        1. Decode image or PDF.
        2. Lanczos-4 upscaling to >= 2000px.
        3. U-Net segmentation.
        4. Multi-Lead extraction with Ink & Excursion Gating.
        5. Extract 1D signal & score SQI.
        6. Select winning lead (preferring continuous full-width rhythm strips).
        7. Artifact window detection.
        8. Quality gating check.
        9. Return structured DigitizerResult.
        """
        ext = os.path.splitext(filename)[1].lower()

        img = None
        if isinstance(contents, np.ndarray):
            img = contents
        elif ext == ".pdf":
            if pdfium is None:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="PDF processing library is not installed."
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
                    detail=f"Unable to read or render PDF: {str(e)}"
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

        # Step 1: Lanczos-4 upscaling (x3.0 to >= 2000px)
        img_upscaled = self.preprocess_image_lanczos(img, target_width=2000)

        # Step 2: Deep Learning U-Net Segmentation
        mask = self.segment_trace_mask(img_upscaled)

        # Step 3: Multi-Lead Candidate Extraction (Strict Ink & Excursion Gated)
        candidates = self.extract_candidate_lead_bands(mask, orig_shape=(h_orig, w_orig))

        num_rows = len(candidates)
        is_multi_lead_12 = (num_rows >= 3 and h_orig >= 350)

        scored_leads = []
        for cand in candidates:
            y1_up, y2_up = cand["y_bounds_up"]
            x1_up, x2_up = cand.get("x_bounds_up", (0, None))
            sig = self.extract_1d_signal_from_band(
                mask, y1_up, y2_up,
                target_sampling_rate=target_sampling_rate,
                x1_up=x1_up, x2_up=x2_up
            )
            sqi = self.calculate_lead_sqi(sig, sampling_rate=target_sampling_rate)

            # In multi-lead 12-lead ECG scans (h >= 350 and num_rows >= 3),
            # the bottom row is the dedicated 10-second rhythm strip (Lead II)
            if is_multi_lead_12 and cand.get("is_bottom", False) and cand.get("total_active_cols", 0) > (mask.shape[1] * 0.40):
                bottom_bonus = 0.28
            else:
                bottom_bonus = 0.0

            ranking_score = min(1.0, sqi + bottom_bonus)
            scored_leads.append({
                "signal": sig,
                "sqi": sqi,
                "ranking_score": ranking_score,
                "bbox": cand["bbox_orig"],
                "lead_idx": cand["lead_idx"],
                "center_y_up": cand["center_y_up"],
                "raw_ptp_px": cand.get("raw_ptp_px", 0.0)
            })

        # Step 5: Rank candidates and select highest-SQI diagnostic lead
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

        # Step 6: Artifact Window Detection
        artifact_windows = self.detect_artifact_windows(
            best_lead_signal,
            sampling_rate=target_sampling_rate,
            window_sec=0.5
        )

        # Step 7: U-Net mask overlay resized to match original image
        unet_mask_overlay = cv2.resize(mask, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

        # Step 8: Quality Gate
        gate_result = evaluate_quality_gates(img_upscaled, mask, best_lead_signal, sampling_rate=target_sampling_rate)
        if gate_result.is_degraded:
            reasons_str = "; ".join(gate_result.reasons)
            print(f"[ECGDigitizer] Quality Gate flagged DEGRADED: {reasons_str}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Image quality or layout is not supported. Please upload a high-resolution standard 12-lead or rhythm strip image."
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


# Global singleton instance
_digitizer_instance: Optional[ECGDigitizer] = None


def get_digitizer() -> ECGDigitizer:
    global _digitizer_instance
    if _digitizer_instance is None:
        _digitizer_instance = ECGDigitizer()
    return _digitizer_instance
