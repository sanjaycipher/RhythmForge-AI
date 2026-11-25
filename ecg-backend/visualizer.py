import io
import base64
from typing import List, Dict, Tuple, Optional, Any

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless thread-safe backend for FastAPI
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import MultipleLocator


def generate_diagnostic_preview(
    raw_image_rgb: Optional[np.ndarray],
    unet_mask_overlay: Optional[np.ndarray],
    best_lead_bbox: Optional[List[int]],
    best_lead_sqi: float,
    rejected_leads: Optional[List[Dict[str, Any]]],
    signal: np.ndarray,
    sampling_rate: int = 500,
    artifact_windows: Optional[List[Tuple[int, int]]] = None,
    beat_annotations: Optional[List[Dict[str, Any]]] = None,
    p_peaks: Optional[List[int]] = None,
    orphan_p_peaks: Optional[List[int]] = None,
    q_peaks: Optional[List[int]] = None,
    s_peaks: Optional[List[int]] = None,
    t_peaks: Optional[List[int]] = None,
    diagnosis: str = "Unknown",
    confidence: float = 0.0,
    metrics: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Renders a 2-panel high-DPI clinical preview image:
      1) Top Panel: Original ECG scan + U-Net trace segmentation overlay + SQI bounding boxes.
      2) Bottom Panel: Standard 25 mm/s, 10 mm/mV pink ECG paper grid with P-Q-R-S-T wave markers
         and floating beat-by-beat clinical badges.
    Never shows QRS: 0 ms by consistently resolving qrs_duration_ms and qrs_width_ms.
    Returns:
      Base64-encoded PNG string (without data URI prefix).
    """
    metrics = metrics or {}
    artifact_windows = artifact_windows or []
    beat_annotations = beat_annotations or []
    rejected_leads = rejected_leads or []

    has_image = raw_image_rgb is not None and raw_image_rgb.size > 0

    if has_image:
        fig = plt.figure(figsize=(15, 9.5), dpi=200, facecolor="#ffffff")
        gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.25], hspace=0.28)
        ax_vision = fig.add_subplot(gs[0])
        ax_ecg = fig.add_subplot(gs[1])
    else:
        fig, ax_ecg = plt.subplots(figsize=(15, 5.2), dpi=200, facecolor="#ffffff")
        ax_vision = None

    # =========================================================================
    # TOP PANEL: AI Computer Vision & Multi-Lead Selection
    # =========================================================================
    if ax_vision is not None and has_image:
        ax_vision.imshow(raw_image_rgb)
        img_h, img_w = raw_image_rgb.shape[:2]

        # Overlay U-Net segmentation mask in semi-transparent cyan
        if unet_mask_overlay is not None and unet_mask_overlay.size > 0:
            mask_norm = unet_mask_overlay.astype(np.float32)
            if mask_norm.max() > 1.0:
                mask_norm /= 255.0
            rgba_overlay = np.zeros((mask_norm.shape[0], mask_norm.shape[1], 4), dtype=np.float32)
            rgba_overlay[..., 0] = 0.0    # R
            rgba_overlay[..., 1] = 0.90   # G
            rgba_overlay[..., 2] = 1.0    # B (Neon Cyan)
            rgba_overlay[..., 3] = np.clip(mask_norm * 0.48, 0.0, 0.55)
            ax_vision.imshow(rgba_overlay)

        # Draw rejected leads in dashed red-gray
        for rej in rejected_leads:
            bbox = rej.get("bbox")
            rej_sqi = rej.get("sqi", 0.0)
            if bbox and len(bbox) == 4:
                y1, y2, x1, x2 = bbox
                rect = patches.Rectangle(
                    (x1, y1),
                    max(1, x2 - x1),
                    max(1, y2 - y1),
                    linewidth=1.2,
                    linestyle="--",
                    edgecolor="#d32f2f",
                    facecolor="#d32f2f",
                    alpha=0.10,
                )
                ax_vision.add_patch(rect)
                ax_vision.text(
                    x1 + 6,
                    max(12, y1 + 14),
                    f"REJECTED (SQI: {rej_sqi:.2f})",
                    color="#b71c1c",
                    fontsize=7.5,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#d32f2f", alpha=0.85),
                )

        # Draw selected diagnostic lead in bright solid green
        if best_lead_bbox and len(best_lead_bbox) == 4:
            y1, y2, x1, x2 = best_lead_bbox
            best_rect = patches.Rectangle(
                (x1, y1),
                max(1, x2 - x1),
                max(1, y2 - y1),
                linewidth=2.4,
                edgecolor="#00c853",
                facecolor="none",
            )
            ax_vision.add_patch(best_rect)
            ax_vision.text(
                x1 + 8,
                max(16, y1 - 8 if y1 > 24 else y1 + 18),
                f"SELECTED DIAGNOSTIC LEAD (SQI: {best_lead_sqi:.2f})",
                color="#ffffff",
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#00a152", edgecolor="#00c853", alpha=0.95),
            )

        ax_vision.set_xlim(0, img_w)
        ax_vision.set_ylim(img_h, 0)
        ax_vision.set_title(
            "AI Computer Vision Layer — U-Net Trace Segmentation & Multi-Lead SQI Selection",
            fontsize=11,
            fontweight="bold",
            color="#1a237e",
            pad=8,
            loc="left",
        )
        ax_vision.set_xlabel("Horizontal Coordinates (px)", fontsize=8.5, color="#455a64")
        ax_vision.set_ylabel("Vertical Coordinates (px)", fontsize=8.5, color="#455a64")
        ax_vision.tick_params(labelsize=8, colors="#455a64")

    # =========================================================================
    # BOTTOM PANEL: Annotated Rhythm Strip (25 mm/s, 10 mm/mV)
    # =========================================================================
    sig = np.asarray(signal, dtype=np.float64)
    n_samples = len(sig)
    duration_sec = n_samples / float(sampling_rate)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    # Standard ECG Paper Grid: Minor = 0.04s / 0.1mV, Major = 0.20s / 0.5mV
    ax_ecg.set_facecolor("#fff8f8")
    ax_ecg.xaxis.set_major_locator(MultipleLocator(0.2))
    ax_ecg.xaxis.set_minor_locator(MultipleLocator(0.04))
    ax_ecg.yaxis.set_major_locator(MultipleLocator(0.5))
    ax_ecg.yaxis.set_minor_locator(MultipleLocator(0.1))

    ax_ecg.grid(which="major", color="#f28b82", linestyle="-", linewidth=0.75, alpha=0.75)
    ax_ecg.grid(which="minor", color="#f8bbd0", linestyle="-", linewidth=0.35, alpha=0.65)

    # Shade Artifact Windows (Safe from healthy R-peaks)
    for idx, (s_start, s_end) in enumerate(artifact_windows):
        t_start = max(0.0, s_start / float(sampling_rate))
        t_end = min(duration_sec, s_end / float(sampling_rate))
        if t_end > t_start:
            ax_ecg.axvspan(
                t_start,
                t_end,
                color="#9e9e9e",
                alpha=0.32,
                hatch="//",
                label="Artifact (Ignored)" if idx == 0 else None,
            )
            ax_ecg.text(
                (t_start + t_end) / 2.0,
                1.58,
                "ARTIFACT\nIGNORED",
                color="#424242",
                fontsize=7.5,
                fontweight="bold",
                ha="center",
                va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#eeeeee", edgecolor="#757575", alpha=0.9),
            )

    # Plot Digitized ECG Trace
    ax_ecg.plot(t, sig, color="#111827", linewidth=1.35, zorder=4, label="Digitized ECG (500 Hz)")

    def _valid_indices(indices: Optional[List[int]]) -> np.ndarray:
        if not indices:
            return np.array([], dtype=int)
        arr = np.asarray(indices, dtype=int)
        return arr[(arr >= 0) & (arr < n_samples)]

    # Conducted P-Waves (Green Upward Triangles)
    valid_p = _valid_indices(p_peaks)
    if len(valid_p) > 0:
        ax_ecg.scatter(
            t[valid_p],
            sig[valid_p] + 0.08,
            marker="^",
            s=42,
            color="#00c853",
            edgecolors="#004d40",
            linewidths=0.6,
            zorder=6,
            label="P-Wave (Conducted)",
        )

    # Blocked / Orphan P-Waves (Red X Markers for 2nd/3rd Degree AVB)
    valid_orphan_p = _valid_indices(orphan_p_peaks)
    if len(valid_orphan_p) > 0:
        ax_ecg.scatter(
            t[valid_orphan_p],
            sig[valid_orphan_p] + 0.12,
            marker="X",
            s=58,
            color="#d50000",
            edgecolors="white",
            linewidths=0.6,
            zorder=7,
            label="Dropped / Blocked P-Wave",
        )
        for op_idx in valid_orphan_p:
            ax_ecg.text(
                t[op_idx],
                min(1.65, sig[op_idx] + 0.24),
                "Blocked P",
                color="#b71c1c",
                fontsize=6.8,
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffebee", edgecolor="#ef5350", alpha=0.9),
            )

    # Q, S, and T Markers
    valid_q = _valid_indices(q_peaks)
    valid_s = _valid_indices(s_peaks)
    valid_t = _valid_indices(t_peaks)

    if len(valid_q) > 0:
        ax_ecg.scatter(t[valid_q], sig[valid_q] - 0.05, marker="v", s=26, color="#1565c0", zorder=5, label="Q / S Waves")
    if len(valid_s) > 0:
        ax_ecg.scatter(t[valid_s], sig[valid_s] - 0.05, marker="v", s=26, color="#1565c0", zorder=5)
    if len(valid_t) > 0:
        ax_ecg.scatter(t[valid_t], sig[valid_t] + 0.06, marker="d", s=30, color="#6a1b9a", zorder=5, label="T-Wave")

    # Beat-by-Beat R-Peaks & Floating Clinical Badges (anti-overlap staggering)
    r_x, r_y = [], []
    prev_badge_time = -1.0
    stagger_level = 0
    for beat in beat_annotations:
        s_idx = int(beat.get("sample_idx", -1))
        if 0 <= s_idx < n_samples:
            b_type = str(beat.get("beat_type", "N"))
            bpm = beat.get("instant_bpm")
            b_time = t[s_idx]
            b_val = sig[s_idx]

            if b_type == "Artifact":
                continue

            r_x.append(b_time)
            r_y.append(b_val)

            if b_type in ("PVC", "Escape"):
                badge_color, badge_bg = "#d32f2f", "#ffebee"
            elif b_type in ("PAC", "Aberrant"):
                badge_color, badge_bg = "#ef6c00", "#fff3e0"
            elif b_type == "AFib":
                badge_color, badge_bg = "#6a1b9a", "#f3e5f5"
            else:
                badge_color, badge_bg = "#1b5e20", "#e8f5e9"

            bpm_str = f"\n{int(round(bpm))} bpm" if bpm and bpm > 0 else ""

            if prev_badge_time >= 0 and (b_time - prev_badge_time) < 0.40:
                stagger_level = (stagger_level + 1) % 2
            else:
                stagger_level = 0
            prev_badge_time = b_time

            y_offset = 0.22 if stagger_level == 0 else 0.50
            badge_y = min(1.75, max(0.35, b_val + y_offset))

            ax_ecg.text(
                b_time,
                badge_y,
                f"{b_type}{bpm_str}",
                color=badge_color,
                fontsize=6.5,
                fontweight="bold",
                ha="center",
                va="bottom",
                zorder=8,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=badge_bg, edgecolor=badge_color, linewidth=0.7, alpha=0.92),
            )

    if r_x:
        ax_ecg.scatter(
            r_x,
            r_y,
            marker="o",
            s=38,
            color="#e53935",
            edgecolors="#ffffff",
            linewidths=0.8,
            zorder=7,
            label="R-Peak (QRS)",
        )

    # Header Summary Banner (Consistent Metric Keys: Never QRS: 0 ms)
    hr_val = metrics.get("heart_rate_bpm") or metrics.get("hr_bpm") or 0.0
    qrs_val = metrics.get("qrs_duration_ms") or metrics.get("qrs_width_ms") or metrics.get("qrs_ms") or 0.0
    pr_val = metrics.get("pr_interval_ms") or metrics.get("pr_ms")
    pr_text = f"{pr_val:.0f} ms" if isinstance(pr_val, (int, float)) and pr_val > 0 else "N/A"

    summary_title = (
        f"Annotated Rhythm Strip (25 mm/s, 10 mm/mV)  |  "
        f"Finding: {diagnosis} ({confidence:.0f}%)  |  "
        f"HR: {hr_val:.1f} bpm  |  QRS: {qrs_val:.0f} ms  |  PR: {pr_text}"
    )
    ax_ecg.set_title(summary_title, fontsize=10.5, fontweight="bold", color="#b71c1c", pad=10, loc="left")
    ax_ecg.set_xlim(0.0, duration_sec)
    ax_ecg.set_ylim(-1.65, 1.95)
    ax_ecg.set_xlabel("Time (seconds — 1 large box = 0.20 s, 1 small box = 0.04 s)", fontsize=8.5, color="#455a64")
    ax_ecg.set_ylabel("Amplitude (mV — 1 large box = 0.5 mV)", fontsize=8.5, color="#455a64")
    ax_ecg.tick_params(labelsize=8, colors="#455a64")
    ax_ecg.legend(loc="lower right", ncol=6, fontsize=7.5, framealpha=0.92, edgecolor="#cfd8dc")

    # Use safe subplots_adjust to prevent tight_layout warning on custom GridSpec
    if has_image:
        fig.subplots_adjust(top=0.95, bottom=0.06, left=0.06, right=0.98, hspace=0.28)
    else:
        fig.subplots_adjust(top=0.90, bottom=0.12, left=0.06, right=0.98)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
