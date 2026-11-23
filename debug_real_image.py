import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append("ecg-backend")
from digitizer import get_digitizer
from main import compute_ecg_metrics_and_findings

def debug_image(image_path: str, output_dir: str = "debug_output"):
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    print(f"\n=======================================================")
    print(f"[DEBUG] Analyzing Real Image: {image_path}")
    print(f"=======================================================")

    if not os.path.isfile(image_path):
        print(f"[ERROR] File not found: {image_path}")
        return

    with open(image_path, "rb") as f:
        contents = f.read()

    orig_img = cv2.imread(image_path)
    if orig_img is not None:
        h, w = orig_img.shape[:2]
        print(f"[DEBUG] Original Image Shape: {w}x{h} (Aspect Ratio: {w/max(1,h):.2f})")
    else:
        print(f"[DEBUG] Could not read image with cv2.")

    digitizer = get_digitizer()

    try:
        # Step 1: Upscaling
        upscaled = digitizer.preprocess_image_lanczos(orig_img, target_width=2000)
        print(f"[DEBUG] Upscaled Shape: {upscaled.shape[1]}x{upscaled.shape[0]}")

        # Step 2: U-Net trace segmentation
        mask = digitizer.segment_trace_mask(upscaled)
        mask_active_ratio = np.count_nonzero(mask > 0.35) / mask.size
        print(f"[DEBUG] U-Net Trace Mask Active Pixels (>0.35): {mask_active_ratio*100:.2f}%")

        # Step 3: Full digitization
        signal, sampling_rate = digitizer.digitize_image(contents, os.path.basename(image_path), target_sampling_rate=500)
        print(f"[DEBUG] Extracted Signal Length: {len(signal)} samples (Sampling Rate: {sampling_rate} Hz, Duration: {len(signal)/sampling_rate:.1f}s)")
        print(f"[DEBUG] Signal Range: Min={np.min(signal):.3f}, Max={np.max(signal):.3f}, Mean={np.mean(signal):.3f}, Std={np.std(signal):.3f}")

        # Save CSV
        csv_path = os.path.join(output_dir, f"{base_name}_signal.csv")
        np.savetxt(csv_path, signal, delimiter=",", header="voltage_mv", comments="")
        print(f"[DEBUG] Saved Signal CSV to: {csv_path}")

        # Save Plot
        plt.figure(figsize=(14, 5))
        time_axis = np.linspace(0, len(signal) / sampling_rate, len(signal))
        plt.plot(time_axis, signal, color="#1e40af", linewidth=1.2, label="Digitized Signal")
        plt.title(f"Digitized ECG Waveform: {os.path.basename(image_path)}", fontsize=14, fontweight="bold")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Normalized Voltage (mV)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.ylim(-2.0, 2.0)
        plt.tight_layout()
        plot_path = os.path.join(output_dir, f"{base_name}_waveform.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[DEBUG] Saved Waveform Plot to: {plot_path}")

        # Step 4: Run Classifier & Print EXACT intermediate variables
        print(f"\n[DEBUG] Running compute_ecg_metrics_and_findings...")
        res = compute_ecg_metrics_and_findings(signal, sampling_rate=sampling_rate)
        m = res["metrics"]
        print(f"[DEBUG] --- INTERMEDIATE CLASSIFIER VARIABLES ---")
        print(f"[DEBUG] heart_rate_bpm:         {m['heart_rate_bpm']}")
        print(f"[DEBUG] qrs_duration_ms:        {m['qrs_width_ms']} (Raw Q-to-S inflection width)")
        print(f"[DEBUG] rr_std_dev:             {m['rr_std_dev']} s")
        print(f"[DEBUG] pr_interval_ms:         {m['pr_interval_ms']} ms")
        print(f"[DEBUG] p_wave_presence:        {m['p_wave_presence']}")
        print(f"[DEBUG] num_r_peaks:            {m['num_r_peaks']}")
        print(f"[DEBUG] num_p_peaks:            {m['num_p_peaks']}")
        print(f"[DEBUG] --- CLASSIFICATION RESULT ---")
        print(f"[DEBUG] Primary Diagnosis:      {res['primary_diagnosis']}")
        print(f"[DEBUG] Confidence Percent:     {res['confidence_percent']}%")
        print(f"[DEBUG] Severity:               {res['severity']}")
        print(f"[DEBUG] Supporting Findings:    {res['supporting_findings']}")

    except Exception as e:
        print(f"[ERROR] Failed during digitization or analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        target = sys.argv[1]
        debug_image(target)
    else:
        # Default test images
        default_images = [
            "test_flutter.png",
            "test_svt.png",
            "test_bradycardia.png",
            "test_vtach.png",
        ]
        for img in default_images:
            if os.path.isfile(img):
                debug_image(img)
            else:
                print(f"[SKIP] {img} not found.")
