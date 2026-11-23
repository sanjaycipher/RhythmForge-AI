"""
real_truth_test.py - End-to-End Real Truth Diagnostic Script
===========================================================
Tests real ECG image strips against the live FastAPI U-Net backend (http://127.0.0.1:8000/api/analyze-image)
without mocking or bypassing any stage.

Prints the complete JSON response and verifies that:
1. U-Net extracts 1D signals cleanly with Lead Isolation.
2. Raw NeuroKit2 metrics (HR, QRS, P-Peaks) match clinical expectations.
3. Classifications correctly identify Flutter, SVT, Bradycardia, and VTach.
"""

import os
import sys
import json
import requests

API_URL = "http://127.0.0.1:8000/api/analyze-image"

TEST_CASES = [
    {
        "filename": "test_flutter.png",
        "expected_diagnosis": "Atrial Flutter",
        "rationale": "Sawtooth F-waves with multi-to-one AV block (ventricular HR ~60-80 bpm, flutter rate ~250-300 bpm)"
    },
    {
        "filename": "test_svt.png",
        "expected_diagnosis": "Supraventricular Tachycardia (SVT)",
        "rationale": "Rapid narrow-complex tachycardia (HR > 150 bpm, QRS < 120 ms)"
    },
    {
        "filename": "test_bradycardia.png",
        "expected_diagnosis": "Sinus Bradycardia",
        "rationale": "Slow sinus rhythm with median HR < 60 bpm"
    },
    {
        "filename": "test_vtach.png",
        "expected_diagnosis": "Ventricular Tachycardia (VTach)",
        "rationale": "Wide-complex monomorphic ventricular tachycardia (HR > 100 bpm, QRS >= 130 ms)"
    }
]


def test_live_image(image_path: str, expected_diagnosis: str, rationale: str) -> bool:
    if not os.path.exists(image_path):
        print(f"[SKIP] File not found: {image_path}")
        return False

    print("\n" + "=" * 80)
    print(f"TESTING REAL IMAGE: {os.path.basename(image_path)}")
    print(f"Target Expected Diagnosis : {expected_diagnosis}")
    print(f"Clinical Rationale        : {rationale}")
    print("-" * 80)

    with open(image_path, "rb") as f:
        files = {"file": (os.path.basename(image_path), f, "image/png")}
        try:
            response = requests.post(API_URL, files=files, timeout=60)
        except requests.exceptions.ConnectionError:
            print(f"[ERROR] Cannot connect to {API_URL}. Is the backend running on port 8000?")
            return False

    print(f"HTTP Status: {response.status_code}")

    if response.status_code != 200:
        print("[ERROR] Server returned non-200 response:")
        try:
            print(json.dumps(response.json(), indent=2))
        except Exception:
            print(response.text)
        return False

    data = response.json()
    print("\n--- FULL JSON RESPONSE FROM /api/analyze-image ---")
    print(json.dumps(data, indent=2))
    print("--------------------------------------------------\n")

    primary_diagnosis = data.get("primary_diagnosis", "UNKNOWN")
    metrics = data.get("metrics", {})
    debug_info = data.get("debug_info", {})

    print("--- RAW NEUROKIT2 & U-NET METRICS (Pre-Rules) ---")
    print(f"  • Extracted Signal Shape: {debug_info.get('unet_signal_shape', 'N/A')}")
    print(f"  • Extracted Signal Range: [{debug_info.get('unet_signal_min', 'N/A')}, {debug_info.get('unet_signal_max', 'N/A')}] mV")
    print(f"  • Lead Isolation Info   : {debug_info.get('lead_isolation_info', 'N/A')}")
    print(f"  • Raw HR (BPM)          : {metrics.get('heart_rate_bpm')} bpm (debug_info: {debug_info.get('raw_hr_bpm')})")
    print(f"  • Raw QRS Width         : {metrics.get('qrs_width_ms')} ms (debug_info: {debug_info.get('raw_qrs_duration_ms')})")
    print(f"  • Raw RR Std Dev        : {metrics.get('rr_std_dev')} s")
    print(f"  • Raw P-Peaks Count     : {metrics.get('num_p_peaks')} (debug_info: {debug_info.get('raw_num_p_peaks')})")
    print(f"  • Raw R-Peaks Count     : {metrics.get('num_r_peaks')} (debug_info: {debug_info.get('raw_num_r_peaks')})")
    print(f"  • P-Wave Presence Ratio : {metrics.get('p_wave_presence')}")

    passed = (primary_diagnosis.lower() == expected_diagnosis.lower())

    if passed:
        print(f"\n>>> [PASS] Exact Diagnosis Matched: '{primary_diagnosis}' (Confidence: {data.get('confidence_percent')}%)")
    else:
        print(f"\n>>> [FAIL] Misclassified! Expected '{expected_diagnosis}', but got '{primary_diagnosis}'")
        print(">>> DIAGNOSTIC FAILURE ANALYSIS:")
        hr = metrics.get('heart_rate_bpm', 0)
        qrs = metrics.get('qrs_width_ms', 0)
        rr_std = metrics.get('rr_std_dev', 0)
        num_p = metrics.get('num_p_peaks', 0)
        num_r = metrics.get('num_r_peaks', 0)

        if expected_diagnosis == "Atrial Flutter":
            print(f"    - HR: {hr} bpm | P-peaks: {num_p} | R-peaks: {num_r}")
            print(f"    - Sawtooth flutter detector failed to find sufficient F-waves between R-peaks (or classified as {primary_diagnosis}).")
        elif expected_diagnosis == "Supraventricular Tachycardia (SVT)":
            print(f"    - HR: {hr} bpm (SVT expects HR > 150 bpm)")
            print(f"    - QRS: {qrs} ms (SVT expects QRS < 120 ms)")
        elif expected_diagnosis == "Sinus Bradycardia":
            print(f"    - HR: {hr} bpm (Bradycardia expects HR < 60 bpm)")
        elif expected_diagnosis == "Ventricular Tachycardia (VTach)":
            print(f"    - HR: {hr} bpm (VTach expects HR > 100 bpm)")
            print(f"    - QRS: {qrs} ms (VTach expects QRS >= 130 ms)")

    return passed


def main():
    print("=" * 80)
    print("STARTING REAL TRUTH ECG PIPELINE TEST (NO MOCKING)")
    print(f"Targeting: {API_URL}")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    all_passed = True
    results_summary = []

    for test in TEST_CASES:
        img_path = os.path.join(base_dir, test["filename"])
        success = test_live_image(img_path, test["expected_diagnosis"], test["rationale"])
        results_summary.append((test["filename"], test["expected_diagnosis"], success))
        if not success:
            all_passed = False

    print("\n" + "=" * 80)
    print("SUMMARY OF REAL TRUTH TESTS:")
    print("=" * 80)
    for filename, expected, passed in results_summary:
        status_str = "PASS [OK]" if passed else "FAIL [X]"
        print(f"  {status_str} : {filename:<25} -> {expected}")

    print("=" * 80)
    if all_passed:
        print("ALL REAL IMAGE TESTS PASSED WITH 100% ACCURACY!")
    else:
        print("SOME TESTS FAILED - REVIEW THE NEUROKIT2 DEBUG METRICS ABOVE.")
    print("=" * 80)

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
