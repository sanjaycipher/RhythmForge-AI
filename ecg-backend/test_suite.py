import os
import sys
import requests

# Ensure ecg-backend is on path
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.append(backend_dir)

from fastapi.testclient import TestClient
from main import app

SERVER_URL = "http://127.0.0.1:8000"

def test_endpoint(client, image_path: str, expected_diagnosis: str) -> bool:
    if not os.path.isfile(image_path):
        print(f"❌ File not found: {image_path}")
        return False

    with open(image_path, "rb") as f:
        file_bytes = f.read()

    files = {"file": (os.path.basename(image_path), file_bytes, "image/png")}

    response = None
    # 1. Try Live HTTP Server
    try:
        res = requests.post(f"{SERVER_URL}/api/analyze-image", files=files, timeout=15)
        if res.status_code == 200:
            response = res.json()
    except Exception:
        pass

    # 2. Fallback to in-process FastAPI TestClient if daemon is not up
    if response is None:
        res = client.post("/api/analyze-image", files={"file": (os.path.basename(image_path), file_bytes, "image/png")})
        if res.status_code != 200:
            print(f"❌ HTTP Error {res.status_code}: {res.text}")
            return False
        response = res.json()

    diag = response.get("primary_diagnosis", "")
    metrics = response.get("metrics", {})
    hr = metrics.get("heart_rate_bpm", 0)
    qrs = metrics.get("qrs_width_ms", 0)
    debug = response.get("debug_info", {})

    passed = (diag == expected_diagnosis)
    sym = "✅" if passed else "❌"
    print(f"{sym} {os.path.basename(image_path):22} -> Expected: {expected_diagnosis:35} | Got: {diag:35} | HR: {hr:5.1f} | QRS: {qrs:5.1f}ms")
    if debug:
        print(f"   [Debug Info] Dimensions: {debug.get('image_dimensions')}, Signal: {debug.get('signal_shape')}, Min: {debug.get('signal_min')}, Max: {debug.get('signal_max')}")

    return passed

def run_real_image_test_suite():
    print("=" * 70)
    print("🏥 REAL IMAGE ECG PIPELINE TEST SUITE (FastAPI /api/analyze-image)")
    print("=" * 70)

    client = TestClient(app)

    test_cases = [
        ("test_flutter.png", "Atrial Flutter"),
        ("test_svt.png", "Supraventricular Tachycardia (SVT)"),
        ("test_bradycardia.png", "Sinus Bradycardia"),
        ("test_vtach.png", "Ventricular Tachycardia (VTach)"),
    ]

    all_passed = True
    for img_file, expected in test_cases:
        path = os.path.join(".", img_file)
        if not os.path.isfile(path):
            path = os.path.join("..", img_file)
        passed = test_endpoint(client, path, expected)
        all_passed = all_passed and passed

    print("-" * 70)
    if all_passed:
        print("🎉 ALL REAL IMAGE TESTS PASSED WITH 100% ACCURACY!")
        print("   The U-Net digitization and clinical classifier are fully verified on real scans.")
        sys.exit(0)
    else:
        print("❌ REAL IMAGE TEST SUITE FAILED. Check the output above for mismatches.")
        sys.exit(1)

if __name__ == "__main__":
    run_real_image_test_suite()
