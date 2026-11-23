import os
import cv2
import numpy as np
from digitizer import get_digitizer, DigitizerResult

print("=" * 70)
print("TESTING STAGE 1: Multi-Lead Extraction, SQI Ranking & Artifact Rejection")
print("=" * 70)

digitizer = get_digitizer()

image_path = "test_flutter.png"
if not os.path.exists(image_path):
    image_path = os.path.join("..", image_path)

print(f"Loading test image: {image_path}")
img = cv2.imread(image_path)
assert img is not None, "Failed to load test image!"

# Call digitize_image
result = digitizer.digitize_image(img, image_path, target_sampling_rate=500)

# Verify return type & contract
print(f"\n1. Return Type: {type(result)} (isinstance dict: {isinstance(result, dict)})")
assert isinstance(result, dict), "Result must be a dictionary!"

expected_keys = [
    "signal",
    "raw_image_rgb",
    "unet_mask_overlay",
    "best_lead_bbox",
    "best_lead_sqi",
    "rejected_leads",
    "artifact_windows",
    "debug_info"
]

for key in expected_keys:
    assert key in result, f"Missing key in return contract: {key}"
    print(f"  [OK] key '{key}' present")

# Verify signal
signal = result["signal"]
print(f"\n2. Extracted Signal:")
print(f"  Shape: {signal.shape} (expected 5000)")
print(f"  Min: {np.min(signal):.3f} mV, Max: {np.max(signal):.3f} mV")
assert signal.shape == (5000,), f"Signal shape must be (5000,), got {signal.shape}"

# Verify image and mask overlay dimensions match original
raw_rgb = result["raw_image_rgb"]
mask_overlay = result["unet_mask_overlay"]
print(f"\n3. Spatial Dimensions:")
print(f"  Raw Image RGB Shape  : {raw_rgb.shape}")
print(f"  U-Net Mask Overlay   : {mask_overlay.shape}")
assert raw_rgb.shape[:2] == mask_overlay.shape[:2], "Mask overlay must match raw image dimensions!"

# Verify Best Lead & Rejected Leads
best_bbox = result["best_lead_bbox"]
best_sqi = result["best_lead_sqi"]
rejected = result["rejected_leads"]
print(f"\n4. Multi-Lead SQI Ranking:")
print(f"  Best Lead BBox [y1, y2, x1, x2]: {best_bbox}")
print(f"  Best Lead SQI Score            : {best_sqi}")
print(f"  Rejected Leads Count           : {len(rejected)}")
for idx, r in enumerate(rejected):
    print(f"    - Rejected Candidate #{idx+1}: BBox={r['bbox']}, SQI={r['sqi']}")

# Verify Artifact Windows
artifacts = result["artifact_windows"]
print(f"\n5. Artifact Windows Detected: {len(artifacts)}")
for idx, (start, end) in enumerate(artifacts):
    dur_sec = (end - start) / 500.0
    print(f"    - Window #{idx+1}: samples [{start}, {end}] ({dur_sec:.2f}s)")

# Verify 2-tuple unpacking backward compatibility
sig_unpack, fs_unpack = result
assert np.array_equal(sig_unpack, signal), "Tuple unpacking failed for signal!"
assert fs_unpack == 500, "Tuple unpacking failed for fs!"
print("\n6. Backward-compatibility 2-tuple unpacking: PASSED")

print("\n" + "=" * 70)
print("STAGE 1 VERIFICATION COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\n" + "-" * 70)
print("TESTING MULTI-LEAD 12-LEAD IMAGE: test_bradycardia.png")
print("-" * 70)
img_brady = cv2.imread("test_bradycardia.png")
if img_brady is not None:
    res_b = digitizer.digitize_image(img_brady, "test_bradycardia.png", 500)
    print(f"Best Lead BBox: {res_b['best_lead_bbox']}")
    print(f"Best Lead SQI : {res_b['best_lead_sqi']}")
    print(f"Rejected Leads Count: {len(res_b['rejected_leads'])}")
    for idx, r in enumerate(res_b['rejected_leads']):
        print(f"  - Lead #{idx+1}: BBox={r['bbox']}, SQI={r['sqi']}")
    print(f"Artifact Windows Count: {len(res_b['artifact_windows'])}")
