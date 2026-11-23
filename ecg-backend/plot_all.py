import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from digitizer import get_digitizer

digitizer = get_digitizer()
images = ["test_flutter.png", "test_svt.png", "test_bradycardia.png", "test_vtach.png"]

for img_name in images:
    if not os.path.exists(img_name):
        print(f"File not found: {img_name}")
        continue
    img = cv2.imread(img_name)
    signal, fs = digitizer.digitize_image(img, img_name, target_sampling_rate=500)
    
    plt.figure(figsize=(12, 3))
    plt.plot(signal, color='black', lw=1.2)
    plt.title(f"U-Net Extracted Signal: {img_name} (Shape: {signal.shape}, Range: [{np.min(signal):.2f}, {np.max(signal):.2f}] mV)")
    plt.xlabel("Samples (500Hz)")
    plt.ylabel("Amplitude (mV)")
    plt.grid(True)
    out_name = f"unet_direct_{img_name}"
    plt.savefig(out_name, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Generated {out_name}: shape={signal.shape}, min={np.min(signal):.3f}, max={np.max(signal):.3f}")
