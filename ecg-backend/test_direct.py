import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from digitizer import get_digitizer

# 1. Load the real image
image_path = "test_flutter.png"  # Change this to your image path
print(f"Loading image: {image_path}")
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError("Image not found!")

# 2. Run it through the U-Net
print("Running U-Net Digitizer...")
digitizer = get_digitizer()
signal, fs = digitizer.digitize_image(img, image_path, target_sampling_rate=500)

print(f"Extracted Signal Shape: {signal.shape}")
print(f"Signal Min: {np.min(signal)}, Max: {np.max(signal)}")

# 3. Plot the exact signal the U-Net extracted
plt.figure(figsize=(12, 4))
plt.plot(signal, color='black')
plt.title(f"U-Net Extracted Signal for {image_path}")
plt.xlabel("Samples (500Hz)")
plt.ylabel("Amplitude (mV)")
plt.grid(True)
plt.savefig("unet_direct_output.png")
print("Saved plot as 'unet_direct_output.png'")
