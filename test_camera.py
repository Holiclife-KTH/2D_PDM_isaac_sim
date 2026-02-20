import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

# Base directory (directory of this script)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the depth image
depth_file = os.path.join(BASE_DIR, "test", "scene_0002_cam2.npy")
if not os.path.exists(depth_file):
    print(f"Error: File not found at {depth_file}")
    exit()

depth_image = np.load(depth_file)

print(f"Depth image shape: {depth_image.shape}")
print(f"Depth range: {depth_image.min():.4f} to {depth_image.max():.4f}")
print(f"Depth dtype: {depth_image.dtype}")

# Normalize depth to 0-255 for visualization
# Note: Added a small epsilon to prevent division by zero if min == max
depth_range = depth_image.max() - depth_image.min()
if depth_range == 0:
    depth_normalized = np.zeros_like(depth_image)
else:
    depth_normalized = (depth_image - depth_image.min()) / depth_range

depth_visual = (depth_normalized * 255).astype(np.uint8)

# Apply colormap for better visualization
depth_colored = cv2.applyColorMap(depth_visual, cv2.COLORMAP_JET)

# --- SAVE TO FILE (The most reliable method) ---
cv2.imwrite("depth_debug_colored.png", depth_colored)
print("Saved visualization to: depth_debug_colored.png")

# --- DISPLAY USING MATPLOTLIB (The Isaac-safe GUI method) ---
plt.figure(figsize=(12, 6))

# Plot Grayscale
plt.subplot(1, 2, 1)
plt.title("Depth Image (Grayscale)")
plt.imshow(depth_visual, cmap='gray')
plt.axis('off')

# Plot Colored
plt.subplot(1, 2, 2)
plt.title("Depth Image (Colored)")
# Important: OpenCV uses BGR, Matplotlib expects RGB
depth_rgb = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
plt.imshow(depth_rgb)
plt.axis('off')

print("Opening Matplotlib window...")
plt.tight_layout()
plt.show()