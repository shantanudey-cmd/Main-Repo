"""Demonstrate Harris corner detection on Sydney-Opera-House.jpg."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def main():
    image_path = Path(__file__).resolve().parent / "Sydney-Opera-House.jpg"
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # OpenCV Harris detection requires a single-channel float32 image.
    response = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=0.04)
    response = cv2.dilate(response, None)

    # Highlight strong corner responses in red on a copy of the input image.
    threshold = 0.01 * response.max()
    highlighted = image.copy()
    highlighted[response > threshold] = (0, 0, 255)  # BGR red

    original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    highlighted_rgb = cv2.cvtColor(highlighted, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original image")
    axes[1].imshow(highlighted_rgb)
    axes[1].set_title("Harris corners (red)")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()