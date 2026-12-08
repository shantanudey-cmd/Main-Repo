"""Demonstrate adaptive non-maximal suppression (ANMS) on the Sydney Opera House.

Dependencies: opencv-python, numpy, matplotlib, requests
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def adaptive_non_maximal_suppression(points, responses, count=250, strength_ratio=0.9):
    if len(points) == 0:
        return np.empty(0, dtype=int)

    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    stronger = responses[None, :] > strength_ratio * responses[:, None]
    np.fill_diagonal(stronger, False)

    distances[~stronger] = np.inf
    radii = distances.min(axis=1)
    return np.argsort(radii)[::-1][:count]


image = cv2.imread("Sydney-Opera-House.jpg", cv2.IMREAD_GRAYSCALE)
if image is None:
    raise FileNotFoundError("Could not read Sydney-Opera-House.jpg")

corners = cv2.goodFeaturesToTrack(
    image, maxCorners=1200, qualityLevel=0.01, minDistance=4, blockSize=3
)
if corners is None:
    raise RuntimeError("No corners detected in the image.")

points = corners.reshape(-1, 2)
response_map = cv2.cornerMinEigenVal(image, blockSize=3)
xy = np.rint(points).astype(int)
responses = response_map[xy[:, 1], xy[:, 0]]

selected = adaptive_non_maximal_suppression(points, responses)

fig, axes = plt.subplots(1, 2, figsize=(15, 7))
for ax in axes:
    ax.imshow(image, cmap="gray")
    ax.axis("off")

axes[0].scatter(points[:, 0], points[:, 1], s=9, c="deepskyblue")
axes[0].set_title(f"Detected corners ({len(points)})")

axes[1].scatter(points[selected, 0], points[selected, 1], s=18, c="red")
axes[1].set_title(f"ANMS-selected corners ({len(selected)})")

plt.tight_layout()
plt.show()