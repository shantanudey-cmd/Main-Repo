"""Active-contour demo. Install dependencies with:
	python -m pip install scikit-image matplotlib numpy
"""

import matplotlib.pyplot as plt
import numpy as np
from skimage import data, img_as_float
from skimage.filters import gaussian
from skimage.segmentation import active_contour

# Load scikit-image's built-in sample image; no separate image download is needed.
image = img_as_float(data.moon())

# Initialize a closed snake around a moon blob. Coordinates are (row, column).
theta = np.linspace(0, 2 * np.pi, 400)
center_row, center_col, radius = 75, 120, 30
initial = np.column_stack(
	(center_row + radius * np.sin(theta), center_col + radius * np.cos(theta))
)

snake = active_contour(
	gaussian(image, sigma=2),
	initial,
	alpha=0.015,
	beta=10,
	gamma=0.001,
	w_line=0,
	w_edge=1,
	max_num_iter=2500,
	convergence=0.1,
)

fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(image, cmap="gray")
ax.plot(initial[:, 1], initial[:, 0], "--r", linewidth=2, label="Initial snake")
ax.plot(snake[:, 1], snake[:, 0], "-b", linewidth=2, label="Final snake")
ax.set_title("Active contour on scikit-image's moon image")
ax.axis("off")
ax.legend()
plt.tight_layout()
plt.show()
