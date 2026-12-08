"""Demonstrate image pyramids and a 2-D Haar wavelet transform."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


def make_image(size=256):
	"""Synthetic image containing smooth areas, edges, and fine texture."""
	y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
	image = 0.2 + 0.45 * np.exp(-5 * (x**2 + y**2))
	image += 0.25 * ((x > -0.65) & (x < -0.15) & (y > -0.5) & (y < 0.5))
	image += 0.15 * (np.sin(24 * x) * np.sin(24 * y) > 0.7)
	return np.clip(image, 0, 1)


def gaussian_pyramid(image, levels=5):
	pyramid = [image]
	for _ in range(levels - 1):
		pyramid.append(gaussian_filter(pyramid[-1], sigma=1)[::2, ::2])
	return pyramid


def upsample(image, shape):
	expanded = np.zeros((image.shape[0] * 2, image.shape[1] * 2))
	expanded[::2, ::2] = image
	return gaussian_filter(expanded, sigma=1)[: shape[0], : shape[1]] * 4


def haar_2d(image):
	"""Return low-low, horizontal, vertical, and diagonal Haar coefficients."""
	a, b = image[::2, ::2], image[::2, 1::2]
	c, d = image[1::2, ::2], image[1::2, 1::2]
	return ((a + b + c + d) / 2,
			(a - b + c - d) / 2,
			(a + b - c - d) / 2,
			(a - b - c + d) / 2)


image = make_image()
gaussian = gaussian_pyramid(image)
laplacian = [
	gaussian[i] - upsample(gaussian[i + 1], gaussian[i].shape)
	for i in range(len(gaussian) - 1)
]
laplacian.append(gaussian[-1])
ll, horizontal, vertical, diagonal = haar_2d(image)

fig, axes = plt.subplots(3, 5, figsize=(14, 8), constrained_layout=True)
for i, band in enumerate(gaussian):
	axes[0, i].imshow(band, cmap="gray", vmin=0, vmax=1)
	axes[0, i].set_title(f"Gaussian level {i}\n{band.shape[1]}×{band.shape[0]}")
for i, band in enumerate(laplacian):
	if i < len(laplacian) - 1:
		limit = np.max(np.abs(band)) or 1
		axes[1, i].imshow(band, cmap="gray", vmin=-limit, vmax=limit)
	else:
		axes[1, i].imshow(band, cmap="gray", vmin=0, vmax=1)
	axes[1, i].set_title(f"Laplacian level {i}")

axes[2, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[2, 0].set_title("Input image")
for ax, band, title in zip(
	axes[2, 1:], (ll, horizontal, vertical, diagonal),
	("Haar LL (coarse)", "Horizontal detail", "Vertical detail", "Diagonal detail"),
):
	limit = np.max(np.abs(band)) or 1
	ax.imshow(band, cmap="gray", vmin=-limit, vmax=limit)
	ax.set_title(title)

for ax in axes.flat:
	ax.axis("off")
fig.suptitle("Pyramids and wavelets separate coarse structure from image detail")
plt.show()
