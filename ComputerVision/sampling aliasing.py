import numpy as np
import matplotlib.pyplot as plt

# A high-frequency 2D image (cycles per pixel in both directions).
size = 256
sampling_step = 8
frequency = 0.42
y, x = np.mgrid[:size, :size]
image = 0.5 + 0.5 * np.cos(2 * np.pi * frequency * x) * np.cos(
	2 * np.pi * frequency * y
)

# Keep one sample every eight pixels. The sampling Nyquist limit is only
# 1/(2*sampling_step) = 0.0625 cycles/pixel, far below the image frequency.
sample_positions = np.arange(0, size, sampling_step)
samples = image[::sampling_step, ::sampling_step]

# Reconstruct between sample locations with separable linear interpolation.
pixels = np.arange(size)
along_x = np.apply_along_axis(
	lambda row: np.interp(pixels, sample_positions, row), 1, samples
)
reconstruction = np.apply_along_axis(
	lambda column: np.interp(pixels, sample_positions, column), 0, along_x
)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
axes[0].set_title(f"Original ({frequency:.2f} cycles/pixel)")
axes[1].imshow(
	samples, cmap="gray", vmin=0, vmax=1, interpolation="nearest",
	extent=(0, size, size, 0),
)
axes[1].set_title(f"Samples (every {sampling_step} pixels)")
axes[2].imshow(
	reconstruction, cmap="gray", vmin=0, vmax=1, interpolation="nearest"
)
axes[2].set_title("Linear reconstruction — aliasing")

for ax in axes:
	ax.set_xlabel("x (pixels)")
	ax.set_ylabel("y (pixels)")
fig.suptitle("Undersampling: high frequencies appear as a false low-frequency pattern")
plt.tight_layout()
plt.show()
