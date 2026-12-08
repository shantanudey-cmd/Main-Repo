import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage import data

# Standard 512 x 512 images, normalized to [0, 1].
f1 = data.camera().astype(np.float64) / 255.0
f2 = data.moon().astype(np.float64) / 255.0

# Normalized Gaussian-like convolution kernel.
kernel = np.array(
    [[1, 2, 1], [2, 4, 2], [1, 2, 1]],
    dtype=np.float64,
) / 16.0


def system(image):
    return ndimage.convolve(image, kernel, mode="wrap")


a, b = 0.6, 0.4

# Linearity: T(a*f1 + b*f2) = a*T(f1) + b*T(f2).
linearity_left = system(a * f1 + b * f2)
linearity_right = a * system(f1) + b * system(f2)

# Shift invariance: T(shift(f1)) = shift(T(f1)).
shift = (40, -25)
shifted_f1 = np.roll(f1, shift, axis=(0, 1))
shift_invariance_left = system(shifted_f1)
shift_invariance_right = np.roll(system(f1), shift, axis=(0, 1))

print("Linearity error:", np.max(np.abs(linearity_left - linearity_right)))
print(
    "Shift-invariance error:",
    np.max(np.abs(shift_invariance_left - shift_invariance_right)),
)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
images = (
    f1,
    f2,
    a * f1 + b * f2,
    linearity_left,
    linearity_right,
    shifted_f1,
    shift_invariance_left,
    shift_invariance_right,
)
titles = (
    "Input f1",
    "Input f2",
    "a*f1 + b*f2",
    "T(a*f1 + b*f2)",
    "a*T(f1) + b*T(f2)",
    "Shifted f1",
    "T(shifted f1)",
    "Shifted T(f1)",
)

for ax, image, title in zip(axes.flat, images, titles):
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()