from skimage import data, feature, transform
import matplotlib.pyplot as plt

image = data.checkerboard()
edges = feature.canny(image)

lines = transform.probabilistic_hough_line(
    edges, threshold=10, line_length=20, line_gap=3
)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image, cmap="gray")
axes[0].set_title("Checkerboard image")

axes[1].imshow(image, cmap="gray")
for (x1, y1), (x2, y2) in lines:
    axes[1].plot((x1, x2), (y1, y2), color="red")
axes[1].set_title("Hough-detected boundaries")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()