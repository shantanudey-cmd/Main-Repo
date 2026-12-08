import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Read the image and convert it to RGB for display.
image_bgr = cv2.imread('image.jpg')
if image_bgr is None:
    raise FileNotFoundError("image.jpg was not found in the current directory.")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# Extract a distinctive template from the image: the glasses region.
# This template is then searched across the full image using correlation.
template = image_rgb[34:68, 28:73]

# cv2.matchTemplate performs normalized cross-correlation (correlation-based)
# matching across the whole image. The result is a heatmap where larger values
# mean a stronger match to the template.
result = cv2.matchTemplate(image_rgb, template, cv2.TM_CCOEFF_NORMED)
_, max_value, _, max_location = cv2.minMaxLoc(result)

# Draw the detected bounding box on the original image.
height, width = template.shape[:2]
start_x, start_y = max_location
end_x, end_y = start_x + width, start_y + height
match_image = image_rgb.copy()
cv2.rectangle(match_image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 3)

# Add a small annotation for the match score.
cv2.putText(
    match_image,
    f'Correlation: {max_value:.3f}',
    (10, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2,
)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(image_rgb)
axes[0].set_title('Original image')
axes[0].axis('off')

axes[1].imshow(template)
axes[1].set_title('Template used for matching')
axes[1].axis('off')

heatmap = axes[2].imshow(result, cmap='jet')
axes[2].set_title('Correlation map')
fig.colorbar(heatmap, ax=axes[2], fraction=0.046, pad=0.04)
axes[2].axis('off')

# Also show the detection overlaid on the original image.
fig2, ax = plt.subplots(figsize=(6, 6))
ax.imshow(match_image)
ax.set_title('Template match found via correlation')
ax.axis('off')

plt.show()

print('Best template match score:', round(float(max_value), 4))
print('Top-left position of detected template:', (start_x, start_y))