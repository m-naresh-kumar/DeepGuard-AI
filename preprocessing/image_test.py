import cv2
import numpy as np

# Create a sample image
image = np.zeros((300, 400, 3), dtype=np.uint8)

# Add a rectangle
cv2.rectangle(
    image,
    (100, 80),
    (300, 220),
    (0, 255, 0),
    3
)

# Add text
cv2.putText(
    image,
    "DeepGuard AI",
    (105, 155),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (255, 255, 255),
    2
)

# Save image
cv2.imwrite("sample_image.jpg", image)

print("Image created successfully!")

print("Image dimensions:", image.shape)