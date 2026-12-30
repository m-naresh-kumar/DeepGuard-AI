import cv2
import os

# Step 1: Load the image
image_path = "sample_image.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found!")
    print("Check the image path.")
    raise SystemExit

print("Image loaded successfully!")

# Step 2: Convert image into grayscale
gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

print("Grayscale conversion completed!")

# Step 3: Load face detection model
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Face detector could not be loaded.")

# Step 4: Detect faces
faces = face_detector.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(40, 40)
)

print("Number of faces detected:", len(faces))

# Step 5: Draw rectangles around faces
for (x, y, w, h) in faces:

    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        3
    )

# Step 6: Save the output
os.makedirs("outputs", exist_ok=True)

output_path = "outputs/detected_face.jpg"

cv2.imwrite(output_path, image)

print("Face detection completed!")
print("Output saved:", output_path)