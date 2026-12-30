import cv2
import os

# Step 1: Input and output folders

input_folder = "outputs/extracted_frames"
output_folder = "outputs/processed_faces"

os.makedirs(output_folder, exist_ok=True)

# Step 2: Load face detection model

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Could not load face detector")

# Step 3: Read extracted frames

if not os.path.isdir(input_folder):
    raise FileNotFoundError(
        "Extracted frames folder not found. "
        "Run video_extraction.py first."
    )

image_files = [
    name for name in os.listdir(input_folder)
    if name.lower().endswith((".jpg", ".jpeg", ".png"))
]

processed_count = 0

# Step 4: Process every frame

for filename in image_files:

    image_path = os.path.join(input_folder, filename)

    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", filename)
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    # Step 5: Crop and resize faces
    for face_index, (x, y, w, h) in enumerate(faces):

        # Add a small margin around face
        margin = int(0.15 * max(w, h))

        x1 = max(0, x - margin)
        y1 = max(0, y - margin)

        x2 = min(image.shape[1], x + w + margin)
        y2 = min(image.shape[0], y + h + margin)

        face = image[y1:y2, x1:x2]

        if face.size == 0:
            continue

        # Resize to 224 x 224
        resized_face = cv2.resize(
            face,
            (224, 224)
        )

        # Save processed face
        output_name = (
            f"{os.path.splitext(filename)[0]}"
            f"_face_{face_index}.jpg"
        )

        output_path = os.path.join(
            output_folder,
            output_name
        )

        cv2.imwrite(output_path, resized_face)

        processed_count += 1

print("--------------------------------")
print("Face preprocessing completed!")
print("Total input frames:", len(image_files))
print("Processed faces:", processed_count)
print("Output folder:", output_folder)