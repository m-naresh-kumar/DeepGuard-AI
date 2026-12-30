import cv2
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==========================================
# 1. LOAD TRAINED MODEL & FACE DETECTOR
# ==========================================
MODEL_PATH = "outputs/deepguard_model.keras"
IMG_SIZE = (224, 224)
PADDING_RATIO = 0.15

print("Loading DeepGuard AI model...")
model = tf.keras.models.load_model(MODEL_PATH)

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)


def extract_and_preprocess_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        return None

    # Use largest detected face
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    pad_w = int(w * PADDING_RATIO)
    pad_h = int(h * PADDING_RATIO)

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(frame.shape[1], x + w + pad_w)
    y2 = min(frame.shape[0], y + h + pad_h)

    face_crop = frame[y1:y2, x1:x2]
    if face_crop.size == 0:
        return None

    # Convert BGR (OpenCV) to RGB (EfficientNet)
    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, IMG_SIZE)
    face_array = np.expand_dims(face_resized.astype(np.float32), axis=0)
    return preprocess_input(face_array)


def predict_image(image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image -> {image_path}")
        return

    face_input = extract_and_preprocess_face(frame)
    if face_input is None:
        print("No face detected in the image.")
        return

    prob_fake = float(model.predict(face_input, verbose=0)[0][0])
    label = "FAKE" if prob_fake >= 0.5 else "REAL"
    confidence = prob_fake * 100 if label == "FAKE" else (1 - prob_fake) * 100

    print(f"\n[IMAGE RESULT] {os.path.basename(image_path)}")
    print(f"Prediction : {label}")
    print(f"Confidence : {confidence:.2f}%")


def predict_video(video_path, max_frames=20):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video -> {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // max_frames)

    predictions = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            face_input = extract_and_preprocess_face(frame)
            if face_input is not None:
                prob_fake = float(model.predict(face_input, verbose=0)[0][0])
                predictions.append(prob_fake)
                if len(predictions) >= max_frames:
                    break

        frame_idx += 1

    cap.release()

    if not predictions:
        print("No faces detected in the video.")
        return

    avg_prob_fake = float(np.mean(predictions))
    label = "FAKE" if avg_prob_fake >= 0.5 else "REAL"
    confidence = avg_prob_fake * 100 if label == "FAKE" else (1 - avg_prob_fake) * 100

    print(f"\n[VIDEO RESULT] {os.path.basename(video_path)} (Analyzed {len(predictions)} faces)")
    print(f"Prediction : {label}")
    print(f"Confidence : {confidence:.2f}%")


# ==========================================
# 2. TEST ON SAMPLE OR DATASET FILES
# ==========================================
if __name__ == "__main__":
    import sys

    # Option 1: Pass any image or video path directly from the terminal
    if len(sys.argv) > 1:
        target_path = sys.argv[1]
        if target_path.lower().endswith((".jpg", ".jpeg", ".png")):
            predict_image(target_path)
        else:
            predict_video(target_path)
    else:
        # Option 2: Automatically test on unseen REAL and FAKE videos from D: drive
        real_dir = r"D:\FaceForensics_data\original"
        fake_dir = r"D:\FaceForensics_data\Deepfakes"

        unseen_reals = sorted([f for f in os.listdir(real_dir) if f.startswith("20") and f.endswith(".mp4")])
        unseen_fakes = sorted([f for f in os.listdir(fake_dir) if f.startswith("20") and f.endswith(".mp4")])

        if unseen_reals:
            predict_video(os.path.join(real_dir, unseen_reals[0]))
        if unseen_fakes:
            predict_video(os.path.join(fake_dir, unseen_fakes[0]))