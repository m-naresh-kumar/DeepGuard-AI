import cv2
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATASET_SOURCES = {
    "real": r"D:\FaceForensics_data\original",
    "fake": r"D:\FaceForensics_data\Deepfakes"
}

OUTPUT_BASE_DIR = "outputs/dataset"
MAX_VIDEOS_PER_CLASS = 150     # Number of videos to process per class (150 real + 150 fake)
FRAMES_PER_SECOND = 1          # Extract 1 frame per second of video
TARGET_SIZE = (224, 224)       # Standard input size for CNN / MobileNetV2 / ResNet50
PADDING_RATIO = 0.15           # Add 15% margin around detected face for better context

# Load OpenCV Haar Cascade Face Detector
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Error: Could not load Haar Cascade XML file!")

# ==========================================
# 2. EXTRACT FRAMES & CROP FACES IN ONE PASS
# ==========================================
for label, source_dir in DATASET_SOURCES.items():
    save_dir = os.path.join(OUTPUT_BASE_DIR, label)
    os.makedirs(save_dir, exist_ok=True)

    if not os.path.exists(source_dir):
        print(f"Error: Folder not found -> {source_dir}")
        continue

    video_files = [
        f for f in os.listdir(source_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov"))
    ][:MAX_VIDEOS_PER_CLASS]

    print(f"\n[{label.upper()}] Processing {len(video_files)} videos from {source_dir}...")
    total_faces_saved = 0

    for idx, video_name in enumerate(video_files, start=1):
        video_path = os.path.join(source_dir, video_name)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"  Skipping unreadable video: {video_name}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, round(fps / FRAMES_PER_SECOND)) if fps > 0 else 30

        frame_idx = 0
        video_stem = os.path.splitext(video_name)[0]

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(60, 60)
                )

                # Keep the largest detected face in the frame to avoid background false positives
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])

                    # Add padding around the face
                    pad_w = int(w * PADDING_RATIO)
                    pad_h = int(h * PADDING_RATIO)
                    x1 = max(0, x - pad_w)
                    y1 = max(0, y - pad_h)
                    x2 = min(frame.shape[1], x + w + pad_w)
                    y2 = min(frame.shape[0], y + h + pad_h)

                    face_crop = frame[y1:y2, x1:x2]
                    if face_crop.size > 0:
                        resized_face = cv2.resize(face_crop, TARGET_SIZE)
                        out_name = f"{video_stem}_f{frame_idx}.jpg"
                        cv2.imwrite(os.path.join(save_dir, out_name), resized_face)
                        total_faces_saved += 1

            frame_idx += 1

        cap.release()

        if idx % 25 == 0 or idx == len(video_files):
            print(f"  Progress: {idx}/{len(video_files)} videos | Faces saved: {total_faces_saved}")

    print(f"[{label.upper()}] Finished! Total cropped faces saved: {total_faces_saved} -> {save_dir}")

print("\nAll preprocessing completed successfully!")