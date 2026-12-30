import os
import base64
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template_string
from werkzeug.utils import secure_filename
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==========================================
# 1. CONFIGURATION & MODEL LOADING
# ==========================================
app = Flask(__name__)
UPLOAD_FOLDER = "outputs/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

MODEL_PATH = "outputs/deepguard_model.keras"
IMG_SIZE = (224, 224)
PADDING_RATIO = 0.15

print("Loading DeepGuard AI model...")
model = tf.keras.models.load_model(MODEL_PATH)

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

# ==========================================
# 2. FACE EXTRACTION & PREDICTION LOGIC
# ==========================================
def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        return None, None

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    pad_w = int(w * PADDING_RATIO)
    pad_h = int(h * PADDING_RATIO)

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(frame.shape[1], x + w + pad_w)
    y2 = min(frame.shape[0], y + h + pad_h)

    face_crop = frame[y1:y2, x1:x2]
    if face_crop.size == 0:
        return None, None

    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, IMG_SIZE)
    face_array = np.expand_dims(face_resized.astype(np.float32), axis=0)

    # Encode cropped face to base64 for UI preview
    _, buffer = cv2.imencode(".jpg", cv2.resize(face_crop, (180, 180)))
    face_b64 = base64.b64encode(buffer).decode("utf-8")

    return preprocess_input(face_array), face_b64

def analyze_file(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    predictions = []
    preview_b64 = None

    if ext in [".jpg", ".jpeg", ".png", ".webp"]:
        frame = cv2.imread(filepath)
        if frame is not None:
            face_input, preview_b64 = process_frame(frame)
            if face_input is not None:
                prob = float(model.predict(face_input, verbose=0)[0][0])
                predictions.append(prob)
    else:
        cap = cv2.VideoCapture(filepath)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total_frames // 20)
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                face_input, face_b64 = process_frame(frame)
                if face_input is not None:
                    if preview_b64 is None:
                        preview_b64 = face_b64
                    prob = float(model.predict(face_input, verbose=0)[0][0])
                    predictions.append(prob)
                    if len(predictions) >= 20:
                        break
            frame_idx += 1
        cap.release()

    if not predictions:
        return {"error": "No clear human face detected in the uploaded file."}

    avg_prob_fake = float(np.mean(predictions))
    verdict = "FAKE" if avg_prob_fake >= 0.5 else "REAL"
    confidence = avg_prob_fake * 100 if verdict == "FAKE" else (1 - avg_prob_fake) * 100

    return {
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "faces_analyzed": len(predictions),
        "preview": preview_b64,
        "filename": os.path.basename(filepath)
    }

# ==========================================
# 3. WEB INTERFACE (HTML + CSS)
# ==========================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DeepGuard AI - Deepfake Detection</title>
    <style>
        body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #f8fafc; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; }
        .card { background: #1e293b; padding: 2.5rem; border-radius: 16px; box-shadow: 0 20px 40px rgba(0,0,0,0.4); width: 100%; max-width: 480px; text-align: center; }
        h1 { margin: 0 0 0.5rem; color: #38bdf8; font-size: 1.8rem; }
        p.sub { color: #94a3b8; margin-bottom: 1.8rem; font-size: 0.95rem; }
        .upload-box { border: 2px dashed #475569; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.2rem; background: #0f172a; }
        input[type="file"] { color: #cbd5e1; width: 100%; }
        button { background: #0284c7; color: white; border: none; padding: 0.85rem 1.5rem; font-size: 1rem; font-weight: 600; border-radius: 8px; cursor: pointer; width: 100%; transition: 0.2s; }
        button:hover { background: #0369a1; }
        .result { margin-top: 1.8rem; padding: 1.5rem; border-radius: 12px; background: #0f172a; }
        .badge { display: inline-block; padding: 0.4rem 1.2rem; border-radius: 999px; font-weight: bold; font-size: 1.2rem; margin-bottom: 0.8rem; }
        .REAL { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid #22c55e; }
        .FAKE { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }
        .error { color: #f87171; margin-top: 1.2rem; font-weight: 500; }
        img.face-preview { border-radius: 10px; border: 2px solid #334155; margin-top: 0.8rem; width: 130px; height: 130px; object-fit: cover; }
        .meta { color: #94a3b8; font-size: 0.9rem; margin-top: 0.5rem; }
    </style>
</head>
<body>
    <div class="card">
        <h1>DeepGuard AI</h1>
        <p class="sub">Upload an image or video to verify facial authenticity</p>
        <form method="POST" enctype="multipart/form-data">
            <div class="upload-box">
                <input type="file" name="file" accept=".jpg,.jpeg,.png,.mp4,.avi,.mov" required>
            </div>
            <button type="submit">Analyze Media</button>
        </form>

        {% if result %}
            {% if result.error %}
                <div class="error">{{ result.error }}</div>
            {% else %}
                <div class="result">
                    <div class="badge {{ result.verdict }}">{{ result.verdict }}</div>
                    <div style="font-size: 1.15rem; font-weight: 600;">Confidence: {{ result.confidence }}%</div>
                    {% if result.preview %}
                        <img class="face-preview" src="data:image/jpeg;base64,{{ result.preview }}" alt="Detected Face">
                    {% endif %}
                    <div class="meta">File: {{ result.filename }} | Faces analyzed: {{ result.faces_analyzed }}</div>
                </div>
            {% endif %}
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        uploaded = request.files.get("file")
        if uploaded and uploaded.filename:
            filename = secure_filename(uploaded.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            uploaded.save(filepath)
            result = analyze_file(filepath)
    return render_template_string(HTML_TEMPLATE, result=result)

if __name__ == "__main__":
    app.run(debug=True, port=5000)