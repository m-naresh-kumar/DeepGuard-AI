import os
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==========================================
# 1. LOAD VALIDATION SPLIT & TRAINED MODEL
# ==========================================
DATASET_DIR = "outputs/dataset"
MODEL_PATH = "outputs/deepguard_model.keras"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
VAL_SPLIT = 0.2
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

def get_val_data(dataset_dir, val_split=0.2):
    subject_files = {}
    class_map = {"real": 0, "fake": 1}

    for class_name, label in class_map.items():
        class_dir = os.path.join(dataset_dir, class_name)
        for fname in os.listdir(class_dir):
            if fname.lower().endswith(".jpg"):
                subject_id = fname[:3]
                subject_files.setdefault(subject_id, []).append((os.path.join(class_dir, fname), label))

    subjects = sorted(list(subject_files.keys()))
    random.shuffle(subjects)
    split_idx = int(len(subjects) * (1 - val_split))
    val_subjects = subjects[split_idx:]

    val_data = [item for s in val_subjects for item in subject_files[s]]
    val_paths, val_labels = zip(*val_data)
    return list(val_paths), np.array(val_labels)

val_paths, y_true = get_val_data(DATASET_DIR, VAL_SPLIT)
print(f"Evaluating on {len(val_paths)} unseen validation images...")

def process_image(file_path):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return preprocess_input(img)

val_ds = (
    tf.data.Dataset.from_tensor_slices(val_paths)
    .map(process_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
)

model = tf.keras.models.load_model(MODEL_PATH)
y_prob = model.predict(val_ds).ravel()
y_pred = (y_prob >= 0.5).astype(int)

# ==========================================
# 2. PRINT METRICS & SAVE CHARTS
# ==========================================
print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_true, y_pred, target_names=["REAL (0)", "FAKE (1)"]))

# Save Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["REAL", "FAKE"])
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(cmap="Blues", ax=ax)
plt.title("DeepGuard AI - Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.close()

# Save ROC Curve
fpr, tpr, _ = roc_curve(y_true, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="#0284c7", lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("DeepGuard AI - ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/roc_curve.png", dpi=300)
plt.close()

print(f"ROC-AUC Score: {roc_auc:.4f}")
print("Saved charts to outputs/confusion_matrix.png and outputs/roc_curve.png")