import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATASET_DIR = "outputs/dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
WARMUP_EPOCHS = 3
FINETUNE_EPOCHS = 12
VAL_SPLIT = 0.2
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==========================================
# 2. SUBJECT-LEVEL SPLIT (PREVENTS DATA LEAKAGE)
# ==========================================
def load_subject_grouped_paths(dataset_dir, val_split=0.2):
    subject_files = {}  # subject_id -> list of (path, label)
    class_map = {"real": 0, "fake": 1}

    for class_name, label in class_map.items():
        class_dir = os.path.join(dataset_dir, class_name)
        for fname in os.listdir(class_dir):
            if not fname.lower().endswith(".jpg"):
                continue
            # First 3 digits identify the target person in FaceForensics++ (e.g., '000' in '000_003_f30.jpg')
            subject_id = fname[:3]
            subject_files.setdefault(subject_id, []).append((os.path.join(class_dir, fname), label))

    subjects = sorted(list(subject_files.keys()))
    random.shuffle(subjects)

    split_idx = int(len(subjects) * (1 - val_split))
    train_subjects = subjects[:split_idx]
    val_subjects = subjects[split_idx:]

    train_data = [item for s in train_subjects for item in subject_files[s]]
    val_data = [item for s in val_subjects for item in subject_files[s]]

    random.shuffle(train_data)
    train_paths, train_labels = zip(*train_data)
    val_paths, val_labels = zip(*val_data)

    return list(train_paths), list(train_labels), list(val_paths), list(val_labels)

train_paths, train_labels, val_paths, val_labels = load_subject_grouped_paths(DATASET_DIR, VAL_SPLIT)
print(f"Training images: {len(train_paths)} | Validation images: {len(val_paths)}")

# ==========================================
# 3. TF.DATA PIPELINE WITH AUGMENTATION
# ==========================================
def process_image(file_path, label):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = preprocess_input(img)
    return img, label

def augment_image(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=0.1)
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    return img, label

train_ds = (
    tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    .map(process_image, num_parallel_calls=tf.data.AUTOTUNE)
    .map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    .map(process_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# ==========================================
# 4. STAGE 1: WARMUP HEAD (EFFICIENTNETB0)
# ==========================================
base_model = EfficientNetB0(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nStage 1: Warming up classifier head...")
model.fit(train_ds, validation_data=val_ds, epochs=WARMUP_EPOCHS)

# ==========================================
# 5. STAGE 2: FINE-TUNE UPPER BACKBONE LAYERS
# ==========================================
base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint("outputs/deepguard_model.keras", save_best_only=True, monitor="val_accuracy"),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy")
]

print("\nStage 2: Fine-tuning upper layers for deepfake artifact detection...")
model.fit(train_ds, validation_data=val_ds, epochs=FINETUNE_EPOCHS, callbacks=callbacks)

val_loss, val_acc = model.evaluate(val_ds)
print(f"\nBest Validation Accuracy: {val_acc * 100:.2f}%")
print("Saved best model to: outputs/deepguard_model.keras")