# DeepGuard AI — Deepfake Detection System

An end-to-end computer vision and deep learning web application that detects facial manipulation (Deepfakes) in images and videos using **EfficientNetB0** transfer learning trained on the **FaceForensics++ (C23)** dataset.

## Key Features
- **Automated Preprocessing Pipeline:** Extracts frames from `.mp4` videos, detects faces via OpenCV Haar Cascades with contextual padding, and normalizes crops to `224×224`.
- **Subject-Grouped Train/Validation Split:** Prevents data leakage by grouping real and manipulated pairs by source subject ID.
- **Two-Stage Transfer Learning:** Warmup training followed by fine-tuning the upper 40 layers of **EfficientNetB0**.
- **Interactive Flask Web App:** Upload any image or video through a browser UI to view the **REAL / FAKE** verdict, confidence percentage, and cropped face preview.

## Model Performance (1,120 Unseen Validation Images)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **REAL (0)** | 0.84 | 0.83 | 0.84 | 560 |
| **FAKE (1)** | 0.83 | 0.84 | 0.84 | 560 |
| **Overall / Weighted Avg** | **0.84** | **0.84** | **0.84** | **1,120** |

- **Validation Accuracy:** `83.66%`
- **ROC-AUC Score:** `0.8929`

## Evaluation Visualizations

| Confusion Matrix | ROC Curve |
| :---: | :---: |
| ![Confusion Matrix](outputs/confusion_matrix.png) | ![ROC Curve](outputs/roc_curve.png) |

## How to Run Locally
1. **Activate Virtual Environment:**
   ```powershell
   .\DeepGuard_AI\venv\Scripts\Activate.ps1
   ```
2. **Launch the Web Dashboard:**
   ```powershell
   python DeepGuard_AI/app.py
   ```
3. Open **`http://127.0.0.1:5000`** in your browser and upload an image or video.
4.
