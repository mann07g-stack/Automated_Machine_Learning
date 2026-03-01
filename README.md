# Automated Machine Learning — Computer Vision

> Real-time applications in Computer Vision using Python & MATLAB with AutoML

## Project Overview

This project implements a comprehensive **Automated Machine Learning** pipeline for **Computer Vision** applications, combining Python's powerful ecosystem (TensorFlow, OpenCV, MediaPipe, scikit-learn) with MATLAB-equivalent image processing capabilities.

**Reference Lecture:** [Real-time Applications in Computer Vision using MATLAB and Python](https://www.youtube.com/live/3zbqjqDINRY) (up to 38:20 min)

---

## Objectives

1. **Real-world Applications** — Face recognition, autonomous vehicles, medical imaging, augmented reality, surveillance
2. **Hands-on Programming** — Practical implementation with real-world datasets and applications
3. **Evaluation & Performance Metrics** — Precision, Recall, Accuracy, F1-Score, mAP, IoU, Dice

---

## Project Structure

```
Automated_Machine_Learning/
│
├── main.py                          # CLI entry point (run modules)
├── dashboard.py                     # Streamlit web dashboard
├── config.yaml                      # Project configuration
├── requirements.txt                 # Python dependencies
│
├── config/
│   └── coco_classes.txt             # 80 COCO object class names
│
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config_loader.py         # YAML config & logging setup
│   │   ├── data_loader.py           # Universal data loading & augmentation
│   │   └── evaluation_metrics.py    # Full metrics suite (Acc, P, R, F1, mAP, IoU)
│   │
│   └── modules/
│       ├── __init__.py
│       ├── face_recognition_system.py   # Module 1: Face Detection & Recognition
│       ├── object_detection.py          # Module 2: Object Detection (SSD/YOLO)
│       ├── medical_imaging.py           # Module 3: Medical Image Classification
│       ├── gesture_tracking.py          # Module 4: Hand Gesture Tracking
│       ├── segmentation.py             # Module 5: Image Segmentation (U-Net)
│       ├── automl_pipeline.py          # Module 6: AutoML with Optuna
│       └── matlab_integration.py       # Module 7: MATLAB Bridge
│
├── matlab/                          # Generated MATLAB .m scripts
├── data/                            # Datasets (raw, processed, known faces)
├── models/                          # Saved model checkpoints
├── results/                         # Evaluation reports, plots, logs
└── logs/                            # Application logs
```

---

## Modules

### Module 1: Face Recognition
- **Libraries:** OpenCV, face_recognition, dlib, DeepFace
- **Features:** Haar Cascade / HOG / CNN / DNN detection, 128-D face encoding, real-time recognition, attendance logging
- **Applications:** Surveillance, access control, attendance systems

### Module 2: Object Detection
- **Libraries:** OpenCV DNN, TensorFlow, YOLO v4
- **Features:** SSD MobileNet V2, YOLOv4, NMS, real-time detection, detection logging
- **Applications:** Autonomous vehicles, traffic monitoring, retail analytics

### Module 3: Medical Imaging
- **Libraries:** TensorFlow/Keras (ResNet50, VGG16, InceptionV3, EfficientNet)
- **Features:** Transfer learning, data augmentation, Grad-CAM explainability, clinical metrics
- **Applications:** X-ray classification, skin lesion analysis, retinal disease detection

### Module 4: Gesture Tracking
- **Libraries:** MediaPipe, TensorFlow, OpenCV
- **Features:** 21-point hand landmark detection, rule-based & ML gesture classification, multi-hand tracking
- **Applications:** Sign language, AR interaction, robotics control

### Module 5: Image Segmentation
- **Libraries:** TensorFlow/Keras (U-Net), OpenCV
- **Features:** Custom & pretrained U-Net, semantic segmentation, Dice/IoU metrics, real-time overlay
- **Applications:** Medical segmentation, autonomous driving, satellite analysis

### Module 6: AutoML Pipeline
- **Libraries:** Optuna, scikit-learn, XGBoost, LightGBM, MLflow
- **Features:** Automated hyperparameter tuning (100+ trials), model selection (7 classifiers + 5 CNN), cross-validation, experiment tracking, CNN architecture search
- **Applications:** Automated model selection for any CV task

### Module 7: MATLAB Integration
- **Libraries:** scipy.io, OpenCV, MATLAB Engine API
- **Features:** .mat file I/O, edge detection (Canny/Sobel/Laplacian/Prewitt), filtering (Gaussian/Median/Bilateral), morphological operations, histogram equalization, thresholding, MATLAB script generation
- **Applications:** Rapid prototyping, comparison benchmarks

---

## Evaluation Metrics

| Metric | Module(s) |
|---|---|
| **Accuracy** | All classification modules |
| **Precision** | Face recognition, medical imaging, object detection |
| **Recall** | Face recognition, medical imaging, object detection |
| **F1-Score** | All classification modules |
| **ROC-AUC** | Medical imaging (binary) |
| **Mean Average Precision (mAP)** | Object detection |
| **Intersection over Union (IoU)** | Image segmentation |
| **Dice Coefficient** | Image segmentation |
| **Confusion Matrix** | All modules |
| **Training History Plots** | Medical imaging, segmentation, gesture |

---

## Libraries Used

| Category | Libraries |
|---|---|
| **Deep Learning** | TensorFlow, Keras |
| **Computer Vision** | OpenCV, OpenCV-contrib, MediaPipe, Pillow |
| **Data Science** | NumPy, Pandas, SciPy |
| **ML / AutoML** | scikit-learn, XGBoost, LightGBM, Optuna |
| **Face Recognition** | face_recognition, dlib, DeepFace |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Augmentation** | Albumentations, imgaug |
| **Tracking** | MLflow |
| **Web / Dashboard** | Streamlit, Flask |
| **MATLAB** | MATLAB Engine API, scipy.io |
| **Utilities** | PyYAML, tqdm, Click, joblib |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Demo
```bash
python main.py --module demo
```

### 3. Run Individual Modules
```bash
# Face Recognition (real-time camera)
python main.py --module face_recognition

# Object Detection (real-time camera)
python main.py --module object_detection

# Medical Imaging (model training)
python main.py --module medical_imaging

# Gesture Tracking (real-time camera)
python main.py --module gesture_tracking

# Image Segmentation (U-Net)
python main.py --module segmentation

# AutoML Pipeline (synthetic data demo)
python main.py --module automl

# MATLAB Integration
python main.py --module matlab
```

### 4. Launch Dashboard
```bash
streamlit run dashboard.py
```

---

## Configuration

All settings are centralized in `config.yaml`:
- Camera device & resolution
- Model parameters per module
- AutoML trial count & timeout
- Training hyperparameters
- Logging configuration
- File paths

---

## Performance Metrics Workflow

```python
from src.utils import EvaluationMetrics

evaluator = EvaluationMetrics(results_dir="results/")

# Classification metrics
metrics = evaluator.compute_all_metrics(y_true, y_pred, y_prob, class_names)

# Object detection mAP
mAP = evaluator.compute_map(predictions, ground_truths, iou_threshold=0.5)

# Visualizations
evaluator.plot_confusion_matrix(y_true, y_pred, class_names)
evaluator.plot_roc_curve(y_true, y_prob)
evaluator.plot_precision_recall_curve(y_true, y_prob)
evaluator.plot_training_history(history)
evaluator.generate_report(metrics, model_name="my_model")
```

---

## License

Academic / Educational use.
