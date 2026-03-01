                      
                                                              
                                              
                                                              
"""
Interactive web dashboard for the AutoML CV project.

Run with:
    streamlit run dashboard.py
"""

import os
import sys
import numpy as np
import cv2
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import streamlit as st
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:
    print("Install streamlit & plotly: pip install streamlit plotly")
    sys.exit(1)


                                                                  
              
                                                                  
st.set_page_config(
    page_title="AutoML Computer Vision Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🔬 Automated Machine Learning — Computer Vision")
st.markdown("Real-time applications using Python, OpenCV, TensorFlow & MATLAB")


                                                                  
          
                                                                  
st.sidebar.header("Module Selection")
module = st.sidebar.selectbox(
    "Choose a module:",
    [
        "Overview",
        "Face Recognition",
        "Object Detection",
        "Medical Imaging",
        "Gesture Tracking",
        "Image Segmentation",
        "AutoML Pipeline",
        "MATLAB Integration",
        "Evaluation Metrics",
    ],
)


                                                                  
                
                                                                  
if module == "Overview":
    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Modules", "7", "Complete")
    with col2:
        st.metric("Libraries", "20+", "Python + MATLAB")
    with col3:
        st.metric("Applications", "5", "Real-time CV")

    st.markdown("---")
    st.subheader("Architecture")
    st.markdown("""
    ```
    ┌─────────────────────────────────────────────────┐
    │           AutoML Computer Vision Pipeline        │
    ├─────────────┬──────────────┬─────────────────────┤
    │  Input      │  Processing  │  Output             │
    │  ─────      │  ──────────  │  ──────             │
    │  Camera     │  Face Recog  │  Predictions        │
    │  Images     │  Object Det  │  Bounding Boxes     │
    │  Video      │  Med Imaging │  Segmentation Maps  │
    │  Datasets   │  Gesture     │  Metrics Reports    │
    │             │  Segment     │  Visualizations     │
    ├─────────────┴──────────────┴─────────────────────┤
    │  AutoML Layer: Optuna + scikit-learn + TF/Keras  │
    ├──────────────────────────────────────────────────┤
    │  MATLAB Integration: Edge, Filter, Morphology    │
    └──────────────────────────────────────────────────┘
    ```
    """)

    st.subheader("Modules & Libraries")
    modules_data = pd.DataFrame({
        "Module": [
            "Face Recognition", "Object Detection", "Medical Imaging",
            "Gesture Tracking", "Image Segmentation", "AutoML Pipeline", "MATLAB"
        ],
        "Libraries": [
            "OpenCV, face_recognition, DeepFace, dlib",
            "OpenCV DNN, TensorFlow, YOLO",
            "TensorFlow/Keras, ResNet50, VGG16, EfficientNet",
            "MediaPipe, TensorFlow, OpenCV",
            "TensorFlow/Keras (U-Net), OpenCV",
            "Optuna, scikit-learn, XGBoost, LightGBM, MLflow",
            "scipy.io, OpenCV, MATLAB Engine API",
        ],
        "Application": [
            "Surveillance, Attendance, Access Control",
            "Autonomous Vehicles, Traffic, Retail",
            "X-ray/CT Classification, Tumor Detection",
            "Sign Language, AR, Robotics",
            "Medical, Autonomous Driving, Satellite",
            "Model Selection, Hyperparameter Tuning",
            "Prototyping, Image Processing",
        ],
    })
    st.dataframe(modules_data, use_container_width=True)


                                                                  
                        
                                                                  
elif module == "Face Recognition":
    st.header("Face Recognition System")
    st.markdown("Real-time face detection and recognition using OpenCV & dlib.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Configuration")
        model = st.selectbox("Detection Model", ["hog", "cnn", "haar", "dnn"])
        tolerance = st.slider("Recognition Tolerance", 0.3, 0.9, 0.6, 0.05)
        st.code(f"""
from src.modules import FaceRecognitionSystem

system = FaceRecognitionSystem(
    model="{model}",
    tolerance={tolerance},
)
system.encode_known_faces()
system.run_realtime(camera_id=0)
        """)

    with col2:
        st.subheader("Pipeline")
        st.markdown("""
        1. **Detection** → Locate faces in frame (Haar/HOG/DNN/CNN)
        2. **Encoding** → Generate 128-D face embeddings
        3. **Matching** → Compare with known face database
        4. **Recognition** → Identify person + confidence score
        5. **Logging** → Record attendance with timestamps
        """)

                         
    st.subheader("Sample Evaluation Metrics")
    demo_metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
        "Value": [0.95, 0.94, 0.96, 0.95],
    })
    fig = px.bar(demo_metrics, x="Metric", y="Value", color="Metric",
                 title="Face Recognition Performance")
    st.plotly_chart(fig, use_container_width=True)


                                                                  
                        
                                                                  
elif module == "Object Detection":
    st.header("Object Detection System")

    st.subheader("Supported Models")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**SSD MobileNet V2**")
        st.markdown("- Fast inference\n- 80 COCO classes\n- ~30 FPS")
    with col2:
        st.markdown("**YOLOv4**")
        st.markdown("- High accuracy\n- Real-time capable\n- Darknet backend")
    with col3:
        st.markdown("**Custom TensorFlow**")
        st.markdown("- Transfer learning\n- Fine-tunable\n- SavedModel format")

    st.code("""
from src.modules import ObjectDetectionSystem

detector = ObjectDetectionSystem(confidence_threshold=0.5)
detector.load_ssd_mobilenet()  # or load_yolo()
detector.run_realtime(camera_id=0)
    """)


                                                                  
                       
                                                                  
elif module == "Medical Imaging":
    st.header("Medical Imaging Analysis")

    backbone = st.selectbox("Backbone", ["resnet50", "vgg16", "inception_v3", "efficientnet_b0"])
    num_classes = st.number_input("Number of Classes", 2, 20, 2)
    lr = st.select_slider("Learning Rate", [1e-5, 1e-4, 1e-3, 1e-2], value=1e-4)

    st.code(f"""
from src.modules import MedicalImagingSystem

system = MedicalImagingSystem(
    backbone="{backbone}",
    num_classes={num_classes},
    learning_rate={lr},
)
system.build_model(fine_tune_layers=20)

train_gen, val_gen = system.prepare_data_generators("data/medical/")
history = system.train(train_gen, val_gen, epochs=50)

# Explainability
gradcam = system.generate_gradcam(test_image)
    """)

    st.subheader("Features")
    st.markdown("""
    - **Transfer Learning**: ResNet50, VGG16, InceptionV3, EfficientNet
    - **Data Augmentation**: Rotation, flip, zoom, brightness
    - **Grad-CAM**: Visual explainability for predictions
    - **Clinical Metrics**: Sensitivity, Specificity, ROC-AUC
    """)


                                                                  
                        
                                                                  
elif module == "Gesture Tracking":
    st.header("Hand Gesture Tracking")

    st.markdown("Real-time hand landmark detection (21 keypoints) & gesture classification.")

    col1, col2 = st.columns(2)
    with col1:
        max_hands = st.slider("Max Hands", 1, 4, 2)
        det_conf = st.slider("Detection Confidence", 0.3, 1.0, 0.7)
    with col2:
        st.markdown("**Supported Gestures:**")
        for g in ["Fist", "Open Hand", "Thumbs Up", "Peace", "Pointing", "Rock", "OK Sign"]:
            st.markdown(f"  - {g}")

    st.code(f"""
from src.modules import GestureTrackingSystem

tracker = GestureTrackingSystem(
    max_hands={max_hands},
    min_detection_confidence={det_conf},
)
tracker.run_realtime(camera_id=0, use_ml=False)
    """)


                                                                  
                          
                                                                  
elif module == "Image Segmentation":
    st.header("Image Segmentation (U-Net)")

    st.markdown("""
    Pixel-wise classification using U-Net architecture with encoder-decoder + skip connections.
    """)

    num_classes = st.number_input("Segmentation Classes", 1, 50, 21)
    img_size = st.selectbox("Image Size", [(128, 128), (256, 256), (512, 512)], index=1)

    st.code(f"""
from src.modules import ImageSegmentationSystem

seg = ImageSegmentationSystem(
    num_classes={num_classes},
    image_size={img_size},
)
seg.build_unet()

images, masks = seg.load_segmentation_data("data/images/", "data/masks/")
history = seg.train(images, masks, epochs=100)

# Real-time
seg.run_realtime(camera_id=0)
    """)


                                                                  
                       
                                                                  
elif module == "AutoML Pipeline":
    st.header("AutoML Pipeline")

    st.markdown("Automated model selection & hyperparameter optimization using Optuna.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Traditional ML Models")
        for m in ["Random Forest", "SVM", "XGBoost", "LightGBM", "Gradient Boosting", "KNN"]:
            st.markdown(f"  ✅ {m}")

    with col2:
        st.subheader("CNN Architectures")
        for m in ["MobileNetV2", "ResNet50", "VGG16", "InceptionV3", "EfficientNetB0"]:
            st.markdown(f"  ✅ {m}")

    n_trials = st.slider("Number of Trials", 10, 200, 50)
    metric = st.selectbox("Optimization Metric", ["accuracy", "f1", "precision", "recall"])

    st.code(f"""
from src.modules import AutoMLPipeline

pipeline = AutoMLPipeline(
    metric="{metric}",
    n_trials={n_trials},
)

results = pipeline.run_full_pipeline(
    X_train, y_train, X_val, y_val, X_test, y_test,
    feature_extraction="cnn",
)
    """)

                               
    results_path = "results/automl/experiment_log.csv"
    if os.path.exists(results_path):
        st.subheader("Previous Results")
        df = pd.read_csv(results_path)
        st.dataframe(df, use_container_width=True)


                                                                  
                          
                                                                  
elif module == "MATLAB Integration":
    st.header("MATLAB Integration")

    operation = st.selectbox(
        "Operation",
        ["Edge Detection", "Image Filtering", "Morphological Ops",
         "Thresholding", "Color Spaces", "Histogram Equalization"]
    )

    st.code("""
from src.modules import MatlabIntegration

matlab = MatlabIntegration()

# Edge detection (equivalent to MATLAB's edge())
edges = matlab.edge_detection(image, method="canny")

# Filtering (equivalent to imgaussfilt())
filtered = matlab.image_filter(image, "gaussian", ksize=5)

# Save to .mat (MATLAB-compatible)
matlab.save_to_mat({"image": img, "edges": edges}, "output.mat")

# Generate MATLAB reference scripts
matlab.generate_matlab_scripts()
    """)


                                                                  
                          
                                                                  
elif module == "Evaluation Metrics":
    st.header("Evaluation & Performance Metrics")

    st.markdown("""
    Comprehensive evaluation framework for all CV modules.
    """)

    st.subheader("Supported Metrics")
    metrics_data = pd.DataFrame({
        "Metric": [
            "Accuracy", "Precision", "Recall", "F1-Score",
            "ROC-AUC", "Mean Average Precision (mAP)",
            "Intersection over Union (IoU)", "Dice Coefficient",
            "Confusion Matrix", "PR Curve",
        ],
        "Used In": [
            "All modules", "All classification", "All classification",
            "All classification", "Medical Imaging",
            "Object Detection", "Segmentation", "Segmentation",
            "All modules", "Medical Imaging",
        ],
    })
    st.dataframe(metrics_data, use_container_width=True)

    st.code("""
from src.utils import EvaluationMetrics

evaluator = EvaluationMetrics(results_dir="results/")

# Full metrics
metrics = evaluator.compute_all_metrics(y_true, y_pred, y_prob)

# Object detection mAP
mAP = evaluator.compute_map(predictions, ground_truths, iou_threshold=0.5)

# Visualizations
evaluator.plot_confusion_matrix(y_true, y_pred, class_names)
evaluator.plot_roc_curve(y_true, y_prob)
evaluator.plot_precision_recall_curve(y_true, y_prob)
evaluator.plot_training_history(history)
evaluator.generate_report(metrics, model_name="my_model")
    """)


                                                                  
         
                                                                  
st.markdown("---")
st.markdown(
    "*AutoML Computer Vision Project | Python + MATLAB | "
    "TensorFlow, OpenCV, MediaPipe, scikit-learn, Optuna*"
)
