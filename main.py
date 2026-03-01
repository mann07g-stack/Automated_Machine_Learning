                      
                                                              
                                              
                              
                                                              
"""
Complete AutoML Computer Vision Pipeline
=========================================

This script provides a unified CLI to run all modules:
    1. Face Recognition (real-time)
    2. Object Detection (real-time)
    3. Medical Imaging (classification)
    4. Gesture Tracking (real-time)
    5. Image Segmentation (U-Net)
    6. AutoML Pipeline (hyperparameter optimization)
    7. MATLAB Integration (image processing)
    8. Full Demo (synthetic data demonstration)

Usage:
    python main.py --module face_recognition
    python main.py --module object_detection
    python main.py --module medical_imaging
    python main.py --module gesture_tracking
    python main.py --module segmentation
    python main.py --module automl
    python main.py --module matlab
    python main.py --module demo
"""

import os
import sys
import argparse
import logging
import numpy as np

                          
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config_loader import load_config, setup_directories, setup_logging
from src.utils.evaluation_metrics import EvaluationMetrics
from src.utils.data_loader import DataLoader

logger = logging.getLogger(__name__)


                                                                  
                 
                                                                  
def run_face_recognition(config: dict):
    """Run the Face Recognition module."""
    from src.modules.face_recognition_system import FaceRecognitionSystem

    fr_config = config.get("face_recognition", {})
    system = FaceRecognitionSystem(
        known_faces_dir=fr_config.get("known_faces_dir", "data/known_faces/"),
        model=fr_config.get("model", "hog"),
        tolerance=fr_config.get("tolerance", 0.6),
    )

                                            
    if os.path.exists(fr_config.get("known_faces_dir", "data/known_faces/")):
        system.encode_known_faces()
    else:
        system.load_encodings()

                   
    camera_id = config.get("camera", {}).get("device_id", 0)
    system.run_realtime(camera_id=camera_id)


def run_object_detection(config: dict):
    """Run the Object Detection module."""
    from src.modules.object_detection import ObjectDetectionSystem

    od_config = config.get("object_detection", {})
    system = ObjectDetectionSystem(
        confidence_threshold=od_config.get("confidence_threshold", 0.5),
        nms_threshold=od_config.get("nms_threshold", 0.4),
    )

                        
    system.load_ssd_mobilenet()

                   
    camera_id = config.get("camera", {}).get("device_id", 0)
    system.run_realtime(camera_id=camera_id)


def run_medical_imaging(config: dict):
    """Run the Medical Imaging module."""
    from src.modules.medical_imaging import MedicalImagingSystem

    mi_config = config.get("medical_imaging", {})
    system = MedicalImagingSystem(
        backbone=mi_config.get("model", "resnet50"),
        num_classes=mi_config.get("num_classes", 2),
        image_size=tuple(mi_config.get("image_size", [224, 224])),
        learning_rate=mi_config.get("learning_rate", 0.0001),
    )

                 
    system.build_model()

                    
    data_dir = mi_config.get("dataset", "data/medical/")
    if os.path.exists(data_dir):
        train_gen, val_gen = system.prepare_data_generators(
            data_dir, batch_size=mi_config.get("batch_size", 32)
        )
        history = system.train(
            train_gen, val_gen,
            epochs=mi_config.get("epochs", 50),
        )

                  
        evaluator = EvaluationMetrics()
        system.evaluate(val_gen, evaluator=evaluator)
    else:
        logger.warning(f"Medical imaging data not found at {data_dir}")
        logger.info("Building model architecture for demonstration...")
        if system.model is not None:
            system.model.summary()


def run_gesture_tracking(config: dict):
    """Run the Gesture Tracking module."""
    from src.modules.gesture_tracking import GestureTrackingSystem

    gt_config = config.get("gesture_tracking", {})
    system = GestureTrackingSystem(
        max_hands=gt_config.get("max_hands", 2),
        min_detection_confidence=gt_config.get("min_detection_confidence", 0.7),
        min_tracking_confidence=gt_config.get("min_tracking_confidence", 0.5),
    )

    camera_id = config.get("camera", {}).get("device_id", 0)
    system.run_realtime(camera_id=camera_id, use_ml=False)


def run_segmentation(config: dict):
    """Run the Image Segmentation module."""
    from src.modules.segmentation import ImageSegmentationSystem

    seg_config = config.get("segmentation", {})
    system = ImageSegmentationSystem(
        num_classes=seg_config.get("num_classes", 21),
        image_size=tuple(seg_config.get("image_size", [256, 256])),
    )

    system.build_unet()
    if system.model is not None:
        system.model.summary()

                                         
    model_path = "models/segmentation/unet_model.keras"
    if os.path.exists(model_path):
        system.load_model(model_path)
        camera_id = config.get("camera", {}).get("device_id", 0)
        system.run_realtime(camera_id=camera_id)
    else:
        logger.info("No trained segmentation model found. Train first with data.")


def run_automl(config: dict):
    """Run the AutoML Pipeline with a synthetic demonstration."""
    from src.modules.automl_pipeline import AutoMLPipeline
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    logger.info("Running AutoML demonstration with synthetic data...")

                                
    X, y = make_classification(
        n_samples=1000, n_features=50, n_informative=20,
        n_classes=5, n_clusters_per_class=1, random_state=42
    )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

                
    automl_config = config.get("automl", {})
    pipeline = AutoMLPipeline(
        metric=automl_config.get("metric", "accuracy"),
        n_trials=min(automl_config.get("n_trials", 100), 50),                
        timeout=automl_config.get("timeout", 300),
    )

    evaluator = EvaluationMetrics()

    results = pipeline.run_full_pipeline(
        X_train, y_train, X_val, y_val, X_test, y_test,
        feature_extraction="flatten",
        evaluator=evaluator,
    )

    print("\n" + "=" * 60)
    print("  AutoML RESULTS")
    print("=" * 60)
    print(f"  Best Model:    {results['best_model']}")
    print(f"  Best Score:    {results['best_score']:.4f}")
    print(f"  Test Accuracy: {results['test_metrics']['accuracy']:.4f}")
    print(f"  CV Score:      {results['cv_results']['mean_score']:.4f} "
          f"(± {results['cv_results']['std_score']:.4f})")
    print(f"  Total Time:    {results['elapsed_time']:.1f}s")
    print("=" * 60)


def run_matlab_integration(config: dict):
    """Run MATLAB Integration demonstration."""
    from src.modules.matlab_integration import MatlabIntegration
    import cv2

    matlab = MatlabIntegration()

                                       
    matlab.generate_matlab_scripts()

                         
    logger.info("Demonstrating MATLAB-equivalent image processing...")
    
                                 
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (250, 250), (255, 255, 255), 2)
    cv2.circle(img, (150, 150), 80, (200, 200, 200), -1)
    cv2.line(img, (50, 50), (250, 250), (150, 150, 150), 2)

                            
    edges = None
    for method in ["canny", "sobel", "laplacian", "prewitt"]:
        edges = matlab.edge_detection(img, method)
        logger.info(f"Edge detection ({method}): shape={edges.shape}")

             
    for f_type in ["gaussian", "median", "bilateral", "average"]:
        filtered = matlab.image_filter(img, f_type)
        logger.info(f"Filter ({f_type}): shape={filtered.shape}")

                              
    gray = matlab.rgb2gray(img)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    for op in ["dilate", "erode", "open", "close", "gradient"]:
        result = matlab.morphological_operation(binary, op)
        logger.info(f"Morphology ({op}): shape={result.shape}")

                    
    data = {"image": img, "edges": edges, "label": "demo"}
    os.makedirs("data", exist_ok=True)
    matlab.save_to_mat(data, "data/demo_data.mat")
    loaded = matlab.load_from_mat("data/demo_data.mat")
    logger.info(f"MAT file round-trip: keys={list(loaded.keys())}")

    logger.info("MATLAB integration demo complete! Check matlab/ for generated scripts.")


def run_full_demo(config: dict):
    """
    Run a complete demonstration with synthetic data.
    Showcases all modules without requiring external datasets.
    """
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    print("\n" + "=" * 70)
    print("  AUTOMATED MACHINE LEARNING - COMPUTER VISION")
    print("  Complete Project Demonstration")
    print("=" * 70)

    evaluator = EvaluationMetrics()

                                     
    print("\n[1/5] MATLAB-Style Image Processing...")
    run_matlab_integration(config)

                                  
    print("\n[2/5] AutoML Pipeline (Synthetic Data)...")
    run_automl(config)

                                                     
    print("\n[3/5] Medical Imaging - Model Architecture...")
    from src.modules.medical_imaging import MedicalImagingSystem
    med = MedicalImagingSystem(backbone="resnet50", num_classes=2)
    med.build_model()
    if med.model is not None:
        print(f"    Medical Imaging model built: {med.backbone} | params: {med.model.count_params():,}")

                                                  
    print("\n[4/5] Image Segmentation - U-Net Architecture...")
    from src.modules.segmentation import ImageSegmentationSystem
    seg = ImageSegmentationSystem(num_classes=21, image_size=(256, 256))
    seg.build_unet()
    if seg.model is not None:
        print(f"    U-Net model built | params: {seg.model.count_params():,}")

                                                  
    print("\n[5/5] Gesture Tracking - Classifier Architecture...")
    from src.modules.gesture_tracking import GestureTrackingSystem
    gesture = GestureTrackingSystem()
    gesture.build_gesture_classifier(num_classes=8)
    if gesture.gesture_model is not None:
        print(f"    Gesture classifier built | params: {gesture.gesture_model.count_params():,}")

    print("\n" + "=" * 70)
    print("  DEMO COMPLETE")
    print("  Check 'results/', 'matlab/', and 'models/' for outputs.")
    print("=" * 70 + "\n")


                                                                  
      
                                                                  
def main():
    parser = argparse.ArgumentParser(
        description="AutoML Computer Vision - Unified Application",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modules:
  face_recognition   Real-time face detection & recognition
  object_detection   Real-time object detection (SSD/YOLO)
  medical_imaging    Medical image classification (ResNet50/VGG16)
  gesture_tracking   Hand gesture tracking (MediaPipe)
  segmentation       Image segmentation (U-Net)
  automl             AutoML hyperparameter optimization
  matlab             MATLAB integration & image processing
  demo               Full demonstration (all modules)
        """
    )

    parser.add_argument(
        "--module", "-m",
        type=str,
        default="demo",
        choices=[
            "face_recognition", "object_detection", "medical_imaging",
            "gesture_tracking", "segmentation", "automl", "matlab", "demo"
        ],
        help="Module to run (default: demo)"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )

    args = parser.parse_args()

                        
    config = load_config(args.config)
    setup_logging(config)
    setup_directories(config)

    logger.info(f"Starting module: {args.module}")

                     
    module_map = {
        "face_recognition": run_face_recognition,
        "object_detection": run_object_detection,
        "medical_imaging": run_medical_imaging,
        "gesture_tracking": run_gesture_tracking,
        "segmentation": run_segmentation,
        "automl": run_automl,
        "matlab": run_matlab_integration,
        "demo": run_full_demo,
    }

    try:
        module_map[args.module](config)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
