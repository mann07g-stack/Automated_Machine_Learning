                                                              
                                   
                                                              
                                                           
                                                         
                                                              

import os
import logging
import pickle
import time
import importlib
from pathlib import Path
from typing import Any, List, Dict, Tuple, Optional

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FaceRecognitionSystem:
    """
    Real-time Face Recognition System.
    
    Features:
        - Face detection (Haar Cascade, DNN, HOG, CNN)
        - Face encoding & database management
        - Real-time recognition from camera/video
        - Attendance logging with timestamps
        - Performance evaluation with metrics
    
    Applications:
        - Surveillance & security
        - Attendance systems
        - Access control
    """

    DETECTION_METHODS = ("haar", "dnn", "hog", "cnn")

    def __init__(
        self,
        known_faces_dir: str = "data/known_faces/",
        model: str = "hog",
        tolerance: float = 0.6,
        encodings_file: str = "models/face_encodings.pkl",
    ):
        self.known_faces_dir = Path(known_faces_dir)
        self.model = model
        self.tolerance = tolerance
        self.encodings_file = Path(encodings_file)
        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.attendance_log: List[Dict] = []

                                             
        cv2_data = getattr(cv2, "data", None)
        if cv2_data is not None and hasattr(cv2_data, "haarcascades"):
            haar_path = cv2_data.haarcascades + "haarcascade_frontalface_default.xml"
        else:
            haar_path = "haarcascade_frontalface_default.xml"
        self.haar_cascade = cv2.CascadeClassifier(haar_path)

                                         
        self.dnn_net = None
        self._init_dnn_detector()

        logger.info(
            f"FaceRecognitionSystem initialized | model={model} | tolerance={tolerance}"
        )

                                                                      
                             
                                                                      
    def _init_dnn_detector(self):
        """Initialize OpenCV DNN face detector if model files exist."""
        prototxt = "models/deploy.prototxt"
        caffemodel = "models/res10_300x300_ssd_iter_140000.caffemodel"
        if os.path.exists(prototxt) and os.path.exists(caffemodel):
            self.dnn_net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
            logger.info("DNN face detector loaded")
        else:
            logger.info("DNN face detector model files not found — using Haar/HOG")

                                                                      
                     
                                                                      
    def detect_faces_haar(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using Haar Cascade classifier."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.haar_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
                                                                  
        locations = []
        for (x, y, w, h) in faces:
            locations.append((y, x + w, y + h, x))
        return locations

    def detect_faces_dnn(
        self, frame: np.ndarray, confidence_threshold: float = 0.5
    ) -> List[Tuple[int, int, int, int]]:
        """Detect faces using OpenCV DNN (SSD-based)."""
        if self.dnn_net is None:
            logger.warning("DNN detector not available, falling back to Haar")
            return self.detect_faces_haar(frame)

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        self.dnn_net.setInput(blob)
        detections = self.dnn_net.forward()

        locations = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                locations.append((y1, x2, y2, x1))                            
        return locations

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using the configured method."""
        try:
            fr = self._load_face_recognition_module()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            locations = fr.face_locations(rgb, model=self.model)
            return locations
        except ImportError:
            logger.warning("face_recognition library not available, using Haar")
            return self.detect_faces_haar(frame)

                                                                      
                               
                                                                      
    def encode_known_faces(self):
        """Encode all faces from the known_faces directory."""
        try:
            fr = self._load_face_recognition_module()
        except ImportError:
            logger.error("face_recognition library required for encoding")
            return

        self.known_encodings = []
        self.known_names = []

        if not self.known_faces_dir.exists():
            logger.warning(f"Known faces directory not found: {self.known_faces_dir}")
            return

        for person_dir in sorted(self.known_faces_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            name = person_dir.name
            for img_file in person_dir.iterdir():
                if img_file.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    image = fr.load_image_file(str(img_file))
                    encodings = fr.face_encodings(image)
                    if encodings:
                        self.known_encodings.append(encodings[0])
                        self.known_names.append(name)
                        logger.debug(f"Encoded face: {name} from {img_file.name}")

        logger.info(
            f"Encoded {len(self.known_encodings)} faces for "
            f"{len(set(self.known_names))} people"
        )
        self._save_encodings()

    def _save_encodings(self):
        """Save face encodings to disk."""
        self.encodings_file.parent.mkdir(parents=True, exist_ok=True)
        data = {"encodings": self.known_encodings, "names": self.known_names}
        with open(self.encodings_file, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Encodings saved to {self.encodings_file}")

    def load_encodings(self):
        """Load face encodings from disk."""
        if not self.encodings_file.exists():
            logger.warning("No encodings file found — run encode_known_faces() first")
            return
        with open(self.encodings_file, "rb") as f:
            data = pickle.load(f)
        self.known_encodings = data["encodings"]
        self.known_names = data["names"]
        logger.info(f"Loaded {len(self.known_encodings)} encodings from disk")

                                                                      
                       
                                                                      
    def recognize_faces(
        self, frame: np.ndarray
    ) -> List[Dict]:
        """
        Recognize faces in a frame.
        
        Returns:
            List of dicts: {'name', 'location', 'confidence'}
        """
        try:
            fr = self._load_face_recognition_module()
        except ImportError:
            logger.error("face_recognition library required")
            return []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                           
        face_locations = fr.face_locations(rgb, model=self.model)
        face_encodings = fr.face_encodings(rgb, face_locations)

        results = []
        for encoding, location in zip(face_encodings, face_locations):
            name = "Unknown"
            confidence = 0.0

            if self.known_encodings:
                distances = fr.face_distance(self.known_encodings, encoding)
                best_idx = np.argmin(distances)
                if distances[best_idx] <= self.tolerance:
                    name = self.known_names[best_idx]
                    confidence = 1.0 - distances[best_idx]

            results.append({
                "name": name,
                "location": location,
                "confidence": round(confidence, 4),
            })

        return results

    def recognize_with_deepface(
        self, frame: np.ndarray, db_path: Optional[str] = None
    ) -> list:
        """
        Alternative recognition using DeepFace library.
        Supports VGG-Face, Facenet, OpenFace, DeepFace, ArcFace backends.
        """
        try:
            from deepface import DeepFace
        except ImportError:
            logger.error("deepface library required")
            return []

        if db_path is None:
            db_path = str(self.known_faces_dir)

        try:
            results = DeepFace.find(
                img_path=frame,
                db_path=db_path,
                model_name="VGG-Face",
                enforce_detection=False,
            )
            return results                              
        except Exception as e:
            logger.error(f"DeepFace recognition error: {e}")
            return []

                                                                      
                         
                                                                      
    def draw_results(self, frame: np.ndarray, results: List[Dict]) -> np.ndarray:
        """Draw bounding boxes and labels on frame."""
        for r in results:
            top, right, bottom, left = r["location"]
            name = r["name"]
            conf = r["confidence"]
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            label = f"{name} ({conf:.2f})"
            cv2.putText(
                frame, label, (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
        return frame

    def run_realtime(self, camera_id: int = 0, display: bool = True):
        """
        Run real-time face recognition from camera.
        
        Press 'q' to quit, 's' to save screenshot.
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {camera_id}")
            return

        logger.info("Starting real-time face recognition... Press 'q' to quit.")
        fps_counter = 0
        fps_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.recognize_faces(frame)
            frame = self.draw_results(frame, results)

                            
            for r in results:
                if r["name"] != "Unknown":
                    self._log_attendance(r["name"], r["confidence"])

                         
            fps_counter += 1
            if time.time() - fps_time >= 1.0:
                fps = fps_counter / (time.time() - fps_time)
                fps_counter = 0
                fps_time = time.time()
                cv2.putText(
                    frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2
                )

            if display:
                cv2.imshow("Face Recognition", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    cv2.imwrite("screenshot_face.png", frame)
                    logger.info("Screenshot saved")

        cap.release()
        cv2.destroyAllWindows()
        self.save_attendance_log()

                                                                      
                         
                                                                      
    def _log_attendance(self, name: str, confidence: float):
        """Log recognized face with timestamp."""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
                                                   
        for entry in reversed(self.attendance_log):
            if entry["name"] == name:
                last_time = pd.to_datetime(entry["timestamp"])
                if (pd.to_datetime(timestamp) - last_time).seconds < 60:
                    return
                break

        self.attendance_log.append({
            "name": name,
            "confidence": confidence,
            "timestamp": timestamp,
        })

    def save_attendance_log(self, filename: str = "results/attendance_log.csv"):
        """Save attendance log to CSV."""
        if not self.attendance_log:
            logger.info("No attendance data to save")
            return

        df = pd.DataFrame(self.attendance_log)
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        df.to_csv(filename, index=False)
        logger.info(f"Attendance log saved: {filename} ({len(df)} entries)")

                                                                      
                 
                                                                      
    def _load_face_recognition_module(self) -> Any:
        return importlib.import_module("face_recognition")

    def evaluate(
        self,
        test_dir: str,
        evaluator=None,
    ) -> Dict:
        """
        Evaluate face recognition accuracy on a test set.
        
        test_dir structure:
            test_dir/
                PersonName/
                    img1.jpg
                    img2.jpg
        """
        try:
            fr = self._load_face_recognition_module()
        except ImportError:
            logger.error("face_recognition library needed for evaluation")
            return {}

        y_true, y_pred = [], []
        test_path = Path(test_dir)

        for person_dir in sorted(test_path.iterdir()):
            if not person_dir.is_dir():
                continue
            true_name = person_dir.name
            for img_file in person_dir.iterdir():
                if img_file.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    image = fr.load_image_file(str(img_file))
                    face_locs = fr.face_locations(image, model=self.model)
                    face_encs = fr.face_encodings(image, face_locs)

                    predicted_name = "Unknown"
                    if face_encs and self.known_encodings:
                        distances = fr.face_distance(self.known_encodings, face_encs[0])
                        best_idx = np.argmin(distances)
                        if distances[best_idx] <= self.tolerance:
                            predicted_name = self.known_names[best_idx]

                    y_true.append(true_name)
                    y_pred.append(predicted_name)

        if evaluator:
            all_names = sorted(set(y_true + y_pred))
            name_to_idx = {n: i for i, n in enumerate(all_names)}
            y_true_idx = np.array([name_to_idx[n] for n in y_true])
            y_pred_idx = np.array([name_to_idx[n] for n in y_pred])
            metrics = evaluator.compute_all_metrics(
                y_true_idx, y_pred_idx, class_names=all_names
            )
            evaluator.plot_confusion_matrix(
                y_true_idx, y_pred_idx, class_names=all_names,
                title="Face Recognition - Confusion Matrix",
                save_name="face_recognition_cm.png"
            )
            return metrics

                         
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        accuracy = correct / len(y_true) if y_true else 0
        logger.info(f"Face Recognition Accuracy: {accuracy:.4f}")
        return {"accuracy": accuracy, "total": len(y_true), "correct": correct}
