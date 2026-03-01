                                                              
                                      
                                                              
                                                            
                                             
                                                              

import os
import time
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ObjectDetectionSystem:
    """
    Real-time Object Detection System.
    
    Supports:
        - SSD MobileNet V2 (TensorFlow)
        - YOLOv4 / YOLOv4-tiny (Darknet/OpenCV)
        - Custom TensorFlow/Keras models
    
    Applications:
        - Autonomous vehicles
        - Surveillance & security
        - Traffic monitoring
        - Retail analytics
    """

    COCO_CLASSES = [
        "background", "person", "bicycle", "car", "motorcycle", "airplane",
        "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
        "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    def __init__(
        self,
        model_type: str = "ssd",
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ):
        self.model_type = model_type
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.net = None
        self.colors = np.random.uniform(0, 255, size=(len(self.COCO_CLASSES), 3))

        logger.info(
            f"ObjectDetectionSystem initialized | model={model_type} | "
            f"conf={confidence_threshold} | nms={nms_threshold}"
        )

                                                                      
                    
                                                                      
    def load_ssd_mobilenet(
        self,
        config_path: str = "models/ssd_mobilenet_v2.pbtxt",
        weights_path: str = "models/frozen_inference_graph.pb",
    ):
        """Load SSD MobileNet V2 model (TensorFlow frozen graph)."""
        if os.path.exists(config_path) and os.path.exists(weights_path):
            self.net = cv2.dnn.readNetFromTensorflow(weights_path, config_path)
            self.model_type = "ssd"
            logger.info("SSD MobileNet V2 loaded successfully")
        else:
            logger.warning("SSD model files not found. Using OpenCV built-in DNN.")
            self._load_default_detector()

    def load_yolo(
        self,
        config_path: str = "models/yolov4.cfg",
        weights_path: str = "models/yolov4.weights",
        classes_file: str = "config/coco_classes.txt",
    ):
        """Load YOLO v4 model."""
        if os.path.exists(config_path) and os.path.exists(weights_path):
            self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.model_type = "yolo"
            logger.info("YOLO v4 loaded successfully")

            if os.path.exists(classes_file):
                with open(classes_file, "r") as f:
                    self.COCO_CLASSES = [line.strip() for line in f.readlines()]
        else:
            logger.warning("YOLO model files not found")
            self._load_default_detector()

    def load_tensorflow_model(self, saved_model_dir: str = "models/object_detection/"):
        """Load a TensorFlow SavedModel for object detection."""
        try:
            import tensorflow as tf

            self.tf_model = tf.saved_model.load(saved_model_dir)
            self.tf_detect_fn = self.tf_model.signatures["serving_default"]
            self.model_type = "tensorflow"
            logger.info(f"TensorFlow model loaded from {saved_model_dir}")
        except Exception as e:
            logger.error(f"Failed to load TensorFlow model: {e}")

    def _load_default_detector(self):
        """Provide a demonstration mode with OpenCV Haar cascades."""
        logger.info("Running in demo mode (no pre-trained model loaded)")
        self.model_type = "demo"

                                                                      
                        
                                                                      
    def detect_ssd(self, frame: np.ndarray) -> List[Dict]:
        """Run SSD MobileNet detection on a frame."""
        if self.net is None:
            return []
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, size=(300, 300), swapRB=True, crop=False
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        results = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence < self.confidence_threshold:
                continue

            class_id = int(detections[0, 0, i, 1])
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")

            label = (
                self.COCO_CLASSES[class_id]
                if class_id < len(self.COCO_CLASSES)
                else f"class_{class_id}"
            )
            results.append({
                "class_id": class_id,
                "label": label,
                "confidence": float(confidence),
                "bbox": (x1, y1, x2, y2),
            })

        return results

    def detect_yolo(self, frame: np.ndarray) -> List[Dict]:
        """Run YOLO detection on a frame."""
        if self.net is None:
            return []
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, (416, 416), swapRB=True, crop=False
        )
        self.net.setInput(blob)

        layer_names = self.net.getLayerNames()
        unconnected = self.net.getUnconnectedOutLayers()
        out_layers = [
            layer_names[i - 1] for i in (unconnected.flatten() if hasattr(unconnected, 'flatten') else unconnected)                            
        ]
        outputs = self.net.forward(out_layers)                          

        boxes, confidences, class_ids = [], [], []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence < self.confidence_threshold:
                    continue

                center_x = int(detection[0] * w)
                center_y = int(detection[1] * h)
                bw = int(detection[2] * w)
                bh = int(detection[3] * h)
                x = center_x - bw // 2
                y = center_y - bh // 2

                boxes.append([x, y, bw, bh])
                confidences.append(float(confidence))
                class_ids.append(class_id)

                                 
        indices = cv2.dnn.NMSBoxes(
            boxes, confidences, self.confidence_threshold, self.nms_threshold
        )

        results = []
        if len(indices) > 0:
            idx_list = indices.flatten() if hasattr(indices, 'flatten') else indices                            
            for i in idx_list:
                x, y, bw, bh = boxes[i]
                label = (
                    self.COCO_CLASSES[class_ids[i]]
                    if class_ids[i] < len(self.COCO_CLASSES)
                    else f"class_{class_ids[i]}"
                )
                results.append({
                    "class_id": class_ids[i],
                    "label": label,
                    "confidence": confidences[i],
                    "bbox": (x, y, x + bw, y + bh),
                })

        return results

    def detect_tensorflow(self, frame: np.ndarray) -> List[Dict]:
        """Run TensorFlow SavedModel detection."""
        import tensorflow as tf

        input_tensor = tf.convert_to_tensor(frame[np.newaxis, ...], dtype=tf.uint8)
        detections = self.tf_detect_fn(input_tensor)

        h, w = frame.shape[:2]
        results = []
        num = int(detections["num_detections"].numpy()[0])

        for i in range(num):
            score = detections["detection_scores"].numpy()[0][i]
            if score < self.confidence_threshold:
                continue

            class_id = int(detections["detection_classes"].numpy()[0][i])
            box = detections["detection_boxes"].numpy()[0][i]                    
            y1, x1, y2, x2 = box
            bbox = (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))

            label = (
                self.COCO_CLASSES[class_id]
                if class_id < len(self.COCO_CLASSES)
                else f"class_{class_id}"
            )
            results.append({
                "class_id": class_id,
                "label": label,
                "confidence": float(score),
                "bbox": bbox,
            })

        return results

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Detect objects using the loaded model."""
        if self.model_type == "ssd" and self.net is not None:
            return self.detect_ssd(frame)
        elif self.model_type == "yolo" and self.net is not None:
            return self.detect_yolo(frame)
        elif self.model_type == "tensorflow":
            return self.detect_tensorflow(frame)
        else:
            logger.warning("No model loaded — returning empty detections")
            return []

                                                                      
                    
                                                                      
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw bounding boxes and labels on the frame."""
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            class_id = det["class_id"]
            color = tuple(map(int, self.colors[class_id % len(self.colors)]))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det['label']}: {det['confidence']:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                frame,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1,
            )
            cv2.putText(
                frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )

        return frame

                                                                      
                         
                                                                      
    def run_realtime(self, camera_id: int = 0, display: bool = True):
        """
        Run real-time object detection from camera.
        
        Press 'q' to quit.
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {camera_id}")
            return

        logger.info("Starting real-time object detection... Press 'q' to quit.")
        frame_count = 0
        start_time = time.time()
        detection_log = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detections = self.detect(frame)
            frame = self.draw_detections(frame, detections)

                         
            frame_count += 1
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(
                frame, f"FPS: {fps:.1f} | Objects: {len(detections)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )

                            
            for det in detections:
                detection_log.append({
                    "frame": frame_count,
                    "label": det["label"],
                    "confidence": det["confidence"],
                    "bbox": det["bbox"],
                })

            if display:
                cv2.imshow("Object Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        cv2.destroyAllWindows()

                            
        if detection_log:
            df = pd.DataFrame(detection_log)
            os.makedirs("results", exist_ok=True)
            df.to_csv("results/detection_log.csv", index=False)
            logger.info(f"Detection log saved: {len(df)} entries")

                                                                      
                 
                                                                      
    def evaluate_on_dataset(
        self,
        images_dir: str,
        annotations_file: str,
        evaluator=None,
    ) -> Dict:
        """
        Evaluate object detection on a labeled dataset.
        
        Args:
            images_dir: directory of test images
            annotations_file: CSV with columns [filename, class, x1, y1, x2, y2]
            evaluator: EvaluationMetrics instance for mAP computation
        
        Returns:
            metrics dict including mAP
        """
        annotations = pd.read_csv(annotations_file)
        predictions_list = []
        ground_truths_list = []

        for filename in annotations["filename"].unique():
            img_path = os.path.join(images_dir, filename)
            frame = cv2.imread(img_path)
            if frame is None:
                continue

                           
            dets = self.detect(frame)
            pred_boxes = [d["bbox"] for d in dets]
            pred_scores = [d["confidence"] for d in dets]
            pred_labels = [d["class_id"] for d in dets]

            predictions_list.append({
                "boxes": pred_boxes,
                "scores": pred_scores,
                "labels": pred_labels,
            })

                          
            gt_rows = annotations[annotations["filename"] == filename]
            gt_boxes = gt_rows[["x1", "y1", "x2", "y2"]].values.tolist()
            gt_labels = gt_rows["class"].values.tolist()

            ground_truths_list.append({
                "boxes": gt_boxes,
                "labels": gt_labels,
            })

        if evaluator:
            mAP = evaluator.compute_map(predictions_list, ground_truths_list)
            return {"mAP@0.5": mAP, "num_images": len(predictions_list)}

        return {"num_images": len(predictions_list)}

                                                                      
                                         
                                                                      
    @staticmethod
    def build_custom_detector(
        num_classes: int,
        input_shape: Tuple[int, int, int] = (300, 300, 3),
    ):
        """
        Build a simple CNN-based object classifier using TensorFlow/Keras.
        (For quick custom training — not a full detection architecture.)
        """
        import tensorflow as tf
        import keras
        from keras import layers

        base_model = keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
        base_model.trainable = False

        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        logger.info(f"Custom detector built | classes={num_classes}")
        model.summary(print_fn=logger.info)
        return model
