                                                              
                                               
                                                              
                                                          
                                            
                                                              

import os
import time
import logging
from typing import Any, Dict, List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class GestureTrackingSystem:
    """
    Real-time Hand Gesture Tracking & Recognition System.
    
    Features:
        - Hand landmark detection (21 keypoints per hand)
        - Gesture classification (thumbs up, peace, fist, etc.)
        - Multi-hand tracking
        - Gesture-based control interface
        - Custom gesture training
    
    Applications:
        - Sign language interpretation
        - Gesture-based UI control
        - Augmented reality interaction
        - Robotics control
    """

                                
    GESTURE_LABELS = [
        "fist", "open_hand", "thumbs_up", "thumbs_down",
        "peace", "pointing", "ok_sign", "rock",
    ]

    def __init__(
        self,
        max_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ):
        self.max_hands = max_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.mp_hands = None
        self.hands = None
        self.mp_draw = None
        self.gesture_model = None
        self.gesture_history: List[Dict] = []

        self._init_mediapipe()

        logger.info(
            f"GestureTrackingSystem initialized | max_hands={max_hands} | "
            f"det_conf={min_detection_confidence} | track_conf={min_tracking_confidence}"
        )

                                                                      
                     
                                                                      
    def _init_mediapipe(self):
        """Initialize MediaPipe Hands solution."""
        try:
            import mediapipe as mp

            mp_any: Any = mp
            solutions = mp_any.solutions
            self.mp_hands = solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self.mp_draw = solutions.drawing_utils
            self.mp_drawing_styles = solutions.drawing_styles
            logger.info("MediaPipe Hands initialized")
        except ImportError:
            logger.error("MediaPipe not installed. Install with: pip install mediapipe")
        except Exception as exc:
            logger.error(f"MediaPipe initialization failed: {exc}")

                                                                      
                                 
                                                                      
    def detect_hands(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect hands and extract 21 landmarks per hand.
        
        Returns:
            List of dicts: {'landmarks': [(x, y, z)...], 'handedness': str}
        """
        if self.hands is None:
            return []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        hand_data = []
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                landmarks = []
                h, w = frame.shape[:2]
                for lm in hand_landmarks.landmark:
                    landmarks.append((
                        int(lm.x * w),
                        int(lm.y * h),
                        lm.z,
                    ))

                handedness = "Right"
                if results.multi_handedness:
                    handedness = results.multi_handedness[idx].classification[0].label

                hand_data.append({
                    "landmarks": landmarks,
                    "handedness": handedness,
                    "raw_landmarks": hand_landmarks,
                })

        return hand_data

    def extract_landmark_features(self, landmarks: List[Tuple]) -> np.ndarray:
        """
        Extract normalized feature vector from hand landmarks.
        Used as input for gesture classification.
        
        Returns:
            Feature vector of shape (63,) — 21 landmarks × 3 coords
        """
        features = []
                                                  
        wrist = np.array(landmarks[0][:2])
        for lm in landmarks:
            x_norm = lm[0] - wrist[0]
            y_norm = lm[1] - wrist[1]
            z = lm[2]
            features.extend([x_norm, y_norm, z])

        features = np.array(features, dtype=np.float32)

                                 
        max_val = np.max(np.abs(features)) + 1e-6
        features = features / max_val

        return features

                                                                      
                                          
                                                                      
    def classify_gesture_rules(self, landmarks: List[Tuple]) -> str:
        """
        Classify hand gesture using rule-based finger counting.
        
        Finger tip landmarks: Thumb(4), Index(8), Middle(12), Ring(16), Pinky(20)
        Finger PIP landmarks: Thumb(3), Index(6), Middle(10), Ring(14), Pinky(18)
        """
        if len(landmarks) < 21:
            return "unknown"

                                          
        fingers = []

                                                              
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        if abs(thumb_tip[0] - thumb_mcp[0]) > abs(thumb_ip[0] - thumb_mcp[0]):
            fingers.append(1)            
        else:
            fingers.append(0)

                                                                     
        tip_ids = [8, 12, 16, 20]
        pip_ids = [6, 10, 14, 18]
        for tip_id, pip_id in zip(tip_ids, pip_ids):
            if landmarks[tip_id][1] < landmarks[pip_id][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        total_fingers = sum(fingers)

                                          
        if total_fingers == 0:
            return "fist"
        elif total_fingers == 5:
            return "open_hand"
        elif fingers == [1, 0, 0, 0, 0]:
            return "thumbs_up"
        elif fingers == [0, 1, 1, 0, 0]:
            return "peace"
        elif fingers == [0, 1, 0, 0, 0]:
            return "pointing"
        elif fingers == [1, 1, 0, 0, 1]:
            return "rock"
        elif fingers[0] == 1 and fingers[1] == 1 and total_fingers == 2:
            return "ok_sign"
        else:
            return f"fingers_{total_fingers}"

                                                                      
                                        
                                                                      
    def build_gesture_classifier(self, num_classes: int = 8):
        """Build a neural network for gesture classification."""
        import tensorflow as tf
        import keras
        from keras import layers

        model = keras.Sequential([
            layers.Input(shape=(63,)),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(32, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ])

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        self.gesture_model = model
        logger.info(f"Gesture classifier built | classes={num_classes}")
        return model

    def train_gesture_classifier(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> dict:
        """Train the gesture classifier on landmark features."""
        import tensorflow as tf

        if self.gesture_model is None:
            self.build_gesture_classifier()

        assert self.gesture_model is not None

        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5),
        ]

        val_data = (X_val, y_val) if X_val is not None else None

        history = self.gesture_model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=val_data,
            callbacks=callbacks,
            verbose="auto",
        )

        return history.history

    def classify_gesture_ml(self, landmarks: List[Tuple]) -> Tuple[str, float]:
        """Classify gesture using the trained ML model."""
        if self.gesture_model is None:
            return self.classify_gesture_rules(landmarks), 1.0

        features = self.extract_landmark_features(landmarks)
        features = features.reshape(1, -1)

        prediction = self.gesture_model.predict(features, verbose="auto")
        class_id = np.argmax(prediction[0])
        confidence = float(prediction[0][class_id])

        label = (
            self.GESTURE_LABELS[class_id]
            if class_id < len(self.GESTURE_LABELS)
            else f"gesture_{class_id}"
        )

        return label, confidence

                                                                      
                    
                                                                      
    def draw_hand_landmarks(
        self, frame: np.ndarray, hand_data: List[Dict]
    ) -> np.ndarray:
        """Draw hand landmarks and connections on the frame."""
        if self.mp_draw is None or self.mp_hands is None or self.mp_drawing_styles is None:
            return frame

        for hand in hand_data:
            self.mp_draw.draw_landmarks(
                frame,
                hand["raw_landmarks"],
                self.mp_hands.HAND_CONNECTIONS,                              
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style(),
            )
        return frame

    def draw_gesture_label(
        self, frame: np.ndarray, gesture: str, position: Tuple[int, int] = (10, 60)
    ) -> np.ndarray:
        """Draw gesture label on the frame."""
        cv2.putText(
            frame, f"Gesture: {gesture}",
            position, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
        )
        return frame

                                                                      
                         
                                                                      
    def run_realtime(self, camera_id: int = 0, use_ml: bool = False, display: bool = True):
        """
        Run real-time gesture tracking from camera.
        
        Press 'q' to quit, 'r' to record gestures, 's' for screenshot.
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {camera_id}")
            return

        logger.info("Starting real-time gesture tracking... Press 'q' to quit.")
        recording = False
        recorded_data = []
        frame_count = 0
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)          
            hand_data = self.detect_hands(frame)

                            
            frame = self.draw_hand_landmarks(frame, hand_data)

                               
            for hand in hand_data:
                if use_ml:
                    gesture, confidence = self.classify_gesture_ml(hand["landmarks"])
                    label_text = f"{gesture} ({confidence:.2f}) [{hand['handedness']}]"
                else:
                    gesture = self.classify_gesture_rules(hand["landmarks"])
                    label_text = f"{gesture} [{hand['handedness']}]"

                                       
                wrist = hand["landmarks"][0]
                cv2.putText(
                    frame, label_text, (wrist[0] - 50, wrist[1] + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2
                )

                                  
                if recording:
                    features = self.extract_landmark_features(hand["landmarks"])
                    recorded_data.append({
                        "gesture": gesture,
                        "features": features.tolist(),
                        "handedness": hand["handedness"],
                    })

                self.gesture_history.append({
                    "frame": frame_count,
                    "gesture": gesture,
                    "handedness": hand["handedness"],
                })

                 
            frame_count += 1
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            status = "REC" if recording else ""
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Hands: {len(hand_data)} {status}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )

            if display:
                cv2.imshow("Gesture Tracking", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    recording = not recording
                    logger.info(f"Recording: {'ON' if recording else 'OFF'}")
                elif key == ord("s"):
                    cv2.imwrite("screenshot_gesture.png", frame)

        cap.release()
        cv2.destroyAllWindows()

                            
        if recorded_data:
            os.makedirs("data/gestures", exist_ok=True)
            df = pd.DataFrame(recorded_data)
            df.to_csv("data/gestures/recorded_gestures.csv", index=False)
            logger.info(f"Recorded {len(recorded_data)} gesture samples")

                                                                      
                            
                                                                      
    def collect_training_data(
        self,
        gesture_label: str,
        num_samples: int = 100,
        camera_id: int = 0,
    ) -> np.ndarray:
        """
        Interactively collect training data for a specific gesture.
        Shows countdown then captures samples.
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            return np.array([])

        collected = []
        logger.info(f"Collecting {num_samples} samples for gesture: {gesture_label}")
        logger.info("Press 'c' to start capturing, 'q' to quit")

        capturing = False

        while len(collected) < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            hand_data = self.detect_hands(frame)
            frame = self.draw_hand_landmarks(frame, hand_data)

            status = f"Collecting: {gesture_label} | {len(collected)}/{num_samples}"
            cv2.putText(
                frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

            if capturing and hand_data:
                features = self.extract_landmark_features(hand_data[0]["landmarks"])
                collected.append(features)

            cv2.imshow("Collect Gestures", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                capturing = True

        cap.release()
        cv2.destroyAllWindows()

        logger.info(f"Collected {len(collected)} samples for {gesture_label}")
        return np.array(collected)
