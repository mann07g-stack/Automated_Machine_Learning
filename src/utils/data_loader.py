                                                              
                                     
                                                              

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional

import cv2
from PIL import Image

logger = logging.getLogger(__name__)


class DataLoader:
    """Unified data loader for all CV modules."""

    def __init__(self, data_dir: str, image_size: Tuple[int, int] = (224, 224)):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        logger.info(f"DataLoader initialized | dir={data_dir} | size={image_size}")

                             
    def load_image(self, path: str, grayscale: bool = False) -> np.ndarray:
        """Load a single image from disk."""
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        img = cv2.imread(str(path), flag)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        if not grayscale:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def resize_image(self, img: np.ndarray) -> np.ndarray:
        """Resize image to configured dimensions."""
        return cv2.resize(img, self.image_size)

    def normalize_image(self, img: np.ndarray) -> np.ndarray:
        """Normalize pixel values to [0, 1]."""
        return img.astype(np.float32) / 255.0

    def preprocess_image(self, path: str, grayscale: bool = False) -> np.ndarray:
        """Full pipeline: load → resize → normalize."""
        img = self.load_image(path, grayscale)
        img = self.resize_image(img)
        img = self.normalize_image(img)
        return img

                               
    def load_dataset_from_directory(
        self, 
        directory: Optional[str] = None, 
        grayscale: bool = False,
        shuffle: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load image dataset organized in subdirectories (one per class).
        
        Structure:
            directory/
                class_0/
                    img1.jpg
                    img2.jpg
                class_1/
                    img3.jpg
        
        Returns:
            images: np.ndarray of shape (N, H, W, C)
            labels: np.ndarray of shape (N,)
            class_names: list of class name strings
        """
        root = Path(directory) if directory else self.data_dir
        images, labels, class_names = [], [], []

        for class_idx, class_dir in enumerate(sorted(root.iterdir())):
            if not class_dir.is_dir():
                continue
            class_names.append(class_dir.name)
            for img_file in class_dir.iterdir():
                if img_file.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tiff"):
                    try:
                        img = self.preprocess_image(str(img_file), grayscale)
                        images.append(img)
                        labels.append(class_idx)
                    except Exception as e:
                        logger.warning(f"Skipping {img_file}: {e}")

        images = np.array(images)
        labels = np.array(labels)

        if shuffle:
            indices = np.random.permutation(len(images))
            images = images[indices]
            labels = labels[indices]

        logger.info(
            f"Dataset loaded | {len(images)} images | "
            f"{len(class_names)} classes: {class_names}"
        )
        return images, labels, class_names

                                      
    def open_video_capture(self, source=0) -> cv2.VideoCapture:
        """Open a video capture device or file."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        logger.info(f"Video capture opened | source={source}")
        return cap

    def read_frame(self, cap: cv2.VideoCapture) -> Optional[np.ndarray]:
        """Read a single frame from video capture."""
        ret, frame = cap.read()
        if not ret:
            return None
        return frame

                                  
    def load_csv(self, filename: str) -> pd.DataFrame:
        """Load a CSV file into a pandas DataFrame."""
        path = self.data_dir / filename
        df = pd.read_csv(path)
        logger.info(f"CSV loaded | {path} | shape={df.shape}")
        return df

                                 
    @staticmethod
    def augment_image(img: np.ndarray) -> List[np.ndarray]:
        """Apply basic augmentation: flip, rotate, brightness."""
        augmented = [img]

                         
        augmented.append(cv2.flip(img, 1))

                                
        h, w = img.shape[:2]
        for angle in [-15, 15]:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h))
            augmented.append(rotated)

                               
        for factor in [0.7, 1.3]:
            bright = np.clip(img * factor, 0, 255).astype(np.uint8)
            augmented.append(bright)

        return augmented

                                
    @staticmethod
    def split_data(
        images: np.ndarray, 
        labels: np.ndarray, 
        test_size: float = 0.2, 
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split dataset into training and testing sets."""
        from sklearn.model_selection import train_test_split
        result = train_test_split(
            images, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
        return result[0], result[1], result[2], result[3]
