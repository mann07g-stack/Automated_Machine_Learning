                                                              
                                      
                                                              
                                                             
                                   
                                                              

import os
import logging
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ImageSegmentationSystem:
    """
    Image Segmentation System using U-Net architecture.
    
    Features:
        - U-Net model building (from scratch & with pretrained backbone)
        - Semantic segmentation (pixel-wise classification)
        - Data augmentation for segmentation
        - Real-time segmentation from camera
        - Mask overlay visualization
    
    Applications:
        - Medical image segmentation (tumors, organs)
        - Autonomous driving (road, pedestrians, vehicles)
        - Satellite image analysis
        - Scene understanding
    """

    def __init__(
        self,
        num_classes: int = 21,
        image_size: Tuple[int, int] = (256, 256),
        backbone: str = "custom",
    ):
        self.num_classes = num_classes
        self.image_size = image_size
        self.backbone = backbone
        self.model = None
        self.history = None

        logger.info(
            f"ImageSegmentationSystem initialized | classes={num_classes} | "
            f"size={image_size} | backbone={backbone}"
        )

                                                                      
                           
                                                                      
    def build_unet(self, filters: Optional[List[int]] = None):
        """
        Build a U-Net model from scratch.
        
        Architecture:
            Encoder (contracting) → Bottleneck → Decoder (expanding)
            with skip connections between encoder and decoder.
        """
        import tensorflow as tf
        from keras import layers, Model

        if filters is None:
            filters = [64, 128, 256, 512, 1024]

        input_shape = (*self.image_size, 3)
        inputs = layers.Input(shape=input_shape)

                           
        skip_connections = []
        x = inputs

        for f in filters[:-1]:
            x = self._conv_block(x, f)
            skip_connections.append(x)
            x = layers.MaxPooling2D(pool_size=(2, 2))(x)

                              
        x = self._conv_block(x, filters[-1])

                           
        for i, f in enumerate(reversed(filters[:-1])):
            x = layers.Conv2DTranspose(f, (2, 2), strides=(2, 2), padding="same")(x)
            skip = skip_connections[-(i + 1)]
            x = layers.Concatenate()([x, skip])
            x = self._conv_block(x, f)

                          
        if self.num_classes == 1:
            outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(x)
        else:
            outputs = layers.Conv2D(self.num_classes, (1, 1), activation="softmax")(x)

        self.model = Model(inputs, outputs, name="UNet")

                 
        if self.num_classes == 1:
            self.model.compile(
                optimizer="adam",
                loss="binary_crossentropy",
                metrics=["accuracy", self._dice_coefficient],
            )
        else:
            self.model.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

        logger.info("U-Net model built")
        self.model.summary(print_fn=logger.info)
        return self.model

    def build_unet_pretrained(self):
        """Build U-Net with a pretrained encoder (MobileNetV2)."""
        import tensorflow as tf
        from keras import layers, Model

        input_shape = (*self.image_size, 3)
        inputs = layers.Input(shape=input_shape)

                            
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
        base_model.trainable = False

                                        
        layer_names = [
            "block_1_expand_relu",            
            "block_3_expand_relu",          
            "block_6_expand_relu",          
            "block_13_expand_relu",         
            "block_16_project",           
        ]

        base_outputs = [base_model.get_layer(name).output for name in layer_names]
        encoder = Model(inputs=base_model.input, outputs=base_outputs)

        skips = encoder(inputs)
        x = skips[-1]

                 
        decoder_filters = [512, 256, 128, 64]
        for i, (f, skip) in enumerate(zip(decoder_filters, reversed(skips[:-1]))):
            x = layers.Conv2DTranspose(f, (2, 2), strides=(2, 2), padding="same")(x)
            x = layers.Concatenate()([x, skip])
            x = self._conv_block(x, f)

                                              
        x = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding="same")(x)
        x = self._conv_block(x, 32)

        outputs = layers.Conv2D(self.num_classes, (1, 1), activation="softmax")(x)
        self.model = Model(inputs, outputs, name="UNet_MobileNetV2")

        self.model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        logger.info("U-Net with MobileNetV2 backbone built")
        return self.model

    @staticmethod
    def _conv_block(x, filters: int):
        """Double convolution block: Conv → BN → ReLU × 2."""
        from keras import layers

        x = layers.Conv2D(filters, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        return x

    @staticmethod
    def _dice_coefficient(y_true, y_pred, smooth=1.0):
        """Dice coefficient metric for segmentation."""
        import tensorflow as tf

        y_true_f = tf.keras.backend.flatten(tf.cast(y_true, tf.float32))
        y_pred_f = tf.keras.backend.flatten(y_pred)
        intersection = tf.reduce_sum(y_true_f * y_pred_f)
        return (2.0 * intersection + smooth) / (
            tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
        )

                                                                      
                       
                                                                      
    def load_segmentation_data(
        self,
        images_dir: str,
        masks_dir: str,
        max_samples: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load image-mask pairs for segmentation training.
        
        Args:
            images_dir: directory of input images
            masks_dir: directory of corresponding masks (same filenames)
        """
        images, masks = [], []
        img_dir = Path(images_dir)
        msk_dir = Path(masks_dir)

        for img_file in sorted(img_dir.iterdir()):
            if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue

            mask_file = msk_dir / img_file.name
            if not mask_file.exists():
                                              
                mask_file = msk_dir / (img_file.stem + ".png")
                if not mask_file.exists():
                    continue

            img = cv2.imread(str(img_file))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.image_size)
            img = img.astype(np.float32) / 255.0

            mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)

            images.append(img)
            masks.append(mask)

            if max_samples and len(images) >= max_samples:
                break

        images = np.array(images)
        masks = np.array(masks)

        logger.info(f"Segmentation data loaded | images: {images.shape} | masks: {masks.shape}")
        return images, masks

    def augment_segmentation_data(
        self, images: np.ndarray, masks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Augment image-mask pairs (same transform applied to both)."""
        aug_images, aug_masks = list(images), list(masks)

        for img, mask in zip(images, masks):
                             
            aug_images.append(cv2.flip(img, 1))
            aug_masks.append(cv2.flip(mask, 1))

                           
            aug_images.append(cv2.flip(img, 0))
            aug_masks.append(cv2.flip(mask, 0))

                      
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0)
            aug_images.append(cv2.warpAffine(img, M, (w, h)))
            aug_masks.append(
                cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
            )

        logger.info(
            f"Augmented: {len(images)} → {len(aug_images)} image-mask pairs"
        )
        return np.array(aug_images), np.array(aug_masks)

                                                                      
               
                                                                      
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 16,
        patience: int = 15,
    ) -> dict:
        """Train the segmentation model."""
        import tensorflow as tf

        if self.model is None:
            self.build_unet()

        assert self.model is not None

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5
            ),
            tf.keras.callbacks.ModelCheckpoint(
                "models/segmentation/best_unet.keras",
                monitor="val_loss", save_best_only=True
            ),
        ]

        os.makedirs("models/segmentation", exist_ok=True)

        val_data = (X_val, y_val) if X_val is not None else None

        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=val_data,
            callbacks=callbacks,
            verbose=1,                          
        )

        return self.history.history

                                                                      
                                 
                                                                      
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Predict segmentation mask for a single image."""
        if self.model is None:
            raise RuntimeError("Model not built or loaded")

        img = cv2.resize(image, self.image_size)
        if img.max() > 1.0:
            img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        pred = self.model.predict(img, verbose=0)                          

        if self.num_classes == 1:
            mask = (pred[0, :, :, 0] > 0.5).astype(np.uint8)
        else:
            mask = np.argmax(pred[0], axis=-1).astype(np.uint8)

        return mask

    def create_colored_mask(self, mask: np.ndarray) -> np.ndarray:
        """Convert class mask to colored visualization."""
                                                 
        np.random.seed(42)
        colors = np.random.randint(0, 255, size=(self.num_classes + 1, 3), dtype=np.uint8)
        colors[0] = [0, 0, 0]                      

        colored = colors[mask]
        return colored

    def overlay_mask(
        self, image: np.ndarray, mask: np.ndarray, alpha: float = 0.5
    ) -> np.ndarray:
        """Overlay segmentation mask on the original image."""
        colored_mask = self.create_colored_mask(mask)
        colored_mask = cv2.resize(colored_mask, (image.shape[1], image.shape[0]))

        overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
        return overlay

                                                                      
                             
                                                                      
    def run_realtime(self, camera_id: int = 0, display: bool = True):
        """Run real-time image segmentation from camera."""
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {camera_id}")
            return

        logger.info("Starting real-time segmentation... Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            mask = self.predict(frame)
            overlay = self.overlay_mask(frame, mask)

            if display:
                combined = np.hstack([frame, overlay])
                cv2.imshow("Segmentation (Original | Overlay)", combined)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        cv2.destroyAllWindows()

                                                                      
                 
                                                                      
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict:
        """Evaluate segmentation with IoU and Dice metrics."""
        if self.model is None:
            raise RuntimeError("Model not built")

        predictions = self.model.predict(X_test, verbose=1)                          

        if self.num_classes == 1:
            y_pred = (predictions[:, :, :, 0] > 0.5).astype(np.uint8)
        else:
            y_pred = np.argmax(predictions, axis=-1).astype(np.uint8)

                  
        ious = []
        dices = []
        for cls in range(self.num_classes):
            pred_mask = (y_pred == cls).astype(np.float32)
            true_mask = (y_test == cls).astype(np.float32)

            intersection = np.sum(pred_mask * true_mask)
            union = np.sum(pred_mask) + np.sum(true_mask) - intersection

            iou = intersection / (union + 1e-6)
            dice = (2 * intersection) / (np.sum(pred_mask) + np.sum(true_mask) + 1e-6)

            ious.append(iou)
            dices.append(dice)

        metrics = {
            "mean_iou": np.mean(ious),
            "mean_dice": np.mean(dices),
            "per_class_iou": {f"class_{i}": iou for i, iou in enumerate(ious)},
            "per_class_dice": {f"class_{i}": d for i, d in enumerate(dices)},
        }

        logger.info(f"Segmentation mIoU: {metrics['mean_iou']:.4f} | mDice: {metrics['mean_dice']:.4f}")
        return metrics

                                                                      
                  
                                                                      
    def save_model(self, path: str = "models/segmentation/unet_model.keras"):
        if self.model is None:
            raise RuntimeError("Model not built")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        logger.info(f"Segmentation model saved: {path}")

    def load_model(self, path: str = "models/segmentation/unet_model.keras"):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(
            path, custom_objects={"_dice_coefficient": self._dice_coefficient}
        )
        logger.info(f"Segmentation model loaded: {path}")
