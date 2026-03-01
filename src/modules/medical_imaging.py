                                                              
                                    
                                                              
                                                             
                                                  
                                                              

import os
import logging
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MedicalImagingSystem:
    """
    Medical Imaging Analysis System.
    
    Features:
        - Image classification (normal vs. abnormal)
        - Transfer learning (ResNet50, VGG16, InceptionV3, EfficientNet)
        - Data augmentation for medical images
        - Grad-CAM visualization for explainability
        - Comprehensive evaluation with clinical metrics
    
    Applications:
        - X-ray classification (pneumonia detection)
        - Skin lesion classification
        - Retinal disease detection
        - Tumor segmentation
    """

    SUPPORTED_BACKBONES = ("resnet50", "vgg16", "inception_v3", "efficientnet_b0")

    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = 2,
        image_size: Tuple[int, int] = (224, 224),
        learning_rate: float = 1e-4,
    ):
        self.backbone = backbone
        self.num_classes = num_classes
        self.image_size = image_size
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
        self.class_names = None

        logger.info(
            f"MedicalImagingSystem initialized | backbone={backbone} | "
            f"classes={num_classes} | size={image_size}"
        )

                                                                      
                     
                                                                      
    def build_model(self, fine_tune_layers: int = 0):
        """
        Build a transfer learning model for medical image classification.
        
        Args:
            fine_tune_layers: number of layers to unfreeze for fine-tuning (0 = frozen)
        """
        import tensorflow as tf
        import keras
        from keras import layers

        input_shape = (*self.image_size, 3)

                         
        backbone_map = {
            "resnet50": keras.applications.ResNet50,
            "vgg16": keras.applications.VGG16,
            "inception_v3": keras.applications.InceptionV3,
            "efficientnet_b0": keras.applications.EfficientNetB0,
        }

        if self.backbone not in backbone_map:
            raise ValueError(f"Unsupported backbone: {self.backbone}")

        base_model = backbone_map[self.backbone](
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )

                           
        base_model.trainable = False

                                           
        if fine_tune_layers > 0:
            base_model.trainable = True
            for layer in base_model.layers[:-fine_tune_layers]:
                layer.trainable = False

                               
        inputs = keras.Input(shape=input_shape)
        x = keras.applications.resnet50.preprocess_input(inputs)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(512, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.3)(x)

        if self.num_classes == 2:
            outputs = layers.Dense(1, activation="sigmoid")(x)
            loss = "binary_crossentropy"
        else:
            outputs = layers.Dense(self.num_classes, activation="softmax")(x)
            loss = "sparse_categorical_crossentropy"

        self.model = keras.Model(inputs, outputs)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss=loss,
            metrics=["accuracy", keras.metrics.AUC(name="auc")],
        )

        logger.info(f"Model built: {self.backbone} → {self.num_classes} classes")
        self.model.summary(print_fn=logger.info)
        return self.model

                                                                      
                       
                                                                      
    def prepare_data_generators(
        self,
        data_dir: str,
        batch_size: int = 32,
        validation_split: float = 0.2,
    ):
        """
        Create training and validation data generators with augmentation.
        
        Uses TensorFlow's ImageDataGenerator for medical image augmentation.
        """
        import tensorflow as tf
        ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator

                                              
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            zoom_range=0.2,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode="nearest",
            validation_split=validation_split,
        )

                                                
        val_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            validation_split=validation_split,
        )

        train_gen = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.image_size,
            batch_size=batch_size,
            class_mode="binary" if self.num_classes == 2 else "sparse",
            subset="training",
            shuffle=True,
        )

        val_gen = val_datagen.flow_from_directory(
            data_dir,
            target_size=self.image_size,
            batch_size=batch_size,
            class_mode="binary" if self.num_classes == 2 else "sparse",
            subset="validation",
            shuffle=False,
        )

        self.class_names = list(train_gen.class_indices.keys())
        logger.info(f"Data generators ready | classes: {self.class_names}")

        return train_gen, val_gen

                                                                      
               
                                                                      
    def train(
        self,
        train_gen,
        val_gen,
        epochs: int = 50,
        patience: int = 10,
        checkpoint_dir: str = "models/medical/",
    ) -> dict:
        """
        Train the medical imaging model.
        
        Includes:
            - Early stopping
            - Learning rate reduction
            - Model checkpointing
            - Training history logging
        """
        import tensorflow as tf
        import keras

        os.makedirs(checkpoint_dir, exist_ok=True)

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                os.path.join(checkpoint_dir, "best_model.keras"),
                monitor="val_auc", mode="max", save_best_only=True
            ),
            keras.callbacks.CSVLogger(
                os.path.join(checkpoint_dir, "training_log.csv")
            ),
        ]

        logger.info(f"Starting training: {epochs} epochs | patience={patience}")

        if self.model is None:
            raise RuntimeError("Model not built")

        self.history = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose="auto",
        )

        logger.info("Training complete")
        return self.history.history

                                                                      
                 
                                                                      
    def predict(self, image: np.ndarray) -> Dict:
        """Predict class for a single image."""
        if self.model is None:
            raise RuntimeError("Model not built or loaded")

                    
        img = cv2.resize(image, self.image_size)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = self.model.predict(img, verbose="auto")

        if self.num_classes == 2:
            prob = float(prediction[0][0])
            class_id = 1 if prob >= 0.5 else 0
            confidence = prob if class_id == 1 else 1 - prob
        else:
            class_id = int(np.argmax(prediction[0]))
            confidence = float(prediction[0][class_id])

        label = self.class_names[class_id] if self.class_names else f"class_{class_id}"

        return {
            "class_id": class_id,
            "label": label,
            "confidence": round(confidence, 4),
            "probabilities": prediction[0].tolist(),
        }

    def predict_batch(self, images: np.ndarray) -> List[Dict]:
        """Predict classes for a batch of images."""
        results = []
        for img in images:
            results.append(self.predict(img))
        return results

                                                                      
                             
                                                                      
    def generate_gradcam(
        self, 
        image: np.ndarray, 
        layer_name: Optional[str] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for explainability.
        
        Shows which regions of the image the model focuses on.
        """
        import tensorflow as tf

        if self.model is None:
            raise RuntimeError("Model not built")

                                       
        if layer_name is None:
            for layer in reversed(self.model.layers):
                if isinstance(layer, (tf.keras.layers.Conv2D,)):
                    layer_name = layer.name
                    break
            if layer_name is None:
                                      
                for layer in reversed(self.model.layers):
                    if hasattr(layer, 'layers'):
                        for sublayer in reversed(layer.layers):
                            if isinstance(sublayer, tf.keras.layers.Conv2D):
                                layer_name = sublayer.name
                                break
                        if layer_name:
                            break

        img = cv2.resize(image, self.image_size)
        img = img.astype(np.float32) / 255.0
        img_tensor = tf.expand_dims(img, axis=0)

                              
        grad_model = tf.keras.Model(
            inputs=self.model.input,
            outputs=[self.model.get_layer(layer_name).output, self.model.output],
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor)
            if self.num_classes == 2:
                loss = predictions[:, 0]
            else:
                class_idx = tf.argmax(predictions[0])
                loss = predictions[:, class_idx]

        grads = tape.gradient(loss, conv_outputs)
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.reduce_sum(weights * conv_outputs, axis=-1).numpy()[0]

                      
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        cam = cv2.resize(cam, self.image_size)

                                
        heatmap_src = np.clip(255 * cam, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap_src, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(
            (img * 255).astype(np.uint8), 0.6, heatmap, 0.4, 0
        )

        logger.info(f"Grad-CAM generated for layer: {layer_name}")
        return overlay

                                                                      
                 
                                                                      
    def evaluate(
        self,
        test_gen,
        evaluator=None,
    ) -> Dict:
        """Evaluate model on test data with full metrics."""
        if self.model is None:
            raise RuntimeError("Model not built or loaded")

                         
        y_true = test_gen.classes
        y_prob = self.model.predict(test_gen, verbose="auto")

        if self.num_classes == 2:
            y_pred = (y_prob[:, 0] >= 0.5).astype(int)
            y_prob_flat = y_prob[:, 0]
        else:
            y_pred = np.argmax(y_prob, axis=1)
            y_prob_flat = y_prob

        if evaluator:
            metrics = evaluator.compute_all_metrics(
                y_true, y_pred, y_prob=y_prob_flat,
                class_names=self.class_names,
            )
            evaluator.plot_confusion_matrix(
                y_true, y_pred, class_names=self.class_names,
                title=f"Medical Imaging ({self.backbone}) - Confusion Matrix",
                save_name="medical_confusion_matrix.png"
            )
            if self.num_classes == 2:
                evaluator.plot_roc_curve(
                    y_true, y_prob_flat,
                    title="Medical Imaging - ROC Curve",
                    save_name="medical_roc_curve.png"
                )
                evaluator.plot_precision_recall_curve(
                    y_true, y_prob_flat,
                    title="Medical Imaging - PR Curve",
                    save_name="medical_pr_curve.png"
                )
            evaluator.generate_report(metrics, model_name=f"medical_{self.backbone}")
            return metrics

                          
        eval_result = self.model.evaluate(test_gen, verbose="auto")
        if isinstance(eval_result, (list, tuple)) and len(eval_result) >= 3:
            loss, accuracy, auc = eval_result[0], eval_result[1], eval_result[2]
        else:
            loss = eval_result if isinstance(eval_result, float) else 0.0
            accuracy, auc = 0.0, 0.0
        return {"loss": loss, "accuracy": accuracy, "auc": auc}

                                                                      
                  
                                                                      
    def save_model(self, path: str = "models/medical/medical_model.keras"):
        """Save trained model."""
        if self.model is None:
            raise RuntimeError("Model not built")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        logger.info(f"Model saved: {path}")

    def load_model(self, path: str = "models/medical/medical_model.keras"):
        """Load a trained model."""
        import tensorflow as tf
        self.model = tf.keras.models.load_model(path)
        logger.info(f"Model loaded: {path}")
