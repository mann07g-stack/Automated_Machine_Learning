                                                              
                                                        
                                                              
                                                             
                                                      
                                                              

import os
import time
import logging
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AutoMLPipeline:
    """
    Automated Machine Learning Pipeline for Computer Vision.
    
    Features:
        - Automated hyperparameter optimization (Optuna)
        - Model selection across multiple architectures
        - Cross-validation with stratified folds
        - Feature extraction automation
        - Training pipeline orchestration
        - Experiment tracking with MLflow
        - Results comparison & reporting
    
    Supports:
        - Image classifiers (CNN architectures)
        - Traditional ML classifiers (SVM, RF, XGBoost, LightGBM)
        - Neural architecture search (basic)
    """

    TRADITIONAL_MODELS = [
        "random_forest", "svm", "xgboost", "lightgbm", 
        "gradient_boosting", "knn", "logistic_regression",
    ]

    CNN_ARCHITECTURES = [
        "mobilenet_v2", "resnet50", "vgg16", 
        "inception_v3", "efficientnet_b0",
    ]

    def __init__(
        self,
        task: str = "classification",
        metric: str = "accuracy",
        n_trials: int = 100,
        timeout: int = 3600,
        seed: int = 42,
        results_dir: str = "results/automl/",
    ):
        self.task = task
        self.metric = metric
        self.n_trials = n_trials
        self.timeout = timeout
        self.seed = seed
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.best_model = None
        self.best_params = None
        self.best_score = 0.0
        self.study = None
        self.experiment_log: List[Dict] = []

        np.random.seed(seed)
        logger.info(
            f"AutoMLPipeline initialized | task={task} | metric={metric} | "
            f"trials={n_trials} | timeout={timeout}s"
        )

                                                                      
                              
                                                                      
    def optimize_traditional_ml(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        models: Optional[List[str]] = None,
    ) -> Dict:
        """
        Run AutoML optimization across traditional ML models.
        
        Uses Optuna for hyperparameter search.
        """
        import optuna
        from sklearn.metrics import accuracy_score, f1_score as sk_f1

        if models is None:
            models = self.TRADITIONAL_MODELS

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            model_name = trial.suggest_categorical("model", models)
            model = self._create_traditional_model(trial, model_name)
            if model is None:
                return 0.0

                                      
            X_tr = X_train.reshape(len(X_train), -1) if X_train.ndim > 2 else X_train
            X_v = X_val.reshape(len(X_val), -1) if X_val.ndim > 2 else X_val

            model.fit(X_tr, y_train)
            y_pred = np.asarray(model.predict(X_v))

            if self.metric == "accuracy":
                score = float(accuracy_score(y_val, y_pred))
            elif self.metric == "f1":
                score = float(sk_f1(y_val, y_pred, average="weighted"))
            else:
                score = float(accuracy_score(y_val, y_pred))

            self.experiment_log.append({
                "trial": trial.number,
                "model": model_name,
                "params": trial.params,
                "score": score,
            })

            return score

        self.study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )
        self.study.optimize(
            objective, n_trials=self.n_trials, timeout=self.timeout
        )

                    
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

                            
        assert self.best_params is not None
        best_model_name = self.best_params["model"]
        self.best_model = self._create_model_from_params(
            best_model_name, self.best_params
        )
        X_tr = X_train.reshape(len(X_train), -1) if X_train.ndim > 2 else X_train
        if self.best_model is not None:
            self.best_model.fit(X_tr, y_train)

        logger.info(
            f"AutoML complete | Best: {best_model_name} | "
            f"Score: {self.best_score:.4f} | Params: {self.best_params}"
        )

        self._save_results()
        return {
            "best_model": best_model_name,
            "best_score": self.best_score,
            "best_params": self.best_params,
            "n_trials": len(self.study.trials),
        }

    def _create_traditional_model(self, trial, model_name: str):
        """Create a model with Optuna-suggested hyperparameters."""
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.svm import SVC
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.linear_model import LogisticRegression

        if model_name == "random_forest":
            return RandomForestClassifier(
                n_estimators=trial.suggest_int("rf_n_estimators", 50, 500),
                max_depth=trial.suggest_int("rf_max_depth", 3, 30),
                min_samples_split=trial.suggest_int("rf_min_samples_split", 2, 20),
                min_samples_leaf=trial.suggest_int("rf_min_samples_leaf", 1, 10),
                random_state=self.seed,
            )
        elif model_name == "svm":
            return SVC(
                C=trial.suggest_float("svm_C", 0.01, 100.0, log=True),
                kernel=trial.suggest_categorical("svm_kernel", ["linear", "rbf", "poly"]),
                gamma=trial.suggest_categorical("svm_gamma", ["scale", "auto"]),
                random_state=self.seed,
            )
        elif model_name == "xgboost":
            import xgboost as xgb
            return xgb.XGBClassifier(
                n_estimators=trial.suggest_int("xgb_n_estimators", 50, 500),
                max_depth=trial.suggest_int("xgb_max_depth", 3, 15),
                learning_rate=trial.suggest_float("xgb_lr", 0.01, 0.3, log=True),
                subsample=trial.suggest_float("xgb_subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("xgb_colsample", 0.6, 1.0),
                random_state=self.seed,
                use_label_encoder=False,
                eval_metric="mlogloss",
            )
        elif model_name == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                n_estimators=trial.suggest_int("lgb_n_estimators", 50, 500),
                max_depth=trial.suggest_int("lgb_max_depth", 3, 15),
                learning_rate=trial.suggest_float("lgb_lr", 0.01, 0.3, log=True),
                num_leaves=trial.suggest_int("lgb_num_leaves", 20, 150),
                subsample=trial.suggest_float("lgb_subsample", 0.6, 1.0),
                random_state=self.seed,
                verbose=-1,
            )
        elif model_name == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=trial.suggest_int("gb_n_estimators", 50, 300),
                max_depth=trial.suggest_int("gb_max_depth", 3, 10),
                learning_rate=trial.suggest_float("gb_lr", 0.01, 0.3, log=True),
                random_state=self.seed,
            )
        elif model_name == "knn":
            return KNeighborsClassifier(
                n_neighbors=trial.suggest_int("knn_n_neighbors", 3, 30),
                weights=trial.suggest_categorical("knn_weights", ["uniform", "distance"]),
                metric=trial.suggest_categorical("knn_metric", ["euclidean", "manhattan"]),
            )
        elif model_name == "logistic_regression":
            return LogisticRegression(
                C=trial.suggest_float("lr_C", 0.01, 100.0, log=True),
                max_iter=1000,
                random_state=self.seed,
            )

    def _create_model_from_params(self, model_name: str, params: Dict):
        """Recreate a model from saved parameters."""
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.svm import SVC
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.linear_model import LogisticRegression

        if model_name == "random_forest":
            return RandomForestClassifier(
                n_estimators=params.get("rf_n_estimators", 100),
                max_depth=params.get("rf_max_depth", 10),
                min_samples_split=params.get("rf_min_samples_split", 2),
                min_samples_leaf=params.get("rf_min_samples_leaf", 1),
                random_state=self.seed,
            )
        elif model_name == "svm":
            return SVC(
                C=params.get("svm_C", 1.0),
                kernel=params.get("svm_kernel", "rbf"),
                gamma=params.get("svm_gamma", "scale"),
                random_state=self.seed,
            )
        elif model_name == "xgboost":
            import xgboost as xgb
            return xgb.XGBClassifier(
                n_estimators=params.get("xgb_n_estimators", 100),
                max_depth=params.get("xgb_max_depth", 6),
                learning_rate=params.get("xgb_lr", 0.1),
                random_state=self.seed,
                use_label_encoder=False,
                eval_metric="mlogloss",
            )
        elif model_name == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                n_estimators=params.get("lgb_n_estimators", 100),
                max_depth=params.get("lgb_max_depth", 6),
                learning_rate=params.get("lgb_lr", 0.1),
                random_state=self.seed,
                verbose=-1,
            )
        elif model_name == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=params.get("gb_n_estimators", 100),
                max_depth=params.get("gb_max_depth", 5),
                learning_rate=params.get("gb_lr", 0.1),
                random_state=self.seed,
            )
        elif model_name == "knn":
            return KNeighborsClassifier(
                n_neighbors=params.get("knn_n_neighbors", 5),
                weights=params.get("knn_weights", "uniform"),
            )
        elif model_name == "logistic_regression":
            return LogisticRegression(
                C=params.get("lr_C", 1.0), max_iter=1000, random_state=self.seed
            )

                                                                      
                              
                                                                      
    def optimize_cnn_architecture(
        self,
        train_gen,
        val_gen,
        num_classes: int,
        image_size: Tuple[int, int] = (224, 224),
        max_epochs: int = 10,
    ) -> Dict:
        """
        Search across CNN architectures and hyperparameters.
        
        Optimizes: backbone, learning rate, dropout, dense layer size
        """
        import optuna
        import tensorflow as tf

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            backbone = trial.suggest_categorical(
                "backbone", self.CNN_ARCHITECTURES
            )
            learning_rate = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
            dropout = trial.suggest_float("dropout", 0.2, 0.6)
            dense_units = trial.suggest_categorical("dense_units", [128, 256, 512])

            model = self._build_cnn(
                backbone, num_classes, image_size,
                learning_rate, dropout, dense_units
            )

            callbacks = [
                tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
            ]

            history = model.fit(
                train_gen,
                epochs=max_epochs,
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=0,
            )

            val_acc = max(history.history.get("val_accuracy", [0]))

            self.experiment_log.append({
                "trial": trial.number,
                "backbone": backbone,
                "lr": learning_rate,
                "dropout": dropout,
                "dense_units": dense_units,
                "val_accuracy": val_acc,
            })

                                          
            tf.keras.backend.clear_session()
            return val_acc

        self.study = optuna.create_study(direction="maximize")
        self.study.optimize(
            objective, n_trials=min(self.n_trials, 20), timeout=self.timeout
        )

        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        logger.info(
            f"CNN Architecture Search complete | Best backbone: {self.best_params['backbone']} | "
            f"Val Accuracy: {self.best_score:.4f}"
        )

        self._save_results()
        return {
            "best_backbone": self.best_params["backbone"],
            "best_score": self.best_score,
            "best_params": self.best_params,
        }

    def _build_cnn(
        self,
        backbone: str,
        num_classes: int,
        image_size: Tuple[int, int],
        learning_rate: float,
        dropout: float,
        dense_units: int,
    ):
        """Build a CNN with specified architecture and hyperparameters."""
        import tensorflow as tf
        from keras import layers

        input_shape = (*image_size, 3)

        backbone_map = {
            "mobilenet_v2": tf.keras.applications.MobileNetV2,
            "resnet50": tf.keras.applications.ResNet50,
            "vgg16": tf.keras.applications.VGG16,
            "inception_v3": tf.keras.applications.InceptionV3,
            "efficientnet_b0": tf.keras.applications.EfficientNetB0,
        }

        base = backbone_map[backbone](
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        base.trainable = False

        model = tf.keras.Sequential([
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(dense_units, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        return model

                                                                      
                                            
                                                                      
    @staticmethod
    def extract_features_cnn(
        images: np.ndarray,
        backbone: str = "mobilenet_v2",
        image_size: Tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """
        Extract deep features from images using a pretrained CNN.
        These features can be used with traditional ML classifiers.
        """
        import tensorflow as tf

        backbone_map = {
            "mobilenet_v2": tf.keras.applications.MobileNetV2,
            "resnet50": tf.keras.applications.ResNet50,
            "vgg16": tf.keras.applications.VGG16,
        }

        base = backbone_map[backbone](
            input_shape=(*image_size, 3), include_top=False, 
            weights="imagenet", pooling="avg"
        )

                                
        features = base.predict(images, verbose=1)
        logger.info(f"Features extracted | shape: {features.shape}")
        return features

    @staticmethod
    def extract_features_hog(images: np.ndarray) -> np.ndarray:
        """Extract HOG (Histogram of Oriented Gradients) features."""
        from skimage.feature import hog                                
        import cv2

        features = []
        for img in images:
            if img.ndim == 3:
                gray = cv2.cvtColor(
                    (img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
                ) if img.max() <= 1.0 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            else:
                gray = img

            feat = hog(
                gray, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), feature_vector=True
            )
            features.append(feat)

        features = np.array(features)
        logger.info(f"HOG features extracted | shape: {features.shape}")
        return features

                                                                      
                       
                                                                      
    def cross_validate(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
    ) -> Dict:
        """Run stratified k-fold cross-validation."""
        from sklearn.model_selection import cross_val_score, StratifiedKFold

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.seed)

        X_flat = X.reshape(len(X), -1) if X.ndim > 2 else X

        scores = cross_val_score(model, X_flat, y, cv=skf, scoring=self.metric)

        results = {
            "mean_score": np.mean(scores),
            "std_score": np.std(scores),
            "fold_scores": scores.tolist(),
            "cv_folds": cv,
        }

        logger.info(
            f"Cross-Validation | {self.metric}: {results['mean_score']:.4f} "
            f"(± {results['std_score']:.4f})"
        )
        return results

                                                                      
                                 
                                                                      
    def init_mlflow(self, experiment_name: str = "AutoML_CV", tracking_uri: str = "mlruns/"):
        """Initialize MLflow experiment tracking."""
        try:
            import mlflow
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            logger.info(f"MLflow initialized | experiment={experiment_name}")
        except ImportError:
            logger.warning("MLflow not installed — tracking disabled")

    def log_to_mlflow(self, metrics: Dict, params: Dict, model_name: str):
        """Log experiment results to MLflow."""
        try:
            import mlflow

            with mlflow.start_run(run_name=model_name):
                for key, value in params.items():
                    if isinstance(value, (int, float, str)):
                        mlflow.log_param(key, value)
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(key, value)
                mlflow.set_tag("model", model_name)
            logger.info(f"Logged to MLflow: {model_name}")
        except Exception as e:
            logger.warning(f"MLflow logging failed: {e}")

                                                                      
                          
                                                                      
    def _save_results(self):
        """Save optimization results to disk."""
                        
        if self.experiment_log:
            df = pd.DataFrame(self.experiment_log)
            df.to_csv(self.results_dir / "experiment_log.csv", index=False)

                     
        if self.best_params:
            with open(self.results_dir / "best_params.json", "w") as f:
                json.dump({
                    "best_params": {
                        k: v for k, v in self.best_params.items()
                        if isinstance(v, (int, float, str, bool))
                    },
                    "best_score": self.best_score,
                }, f, indent=2)

        logger.info(f"Results saved to {self.results_dir}")

    def compare_models(self, results: List[Dict]) -> pd.DataFrame:
        """
        Compare multiple model results in a summary table.
        
        Args:
            results: list of dicts with 'model_name' and metric values
        """
        df = pd.DataFrame(results)
        df = df.sort_values("accuracy", ascending=False)
        
        save_path = self.results_dir / "model_comparison.csv"
        df.to_csv(save_path, index=False)

        print("\n" + "=" * 60)
        print("  MODEL COMPARISON")
        print("=" * 60)
        print(df.to_string(index=False))
        print("=" * 60 + "\n")

        return df

    def plot_optimization_history(self, save_name: str = "optimization_history.png"):
        """Plot Optuna optimization history."""
        if self.study is None:
            logger.warning("No study to plot")
            return

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        trials = self.study.trials
        values = [t.value for t in trials if t.value is not None]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

                      
        axes[0].plot(values, "b-o", markersize=3, alpha=0.7)
        axes[0].set_xlabel("Trial")
        axes[0].set_ylabel(self.metric.capitalize())
        axes[0].set_title("Optimization History")
        axes[0].grid(alpha=0.3)

                                
        best_values = [max(values[:i + 1]) for i in range(len(values))]
        axes[1].plot(best_values, "r-", linewidth=2)
        axes[1].set_xlabel("Trial")
        axes[1].set_ylabel(f"Best {self.metric.capitalize()}")
        axes[1].set_title("Best Score Progression")
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Optimization history plot saved: {save_path}")

                                                                      
                                  
                                                                      
    def run_full_pipeline(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_extraction: str = "flatten",
        evaluator=None,
    ) -> Dict:
        """
        Run the complete AutoML pipeline:
        
        1. Feature extraction (optional)
        2. Hyperparameter optimization
        3. Best model selection
        4. Final evaluation on test set
        5. Report generation
        """
        logger.info("=" * 60)
        logger.info("  STARTING FULL AutoML PIPELINE")
        logger.info("=" * 60)

        start_time = time.time()

                                    
        if feature_extraction == "cnn":
            logger.info("Step 1: CNN feature extraction...")
            X_train_feat = self.extract_features_cnn(X_train)
            X_val_feat = self.extract_features_cnn(X_val)
            X_test_feat = self.extract_features_cnn(X_test)
        elif feature_extraction == "hog":
            logger.info("Step 1: HOG feature extraction...")
            X_train_feat = self.extract_features_hog(X_train)
            X_val_feat = self.extract_features_hog(X_val)
            X_test_feat = self.extract_features_hog(X_test)
        else:
            logger.info("Step 1: Flattening features...")
            X_train_feat = X_train
            X_val_feat = X_val
            X_test_feat = X_test

                                     
        logger.info("Step 2: Running AutoML optimization...")
        opt_results = self.optimize_traditional_ml(
            X_train_feat, y_train, X_val_feat, y_val
        )

                                      
        logger.info("Step 3: Evaluating best model on test set...")
        X_test_flat = (
            X_test_feat.reshape(len(X_test_feat), -1) 
            if X_test_feat.ndim > 2 else X_test_feat
        )
        if self.best_model is None:
            raise RuntimeError("No best model found")
        y_pred = np.asarray(self.best_model.predict(X_test_flat))

        if evaluator:
            metrics = evaluator.compute_all_metrics(y_test, y_pred)
            evaluator.plot_confusion_matrix(
                y_test, y_pred,
                title=f"AutoML Best Model ({opt_results['best_model']})",
                save_name="automl_confusion_matrix.png"
            )
            evaluator.generate_report(metrics, model_name="automl_best")
        else:
            from sklearn.metrics import accuracy_score
            metrics = {"accuracy": float(accuracy_score(y_test, y_pred))}

                                                
        logger.info("Step 4: Cross-validation...")
        assert self.best_params is not None
        cv_results = self.cross_validate(
            self._create_model_from_params(opt_results["best_model"], self.best_params),
            np.vstack([X_train_feat.reshape(len(X_train_feat), -1), X_test_flat]),
            np.concatenate([y_train, y_test]),
        )

                               
        self.plot_optimization_history()

        elapsed = time.time() - start_time

        final_results = {
            **opt_results,
            "test_metrics": metrics,
            "cv_results": cv_results,
            "elapsed_time": round(elapsed, 2),
        }

        logger.info("=" * 60)
        logger.info(f"  PIPELINE COMPLETE in {elapsed:.1f}s")
        logger.info(f"  Best Model: {opt_results['best_model']}")
        logger.info(f"  Test Accuracy: {metrics.get('accuracy', 'N/A')}")
        logger.info("=" * 60)

        return final_results
