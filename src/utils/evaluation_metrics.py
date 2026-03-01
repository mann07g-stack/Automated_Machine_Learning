                                                              
                                         
                                                              

import os
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Literal
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_recall_curve,
    mean_squared_error,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


class EvaluationMetrics:
    """
    Comprehensive evaluation metrics for Computer Vision models.
    
    Supports:
        - Accuracy, Precision, Recall, F1-Score
        - Confusion Matrix
        - ROC-AUC & PR-AUC
        - Mean Average Precision (mAP)
        - Detailed classification reports
        - Visual reporting (plots saved to disk)
    """

    def __init__(self, results_dir: str = "results/"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.history: List[Dict] = []
        logger.info(f"EvaluationMetrics initialized | results_dir={results_dir}")

                                                                      
                   
                                                                      
    def compute_all_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_prob: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
        average: Literal["micro", "macro", "samples", "weighted", "binary"] = "weighted"
    ) -> Dict:
        """Compute a full suite of classification metrics."""
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
            "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0),
        }

                                               
        if y_prob is not None:
            try:
                if y_prob.ndim == 2 and y_prob.shape[1] > 2:
                    metrics["roc_auc"] = roc_auc_score(
                        y_true, y_prob, multi_class="ovr", average=average                          
                    )
                elif y_prob.ndim == 2 and y_prob.shape[1] == 2:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
            except ValueError as e:
                logger.warning(f"ROC-AUC could not be computed: {e}")
                metrics["roc_auc"] = None

                                
        if y_prob is not None:
            try:
                metrics["mean_average_precision"] = average_precision_score(
                    y_true, y_prob, average=average                          
                ) if y_prob.ndim == 1 or y_prob.shape[1] == 2 else None
            except Exception:
                metrics["mean_average_precision"] = None

                          
        metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()

                               
        target_names = class_names if class_names else None
        metrics["classification_report"] = classification_report(
            y_true, y_pred, target_names=target_names, zero_division=0
        )

        self.history.append(metrics)
        self._log_metrics(metrics)
        return metrics

                                                                      
                                     
                                                                      
    @staticmethod
    def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        """Compute Intersection-over-Union between two bounding boxes [x1,y1,x2,y2]."""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

        iou = inter_area / (area_a + area_b - inter_area + 1e-6)
        return iou

    def compute_map(
        self, 
        predictions: List[Dict], 
        ground_truths: List[Dict], 
        iou_threshold: float = 0.5
    ) -> float:
        """
        Compute mean Average Precision (mAP) for object detection.
        
        Args:
            predictions:  list of dicts with keys 'boxes', 'scores', 'labels'
            ground_truths: list of dicts with keys 'boxes', 'labels'
            iou_threshold: IoU threshold for a positive match
        
        Returns:
            mAP score (float)
        """
        all_classes = set()
        for gt in ground_truths:
            all_classes.update(gt["labels"])

        average_precisions = []

        for cls in all_classes:
                                                            
            cls_preds = []
            cls_gts = []
            n_gt = 0

            for idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
                                                            
                gt_mask = np.array(gt["labels"]) == cls
                gt_boxes = np.array(gt["boxes"])[gt_mask]
                cls_gts.append({"boxes": gt_boxes, "matched": np.zeros(len(gt_boxes), dtype=bool)})
                n_gt += len(gt_boxes)

                                            
                pred_mask = np.array(pred["labels"]) == cls
                pred_boxes = np.array(pred["boxes"])[pred_mask]
                pred_scores = np.array(pred["scores"])[pred_mask]
                for b, s in zip(pred_boxes, pred_scores):
                    cls_preds.append({"box": b, "score": s, "image_idx": idx})

            if n_gt == 0:
                continue

                                            
            cls_preds.sort(key=lambda x: x["score"], reverse=True)

            tp = np.zeros(len(cls_preds))
            fp = np.zeros(len(cls_preds))

            for i, pred in enumerate(cls_preds):
                img_gt = cls_gts[pred["image_idx"]]
                best_iou = 0
                best_gt_idx = -1

                for j, gt_box in enumerate(img_gt["boxes"]):
                    iou = self.compute_iou(pred["box"], gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j

                if best_iou >= iou_threshold and not img_gt["matched"][best_gt_idx]:
                    tp[i] = 1
                    img_gt["matched"][best_gt_idx] = True
                else:
                    fp[i] = 1

                                            
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            recall = tp_cumsum / n_gt
            precision = tp_cumsum / (tp_cumsum + fp_cumsum)

                                           
            ap = 0.0
            for t in np.arange(0, 1.1, 0.1):
                prec_at_rec = precision[recall >= t]
                ap += (prec_at_rec.max() if len(prec_at_rec) > 0 else 0) / 11.0
            average_precisions.append(ap)

        mAP = float(np.mean(average_precisions)) if average_precisions else 0.0
        logger.info(f"mAP@{iou_threshold} = {mAP:.4f}")
        return mAP

                                                                      
                    
                                                                      
    def plot_confusion_matrix(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        class_names: Optional[List[str]] = None, 
        title: str = "Confusion Matrix",
        save_name: str = "confusion_matrix.png"
    ):
        """Plot and save a confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names or "auto", yticklabels=class_names or "auto"                          
        )
        plt.title(title, fontsize=16)
        plt.xlabel("Predicted Label", fontsize=12)
        plt.ylabel("True Label", fontsize=12)
        plt.tight_layout()
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Confusion matrix saved: {save_path}")

    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        title: str = "ROC Curve",
        save_name: str = "roc_curve.png"
    ):
        """Plot and save ROC curve (binary classification)."""
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc:.4f}")
        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.title(title, fontsize=16)
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"ROC curve saved: {save_path}")

    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        title: str = "Precision-Recall Curve",
        save_name: str = "pr_curve.png"
    ):
        """Plot and save Precision-Recall curve."""
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)

        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color="navy", lw=2, label=f"AP = {ap:.4f}")
        plt.xlabel("Recall", fontsize=12)
        plt.ylabel("Precision", fontsize=12)
        plt.title(title, fontsize=16)
        plt.legend(loc="upper right", fontsize=12)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"PR curve saved: {save_path}")

    def plot_training_history(
        self,
        history: dict,
        title: str = "Training History",
        save_name: str = "training_history.png"
    ):
        """Plot training/validation loss and accuracy curves."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

              
        axes[0].plot(history.get("loss", []), label="Train Loss", color="blue")
        axes[0].plot(history.get("val_loss", []), label="Val Loss", color="red")
        axes[0].set_title("Loss", fontsize=14)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

                  
        axes[1].plot(history.get("accuracy", []), label="Train Accuracy", color="blue")
        axes[1].plot(history.get("val_accuracy", []), label="Val Accuracy", color="red")
        axes[1].set_title("Accuracy", fontsize=14)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Training history plot saved: {save_path}")

    def generate_report(
        self,
        metrics: Dict,
        model_name: str = "model",
        save_name: Optional[str] = None
    ) -> pd.DataFrame:
        """Generate a tabular summary report of metrics."""
        if save_name is None:
            save_name = f"{model_name}_report.csv"

        report_data = {
            "Metric": [],
            "Value": []
        }
        for key, value in metrics.items():
            if key in ("confusion_matrix", "classification_report"):
                continue
            if value is not None:
                report_data["Metric"].append(key)
                report_data["Value"].append(f"{value:.4f}" if isinstance(value, float) else str(value))

        df = pd.DataFrame(report_data)
        save_path = self.results_dir / save_name
        df.to_csv(save_path, index=False)
        logger.info(f"Report saved: {save_path}")
        print(f"\n{'='*50}")
        print(f"  Model: {model_name}")
        print(f"{'='*50}")
        print(df.to_string(index=False))
        print(f"{'='*50}\n")
        return df

                      
    def _log_metrics(self, metrics: Dict):
        """Log key metrics to console."""
        logger.info(
            f"Metrics → Accuracy: {metrics['accuracy']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1_score']:.4f}"
        )
