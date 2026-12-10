"""Forensic evaluation engine for video deepfake detection.

Computes:
- Binary Confusion Matrix: True Negatives (TN), False Positives (FP), False Negatives (FN), True Positives (TP).
- Core Discrimination Metrics: Accuracy, Precision, Recall, Specificity, F1-Score.
- Biometric Security Metrics: False Positive Rate (FPR / False Acceptance Rate), False Negative Rate (FNR / False Rejection Rate).
- ROC-AUC: Area under the Receiver Operating Characteristic curve (safely handled when single class is present).
- Class distribution statistics.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger("securebank.video.evaluation")


@dataclass
class VideoEvaluationReport:
    """Comprehensive forensic evaluation report."""
    total_samples: int
    num_genuine: int
    num_manipulated: int
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1_score: float
    false_positive_rate: float
    false_negative_rate: float
    roc_auc: Optional[float]
    confusion_matrix: List[List[int]]  # [[TN, FP], [FN, TP]]
    decision_threshold: float = 0.50
    split_name: str = "validation"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        auc_str = f"{self.roc_auc:.4f}" if self.roc_auc is not None else "N/A (Single class evaluated)"
        cm = self.confusion_matrix
        return (
            f"=== VIDEO FORENSIC EVALUATION ({self.split_name.upper()}) ===\n"
            f"Total Videos       : {self.total_samples} (Genuine: {self.num_genuine}, Manipulated: {self.num_manipulated})\n"
            f"Decision Threshold : {self.decision_threshold:.2f}\n"
            f"--------------------------------------------------\n"
            f"Accuracy           : {self.accuracy:.4f}\n"
            f"Precision          : {self.precision:.4f}\n"
            f"Recall (Sens.)     : {self.recall:.4f}\n"
            f"Specificity        : {self.specificity:.4f}\n"
            f"F1-Score           : {self.f1_score:.4f}\n"
            f"ROC-AUC            : {auc_str}\n"
            f"False Positive Rate: {self.false_positive_rate:.4f}\n"
            f"False Negative Rate: {self.false_negative_rate:.4f}\n"
            f"--------------------------------------------------\n"
            f"Confusion Matrix   : TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}\n"
            f"=================================================="
        )


class VideoModelEvaluator:
    """Evaluates video deepfake classifiers on ground-truth targets."""

    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        split_name: str = "validation",
        decision_threshold: float = 0.50,
    ) -> VideoEvaluationReport:
        """Evaluates binary predictions and returns VideoEvaluationReport."""
        y_t = np.asarray(y_true, dtype=np.int32)
        y_p = np.asarray(y_pred, dtype=np.int32)

        if len(y_t) != len(y_p):
            raise ValueError(f"Length mismatch: y_true ({len(y_t)}) != y_pred ({len(y_p)})")

        total = len(y_t)
        if total == 0:
            raise ValueError("Cannot evaluate empty predictions array.")

        num_genuine = int(np.sum(y_t == 0))
        num_manipulated = int(np.sum(y_t == 1))

        notes: List[str] = []

        # Confusion Matrix
        # Handle cases where only 1 class is present in evaluation split
        unique_classes = np.unique(np.concatenate([y_t, y_p]))
        if len(unique_classes) == 1:
            val = unique_classes[0]
            if val == 0:
                # All genuine
                cm = np.array([[total, 0], [0, 0]])
            else:
                # All manipulated
                cm = np.array([[0, 0], [0, total]])
            notes.append("Only one class present in evaluation set; ROC-AUC is undefined and metrics may be uninformative.")
        else:
            cm = confusion_matrix(y_t, y_p, labels=[0, 1])

        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        acc = float(accuracy_score(y_t, y_p))

        # Precision, Recall, Specificity, F1
        # zero_division=0 ensures we do not crash or produce NaN
        prec = float(precision_score(y_t, y_p, zero_division=0))
        rec = float(recall_score(y_t, y_p, zero_division=0))
        f1 = float(f1_score(y_t, y_p, zero_division=0))

        # Specificity = TN / (TN + FP)
        denom_spec = tn + fp
        spec = float(tn / denom_spec) if denom_spec > 0 else 0.0

        # False Positive Rate = FP / (FP + TN)
        fpr = float(fp / denom_spec) if denom_spec > 0 else 0.0

        # False Negative Rate = FN / (FN + TP)
        denom_fnr = fn + tp
        fnr = float(fn / denom_fnr) if denom_fnr > 0 else 0.0

        # ROC-AUC calculation
        roc_auc: Optional[float] = None
        if y_prob is not None:
            # Need both classes in y_true to calculate ROC-AUC
            if len(np.unique(y_t)) >= 2:
                try:
                    # y_prob can be 1D (P(manipulated)) or 2D (N, 2)
                    prob_scores = y_prob[:, 1] if (y_prob.ndim == 2 and y_prob.shape[1] == 2) else y_prob
                    roc_auc = float(roc_auc_score(y_t, prob_scores))
                except Exception as exc:
                    notes.append(f"ROC-AUC calculation skipped: {exc}")
            else:
                notes.append("ROC-AUC mathematically undefined because evaluation split contains only 1 ground-truth class.")

        return VideoEvaluationReport(
            total_samples=total,
            num_genuine=num_genuine,
            num_manipulated=num_manipulated,
            accuracy=round(acc, 5),
            precision=round(prec, 5),
            recall=round(rec, 5),
            specificity=round(spec, 5),
            f1_score=round(f1, 5),
            false_positive_rate=round(fpr, 5),
            false_negative_rate=round(fnr, 5),
            roc_auc=round(roc_auc, 5) if roc_auc is not None else None,
            confusion_matrix=cm.tolist(),
            decision_threshold=decision_threshold,
            split_name=split_name,
            notes=notes,
        )
