"""Forensic evaluation engine for audio deepfake / spoofing detection.

Computes:
- Binary Confusion Matrix: [[TN, FP], [FN, TP]] (0 = genuine, 1 = spoof).
- Discrimination Metrics: Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC.
- Biometric Anti-Spoofing Metrics: Equal Error Rate (EER), False Acceptance Rate (FAR = FNR of spoof),
  False Rejection Rate (FRR = FPR of genuine).
- Validation-only threshold selection (never touches test labels).
- Clear separation of training, validation, test, and synthetic metrics.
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
    roc_curve,
)

logger = logging.getLogger("securebank.audio.evaluation")


@dataclass
class AudioEvaluationReport:
    """Comprehensive forensic evaluation report for audio deepfake detection."""

    total_samples: int
    num_genuine: int
    num_spoof: int
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1_score: float
    false_acceptance_rate: float  # Spoof accepted as genuine: FN / (FN + TP)
    false_rejection_rate: float   # Genuine rejected as spoof: FP / (FP + TN)
    roc_auc: Optional[float]
    eer: Optional[float]
    eer_threshold: Optional[float]
    confusion_matrix: List[List[int]]  # [[TN, FP], [FN, TP]]
    decision_threshold: float = 0.50
    split_name: str = "validation"
    dataset_id: str = ""
    is_synthetic: bool = False
    is_calibrated: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        auc_str = f"{self.roc_auc:.4f}" if self.roc_auc is not None else "N/A (Single class)"
        eer_str = f"{self.eer:.4f}" if self.eer is not None else "N/A (Single class)"
        cm = self.confusion_matrix
        syn_tag = " [SYNTHETIC]" if self.is_synthetic else ""
        return (
            f"=== AUDIO FORENSIC EVALUATION ({self.split_name.upper()}{syn_tag}) ===\n"
            f"Dataset            : {self.dataset_id or 'unspecified'}\n"
            f"Total Utterances   : {self.total_samples} (Genuine: {self.num_genuine}, Spoof: {self.num_spoof})\n"
            f"Decision Threshold : {self.decision_threshold:.4f}\n"
            f"--------------------------------------------------\n"
            f"Accuracy           : {self.accuracy:.4f}\n"
            f"Precision          : {self.precision:.4f}\n"
            f"Recall (Sens.)     : {self.recall:.4f}\n"
            f"Specificity        : {self.specificity:.4f}\n"
            f"F1-Score           : {self.f1_score:.4f}\n"
            f"ROC-AUC            : {auc_str}\n"
            f"Equal Error Rate   : {eer_str}\n"
            f"FAR (Spoof Missed) : {self.false_acceptance_rate:.4f}\n"
            f"FRR (Genuine Rej.) : {self.false_rejection_rate:.4f}\n"
            f"--------------------------------------------------\n"
            f"Confusion Matrix   : TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}\n"
            f"=================================================="
        )


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """Compute Equal Error Rate (EER) and its corresponding threshold.

    Returns (None, None) if y_true contains fewer than 2 classes or scores are degenerate.
    """
    y_t = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(y_scores, dtype=np.float64)

    if len(np.unique(y_t)) < 2:
        return None, None

    fpr, tpr, thresholds = roc_curve(y_t, scores, pos_label=1)
    fnr = 1.0 - tpr
    diff = np.abs(fnr - fpr)
    idx = int(np.nanargmin(diff))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thresh = float(thresholds[idx])
    if not np.isfinite(thresh):
        thresh = 0.50
    return round(eer, 6), round(thresh, 6)


class AudioModelEvaluator:
    """Evaluates audio deepfake classifiers and selects validation-only thresholds."""

    @staticmethod
    def select_threshold_on_validation(
        y_true_val: np.ndarray,
        y_prob_val: np.ndarray,
        method: str = "eer",
        default_threshold: float = 0.50,
    ) -> float:
        """Select operating threshold using validation data ONLY.

        Supports:
        - 'eer': threshold where FPR ~= FNR on validation set.
        - 'youden': threshold maximizing (TPR - FPR) on validation set.
        - 'default': returns default_threshold (0.50).
        """
        if method == "default":
            return float(default_threshold)

        y_t = np.asarray(y_true_val, dtype=np.int32)
        probs = np.asarray(y_prob_val, dtype=np.float64)
        scores = probs[:, 1] if (probs.ndim == 2 and probs.shape[1] == 2) else probs

        if len(y_t) == 0 or len(np.unique(y_t)) < 2:
            logger.warning("Validation set has < 2 classes; falling back to default threshold %.2f", default_threshold)
            return float(default_threshold)

        fpr, tpr, thresholds = roc_curve(y_t, scores, pos_label=1)
        if method == "eer":
            fnr = 1.0 - tpr
            idx = int(np.nanargmin(np.abs(fnr - fpr)))
            selected = float(thresholds[idx])
        elif method == "youden":
            j_scores = tpr - fpr
            idx = int(np.nanargmax(j_scores))
            selected = float(thresholds[idx])
        else:
            raise ValueError(f"Unsupported threshold selection method '{method}'.")

        if not np.isfinite(selected):
            return float(default_threshold)

        # Keep threshold strictly inside (0.05, 0.95) for numerical stability
        selected = max(0.05, min(0.95, selected))
        return round(selected, 4)

    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        split_name: str = "validation",
        decision_threshold: float = 0.50,
        dataset_id: str = "",
        is_synthetic: bool = False,
    ) -> AudioEvaluationReport:
        """Evaluate binary audio predictions (0 = genuine, 1 = spoof)."""
        y_t = np.asarray(y_true, dtype=np.int32)
        y_p = np.asarray(y_pred, dtype=np.int32)

        if y_t.ndim != 1 or y_p.ndim != 1:
            raise ValueError("y_true and y_pred must be 1D arrays.")
        if len(y_t) != len(y_p):
            raise ValueError(f"Length mismatch: y_true ({len(y_t)}) != y_pred ({len(y_p)})")
        if len(y_t) == 0:
            raise ValueError("Cannot evaluate empty predictions array.")

        total = len(y_t)
        num_genuine = int(np.sum(y_t == 0))
        num_spoof = int(np.sum(y_t == 1))
        notes: List[str] = []

        if is_synthetic:
            notes.append(
                "SYNTHETIC FIXTURE EVALUATION: Metrics verify software correctness only and "
                "must NOT be reported as real-world deepfake detection accuracy."
            )

        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        acc = float(accuracy_score(y_t, y_p))
        prec = float(precision_score(y_t, y_p, zero_division=0))
        rec = float(recall_score(y_t, y_p, zero_division=0))
        f1 = float(f1_score(y_t, y_p, zero_division=0))

        denom_gen = tn + fp
        spec = float(tn / denom_gen) if denom_gen > 0 else 0.0
        frr = float(fp / denom_gen) if denom_gen > 0 else 0.0

        denom_spf = fn + tp
        far = float(fn / denom_spf) if denom_spf > 0 else 0.0

        roc_auc: Optional[float] = None
        eer: Optional[float] = None
        eer_thresh: Optional[float] = None

        if y_prob is not None:
            probs = np.asarray(y_prob, dtype=np.float64)
            scores = probs[:, 1] if (probs.ndim == 2 and probs.shape[1] == 2) else probs
            if len(np.unique(y_t)) >= 2:
                try:
                    roc_auc = round(float(roc_auc_score(y_t, scores)), 6)
                except Exception as exc:
                    notes.append(f"ROC-AUC calculation skipped: {exc}")
                eer, eer_thresh = compute_eer(y_t, scores)
            else:
                notes.append(
                    "ROC-AUC and EER are mathematically undefined because evaluation split contains only 1 ground-truth class."
                )

        return AudioEvaluationReport(
            total_samples=total,
            num_genuine=num_genuine,
            num_spoof=num_spoof,
            accuracy=round(acc, 6),
            precision=round(prec, 6),
            recall=round(rec, 6),
            specificity=round(spec, 6),
            f1_score=round(f1, 6),
            false_acceptance_rate=round(far, 6),
            false_rejection_rate=round(frr, 6),
            roc_auc=roc_auc,
            eer=eer,
            eer_threshold=eer_thresh,
            confusion_matrix=[[tn, fp], [fn, tp]],
            decision_threshold=float(decision_threshold),
            split_name=split_name,
            dataset_id=dataset_id,
            is_synthetic=is_synthetic,
            is_calibrated=False,
            notes=notes,
        )
