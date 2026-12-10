"""Controlled AI model lifecycle states and 12-point production approval gates."""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


class ModelLifecycleStatus(str, enum.Enum):
    """Ordered model governance lifecycle stages."""

    EXPERIMENTAL = "EXPERIMENTAL"
    EVALUATED = "EVALUATED"
    CALIBRATED = "CALIBRATED"
    CANDIDATE = "CANDIDATE"
    PRODUCTION_APPROVED = "PRODUCTION_APPROVED"


@dataclass(frozen=True)
class ProductionGateResult:
    """Result of an individual production readiness gate."""

    gate_name: str
    passed: bool
    reason: str


@dataclass
class ProductionApprovalEvaluation:
    """Complete 12-gate production readiness evaluation."""

    lifecycle_status: ModelLifecycleStatus
    is_experimental: bool
    is_calibrated: bool
    is_production_approved: bool
    gates: List[ProductionGateResult] = field(default_factory=list)
    failed_gates: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lifecycle_status": self.lifecycle_status.value,
            "is_experimental": self.is_experimental,
            "is_calibrated": self.is_calibrated,
            "is_production_approved": self.is_production_approved,
            "gates": [asdict(g) for g in self.gates],
            "failed_gates": list(self.failed_gates),
        }


def evaluate_model_lifecycle(
    *,
    provenance_documented: bool,
    zero_critical_leakage: bool,
    independent_eval_completed: bool,
    test_samples: int,
    roc_auc: float | None,
    accuracy: float | None,
    multi_source_validated: bool,
    calibration_ece: float | None,
    calibration_brier: float | None,
    thresholds_justified: bool,
    robustness_completed: bool,
    p95_latency_ms: float | None,
    model_loading_verified: bool,
    security_integrity_verified: bool,
    integration_tests_passed: bool,
    explicit_approval_recorded: bool = False,
) -> ProductionApprovalEvaluation:
    """Evaluate all 12 production approval gates without allowing stage-skipping."""
    perf_ok = (
        independent_eval_completed
        and test_samples >= 200
        and roc_auc is not None
        and roc_auc >= 0.85
        and accuracy is not None
        and accuracy >= 0.80
        and multi_source_validated
    )
    cal_ok = (
        calibration_ece is not None
        and calibration_brier is not None
        and calibration_ece <= 0.08
        and calibration_brier <= 0.12
    )
    cpu_ok = p95_latency_ms is not None and p95_latency_ms <= 2000.0

    gates = [
        ProductionGateResult("1_provenance_documented", provenance_documented, "Training/validation provenance check"),
        ProductionGateResult("2_zero_critical_leakage", zero_critical_leakage, "Deduplicated SHA-256 and group/speaker-disjoint splits"),
        ProductionGateResult("3_independent_evaluation_completed", independent_eval_completed, "Held-out test evaluation executed"),
        ProductionGateResult(
            "4_performance_metrics_bar",
            perf_ok,
            "Requires test_samples>=200, roc_auc>=0.85, accuracy>=0.80, and multi-source validation",
        ),
        ProductionGateResult("5_calibration_validated", cal_ok, "Requires ECE<=0.08 and Brier<=0.12 on held-out split"),
        ProductionGateResult("6_thresholds_justified", thresholds_justified, "Validation-only threshold analysis documented"),
        ProductionGateResult("7_robustness_completed", robustness_completed, "Codec/compression/lighting robustness tested"),
        ProductionGateResult("8_cpu_performance_acceptable", cpu_ok, "Requires CPU P95 latency <= 2000ms"),
        ProductionGateResult("9_model_loading_verified", model_loading_verified, "Inference service loads artifact cleanly"),
        ProductionGateResult("10_security_integrity_verified", security_integrity_verified, "Artifact SHA-256 and path containment verified"),
        ProductionGateResult("11_integration_tests_passed", integration_tests_passed, "Application integration tests passed"),
        ProductionGateResult("12_explicit_approval_recorded", explicit_approval_recorded, "Explicit production sign-off recorded"),
    ]

    failed = [g.gate_name for g in gates if not g.passed]
    all_11_passed = all(g.passed for g in gates[:11])

    if all_11_passed and explicit_approval_recorded:
        lifecycle = ModelLifecycleStatus.PRODUCTION_APPROVED
        is_prod = True
        is_exp = False
    elif all_11_passed:
        lifecycle = ModelLifecycleStatus.CANDIDATE
        is_prod = False
        is_exp = False
    elif cal_ok and independent_eval_completed:
        lifecycle = ModelLifecycleStatus.CALIBRATED
        is_prod = False
        is_exp = True
    elif independent_eval_completed:
        lifecycle = ModelLifecycleStatus.EVALUATED
        is_prod = False
        is_exp = True
    else:
        lifecycle = ModelLifecycleStatus.EXPERIMENTAL
        is_prod = False
        is_exp = True

    return ProductionApprovalEvaluation(
        lifecycle_status=lifecycle,
        is_experimental=is_exp,
        is_calibrated=bool(cal_ok),
        is_production_approved=is_prod,
        gates=gates,
        failed_gates=failed,
    )
