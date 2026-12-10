"""Focused tests for model artifact discovery, path resolution, SHA-256 verification, and 12-gate lifecycle."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai.audio.inference.model_loader import AudioModelManager, get_default_audio_model_manager
from ai.common.model_lifecycle import ModelLifecycleStatus, evaluate_model_lifecycle
from ai.video.inference.model_loader import ModelManager as VideoModelManager, get_default_model_manager
from backend.core.exceptions import ModelNotAvailableError


def test_audio_and_video_model_discovery_and_loading() -> None:
    am = get_default_audio_model_manager()
    a_clf, a_info = am.load_active_model(allow_experimental=True)
    assert a_info.model_name == "audio_deepfake_detector"
    assert a_info.is_experimental is True
    assert a_info.is_production_approved is False
    assert a_clf is not None

    vm = get_default_model_manager()
    v_clf, v_info = vm.load_active_model(allow_experimental=True)
    assert v_info.model_name == "video_deepfake_detector"
    assert v_info.is_production_approved is False
    assert v_clf is not None


def test_missing_model_directory_raises_model_not_available(tmp_path: Path) -> None:
    empty_a = tmp_path / "empty_audio"
    empty_v = tmp_path / "empty_video"
    empty_a.mkdir()
    empty_v.mkdir()

    with pytest.raises(ModelNotAvailableError):
        AudioModelManager(empty_a).load_active_model(allow_experimental=True)
    with pytest.raises(ModelNotAvailableError):
        VideoModelManager(empty_v).load_active_model(allow_experimental=True)


def test_production_approval_gates_block_unqualified_models() -> None:
    # 1. Video baseline fails dataset size, multi-source, performance, and calibration
    vid_eval = evaluate_model_lifecycle(
        provenance_documented=True,
        zero_critical_leakage=True,
        independent_eval_completed=True,
        test_samples=16,
        roc_auc=0.5938,
        accuracy=0.50,
        multi_source_validated=False,
        calibration_ece=0.1478,
        calibration_brier=0.2453,
        thresholds_justified=True,
        robustness_completed=True,
        p95_latency_ms=1374.59,
        model_loading_verified=True,
        security_integrity_verified=True,
        integration_tests_passed=True,
        explicit_approval_recorded=False,
    )
    assert vid_eval.lifecycle_status == ModelLifecycleStatus.EVALUATED
    assert vid_eval.is_calibrated is False
    assert vid_eval.is_production_approved is False
    assert "4_performance_metrics_bar" in vid_eval.failed_gates
    assert "5_calibration_validated" in vid_eval.failed_gates

    # 2. Audio deduplicated model fails multi-source validation and calibration ECE/Brier
    aud_eval = evaluate_model_lifecycle(
        provenance_documented=True,
        zero_critical_leakage=True,
        independent_eval_completed=True,
        test_samples=400,
        roc_auc=0.8886,
        accuracy=0.83,
        multi_source_validated=False,
        calibration_ece=0.1393,
        calibration_brier=0.1283,
        thresholds_justified=True,
        robustness_completed=True,
        p95_latency_ms=44.33,
        model_loading_verified=True,
        security_integrity_verified=True,
        integration_tests_passed=True,
        explicit_approval_recorded=False,
    )
    assert aud_eval.lifecycle_status == ModelLifecycleStatus.EVALUATED
    assert aud_eval.is_calibrated is False
    assert aud_eval.is_production_approved is False

    # 3. Only when ALL 12 gates pass does lifecycle reach PRODUCTION_APPROVED
    full_pass = evaluate_model_lifecycle(
        provenance_documented=True,
        zero_critical_leakage=True,
        independent_eval_completed=True,
        test_samples=500,
        roc_auc=0.95,
        accuracy=0.90,
        multi_source_validated=True,
        calibration_ece=0.03,
        calibration_brier=0.06,
        thresholds_justified=True,
        robustness_completed=True,
        p95_latency_ms=120.0,
        model_loading_verified=True,
        security_integrity_verified=True,
        integration_tests_passed=True,
        explicit_approval_recorded=True,
    )
    assert full_pass.lifecycle_status == ModelLifecycleStatus.PRODUCTION_APPROVED
    assert full_pass.is_calibrated is True
    assert full_pass.is_production_approved is True
