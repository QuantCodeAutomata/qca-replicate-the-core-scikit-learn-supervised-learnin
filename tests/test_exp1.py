"""
Tests for Experiment 1: Core Scikit-Learn Supervised Learning Workflow.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
from exp1_workflow import run_core_iris_workflow, validate_determinism


def test_workflow_returns_valid_accuracy():
    """Accuracy must be a float in [0, 1]."""
    result = run_core_iris_workflow(random_state=32)
    assert isinstance(result['accuracy'], float)
    assert 0.0 <= result['accuracy'] <= 1.0


def test_workflow_sample_sizes_consistent():
    """Train + test rows must equal total dataset rows (150 for Iris)."""
    result = run_core_iris_workflow(random_state=32, test_size=0.25)
    assert result['n_train'] + result['n_test'] == 150


def test_workflow_prediction_length_matches_test_set():
    """len(y_pred) must equal len(y_test)."""
    result = run_core_iris_workflow(random_state=32)
    assert len(result['y_pred']) == len(result['y_test'])
    assert len(result['y_pred']) == result['n_test']


def test_workflow_n_features_all_features():
    """With feature_mode='all_features', n_features must equal 4."""
    result = run_core_iris_workflow(feature_mode='all_features', random_state=32)
    assert result['n_features'] == 4


def test_workflow_n_features_first_two():
    """With feature_mode='first_two', n_features must equal 2."""
    result = run_core_iris_workflow(feature_mode='first_two', random_state=32)
    assert result['n_features'] == 2


def test_workflow_determinism():
    """Running with same random_state must produce identical outputs."""
    r1 = run_core_iris_workflow(random_state=32)
    r2 = run_core_iris_workflow(random_state=32)
    assert r1['accuracy'] == r2['accuracy']
    assert r1['y_pred'] == r2['y_pred']


def test_validate_determinism_function():
    """validate_determinism() helper must return True for fixed random_state."""
    assert validate_determinism({'random_state': 32}) is True


def test_invalid_feature_mode_raises():
    """An unknown feature_mode must raise ValueError."""
    with pytest.raises(ValueError):
        run_core_iris_workflow(feature_mode='invalid_mode', random_state=32)


def test_different_random_states_may_differ():
    """Different random_states can produce different splits (test structural validity)."""
    r32 = run_core_iris_workflow(random_state=32)
    r0 = run_core_iris_workflow(random_state=0)
    # Both must be valid accuracies
    assert 0.0 <= r32['accuracy'] <= 1.0
    assert 0.0 <= r0['accuracy'] <= 1.0


def test_scaler_fit_on_train_only_metadata():
    """scaler_mean and scaler_scale must be present and have length == n_features."""
    result = run_core_iris_workflow(random_state=32, feature_mode='all_features')
    assert len(result['scaler_mean']) == 4
    assert len(result['scaler_scale']) == 4


def test_predictions_are_valid_iris_labels():
    """All predicted labels must be valid Iris class indices: 0, 1, or 2."""
    result = run_core_iris_workflow(random_state=32)
    for label in result['y_pred']:
        assert label in {0, 1, 2}, f"Invalid label: {label}"


def test_workflow_with_random_state_zero():
    """Workflow must run successfully with alternative random_state=0."""
    result = run_core_iris_workflow(random_state=0)
    assert 0.0 <= result['accuracy'] <= 1.0
