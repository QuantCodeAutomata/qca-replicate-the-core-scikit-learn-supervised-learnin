"""
Tests for Experiment 2: Preprocessing Demonstrations.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
from sklearn.datasets import load_iris
from exp2_preprocessing import (
    run_standardization_demo, run_normalization_demo, run_binarization_demo
)


@pytest.fixture
def iris_X():
    return load_iris().data


@pytest.fixture
def small_X():
    """Small synthetic 2D matrix for edge-case tests."""
    return np.array([[1.0, -1.0, 2.0], [2.0, 0.0, 0.0], [0.0, 1.0, -1.0]])


# --- Standardization tests ---

def test_standardization_output_shape_matches_input(iris_X):
    result = run_standardization_demo(iris_X)
    assert result['input_shape'] == result['output_shape']


def test_standardization_zero_mean(iris_X):
    result = run_standardization_demo(iris_X)
    col_means = result['X_standardized'].mean(axis=0)
    assert np.allclose(col_means, 0, atol=1e-6)


def test_standardization_unit_variance(iris_X):
    result = run_standardization_demo(iris_X)
    col_stds = result['X_standardized'].std(axis=0)
    assert np.allclose(col_stds, 1, atol=1e-6)


def test_standardization_metadata_length(iris_X):
    result = run_standardization_demo(iris_X)
    assert len(result['scaler_mean']) == iris_X.shape[1]
    assert len(result['scaler_scale']) == iris_X.shape[1]


def test_standardization_small_matrix(small_X):
    result = run_standardization_demo(small_X)
    assert result['output_shape'] == small_X.shape


# --- Normalization tests ---

def test_normalization_output_shape_matches_input(iris_X):
    result = run_normalization_demo(iris_X)
    assert result['input_shape'] == result['output_shape']


def test_normalization_unit_row_norms(iris_X):
    result = run_normalization_demo(iris_X)
    X_norm = result['X_normalized']
    row_norms = np.linalg.norm(X_norm, ord=2, axis=1)
    assert np.allclose(row_norms, 1.0, atol=1e-6)


def test_normalization_row_norms_in_sample(iris_X):
    result = run_normalization_demo(iris_X)
    for rn in result['row_norms_sample']:
        assert abs(rn - 1.0) < 1e-6


def test_normalization_small_matrix(small_X):
    result = run_normalization_demo(small_X)
    X_norm = result['X_normalized']
    row_norms = np.linalg.norm(X_norm, ord=2, axis=1)
    assert np.allclose(row_norms, 1.0, atol=1e-6)


# --- Binarization tests ---

def test_binarization_output_shape_matches_input(iris_X):
    result = run_binarization_demo(iris_X, threshold=1.0)
    assert result['input_shape'] == result['output_shape']


def test_binarization_values_are_binary(iris_X):
    result = run_binarization_demo(iris_X, threshold=1.0)
    unique = set(result['unique_values'])
    assert unique.issubset({0.0, 1.0})


def test_binarization_threshold_applied_correctly(small_X):
    """Values > threshold should become 1, values <= threshold should become 0."""
    threshold = 1.0
    result = run_binarization_demo(small_X, threshold=threshold)
    X_bin = result['X_binarized']
    expected = (small_X > threshold).astype(float)
    assert np.array_equal(X_bin, expected)


def test_binarization_threshold_zero(iris_X):
    """With threshold=0, all positive values become 1."""
    result = run_binarization_demo(iris_X, threshold=0.0)
    unique = set(result['unique_values'])
    assert unique.issubset({0.0, 1.0})


def test_binarization_threshold_large():
    """With very large threshold, all values become 0."""
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = run_binarization_demo(X, threshold=1000.0)
    assert np.all(result['X_binarized'] == 0.0)


# --- Input validation ---

def test_standardization_requires_2d():
    with pytest.raises(AssertionError):
        run_standardization_demo(np.array([1.0, 2.0, 3.0]))


def test_normalization_requires_2d():
    with pytest.raises(AssertionError):
        run_normalization_demo(np.array([1.0, 2.0, 3.0]))


def test_binarization_requires_2d():
    with pytest.raises(AssertionError):
        run_binarization_demo(np.array([1.0, 2.0, 3.0]))
