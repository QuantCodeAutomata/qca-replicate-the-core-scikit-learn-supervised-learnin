"""
Tests for Experiment 3: Data Interface and Train/Test Split.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
from exp3_split import run_split_demo


def test_split_numpy_partition_sizes_sum_to_total():
    """Train + test must equal 150 (Iris total)."""
    result = run_split_demo(input_format='numpy', random_state=0)
    assert result['n_train'] + result['n_test'] == result['n_total']
    assert result['n_total'] == 150


def test_split_pandas_partition_sizes_sum_to_total():
    result = run_split_demo(input_format='pandas', random_state=0)
    assert result['n_train'] + result['n_test'] == result['n_total']


def test_split_y_train_length_matches_x_train():
    result = run_split_demo(input_format='numpy', random_state=0)
    assert result['y_train_len_matches_x_train'] is True


def test_split_y_test_length_matches_x_test():
    result = run_split_demo(input_format='numpy', random_state=0)
    assert result['y_test_len_matches_x_test'] is True


def test_split_is_deterministic_numpy():
    result = run_split_demo(input_format='numpy', random_state=42)
    assert result['deterministic'] is True


def test_split_is_deterministic_pandas():
    result = run_split_demo(input_format='pandas', random_state=42)
    assert result['deterministic'] is True


def test_split_n_features_equals_four():
    """Iris has 4 features."""
    result = run_split_demo(input_format='numpy', random_state=0)
    assert result['n_features'] == 4


def test_split_different_seeds_same_total():
    """Different random seeds should still produce n_train + n_test == 150."""
    r0 = run_split_demo(random_state=0)
    r32 = run_split_demo(random_state=32)
    assert r0['n_train'] + r0['n_test'] == 150
    assert r32['n_train'] + r32['n_test'] == 150


def test_split_default_test_size_produces_reasonable_test_set():
    """Default test_size=0.25 should yield approximately 37-38 test samples."""
    result = run_split_demo(random_state=0, test_size=0.25)
    # 150 * 0.25 = 37.5, rounds to 38 or 37
    assert 35 <= result['n_test'] <= 40


def test_split_invalid_format_raises():
    with pytest.raises(ValueError):
        run_split_demo(input_format='invalid_format')


def test_split_random_state_32_aligned_with_exp1():
    """random_state=32 should be valid and produce a 150-sample total."""
    result = run_split_demo(input_format='numpy', random_state=32)
    assert result['n_train'] + result['n_test'] == 150
    assert result['deterministic'] is True


def test_split_custom_test_size():
    """Custom test_size=0.3 should yield ~45 test samples."""
    result = run_split_demo(random_state=0, test_size=0.3)
    assert 40 <= result['n_test'] <= 50
