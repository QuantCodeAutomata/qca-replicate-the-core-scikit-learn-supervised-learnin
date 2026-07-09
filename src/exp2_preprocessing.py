"""
Exp 2: Standalone Scikit-Learn Preprocessing Demonstrations.
Standardization, Normalization, and Binarization on the Iris dataset.
# Using scikit-learn StandardScaler, Normalizer, Binarizer — Context7 confirmed
"""
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, Normalizer, Binarizer
import numpy as np
import logging
from typing import Dict, Any, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OCR_ASSUMPTIONS_EXP2 = {
    "input_matrix": "OCR source shows synthetic matrix; using Iris feature matrix as robust alternative.",
    "binarizer_threshold": "OCR text suggests Binarizer(1); using threshold=1.0 as OCR-derived default.",
    "normalizer_norm": "Default norm='l2' used as per scikit-learn default; OCR does not specify alternative.",
}


def run_standardization_demo(X: np.ndarray) -> Dict[str, Any]:
    """
    Demonstrate StandardScaler fit/transform workflow.

    Fits the scaler on X, transforms X, and returns transformed array
    plus metadata (mean_, scale_).

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Input numeric feature matrix.

    Returns
    -------
    dict with keys: X_standardized, scaler_mean, scaler_scale,
                    input_shape, output_shape, transformer.
    """
    assert X.ndim == 2, "X must be a 2D array."
    scaler = StandardScaler()
    scaler.fit(X)  # learns mean and std from X
    X_standardized: np.ndarray = scaler.transform(X)

    # Validation: on the fit sample, columns should be approx zero-mean and unit variance
    col_means = X_standardized.mean(axis=0)
    col_stds = X_standardized.std(axis=0)
    assert np.allclose(col_means, 0, atol=1e-6), f"Post-standardization means not near 0: {col_means}"
    assert np.allclose(col_stds, 1, atol=1e-6), f"Post-standardization stds not near 1: {col_stds}"

    logger.info(f"Standardization: input_shape={X.shape}, output_shape={X_standardized.shape}")
    logger.info(f"  Column means (should be ~0): {col_means.round(6)}")
    logger.info(f"  Column stds  (should be ~1): {col_stds.round(6)}")

    return {
        "X_standardized": X_standardized,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "input_shape": X.shape,
        "output_shape": X_standardized.shape,
        "transformer": "StandardScaler",
    }


def run_normalization_demo(X: np.ndarray, norm: str = 'l2') -> Dict[str, Any]:
    """
    Demonstrate Normalizer fit/transform workflow.

    Normalizer is stateless (fit does nothing); still demonstrates
    the unified fit/transform API as shown in the cheat sheet.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Input numeric feature matrix.
    norm : str
        Norm type, default 'l2'. Normalizer normalizes each sample row.

    Returns
    -------
    dict with keys: X_normalized, row_norms_sample, input_shape, output_shape, transformer.
    """
    assert X.ndim == 2, "X must be a 2D array."
    normalizer = Normalizer(norm=norm)
    normalizer.fit(X)  # stateless; included for API demonstration
    X_normalized: np.ndarray = normalizer.transform(X)

    # Validation: each non-zero row must have unit norm
    row_norms = np.linalg.norm(X_normalized, ord=2, axis=1)
    nonzero_mask = np.linalg.norm(X, ord=2, axis=1) > 0
    assert np.allclose(row_norms[nonzero_mask], 1.0, atol=1e-6), \
        "Non-zero rows must have unit L2 norm after normalization."

    logger.info(f"Normalization: input_shape={X.shape}, output_shape={X_normalized.shape}")
    logger.info(f"  Row norms sample (should be 1): {row_norms[:5].round(6)}")

    return {
        "X_normalized": X_normalized,
        "row_norms_sample": row_norms[:10].tolist(),
        "input_shape": X.shape,
        "output_shape": X_normalized.shape,
        "transformer": f"Normalizer(norm='{norm}')",
        "norm": norm,
    }


def run_binarization_demo(X: np.ndarray, threshold: float = 1.0) -> Dict[str, Any]:
    """
    Demonstrate Binarizer transform workflow.

    Binarizer is stateless. Threshold=1.0 is OCR-derived from 'Binarizer(1)' in source.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Input numeric feature matrix.
    threshold : float
        Binarization threshold. OCR-derived default: 1.0.

    Returns
    -------
    dict with keys: X_binarized, threshold, unique_values, input_shape, output_shape, transformer.
    """
    assert X.ndim == 2, "X must be a 2D array."
    binarizer = Binarizer(threshold=threshold)
    binarizer.fit(X)  # stateless; no-op; included for API consistency
    X_binarized: np.ndarray = binarizer.transform(X)

    # Validation: all values must be 0 or 1
    unique_vals = np.unique(X_binarized)
    assert set(unique_vals).issubset({0.0, 1.0}), f"Binarized values must be in {{0, 1}}: {unique_vals}"

    logger.info(f"Binarization: threshold={threshold}, input_shape={X.shape}, output_shape={X_binarized.shape}")
    logger.info(f"  Unique values: {unique_vals}")

    return {
        "X_binarized": X_binarized,
        "threshold": threshold,
        "unique_values": unique_vals.tolist(),
        "input_shape": X.shape,
        "output_shape": X_binarized.shape,
        "transformer": f"Binarizer(threshold={threshold})",
    }
