"""
Exp 3: Scikit-Learn Data Interface and Train/Test Split Demonstration.
Validates accepted input formats and train_test_split correctness.
# Using scikit-learn train_test_split — Context7 confirmed
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, Tuple, Union

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OCR_ASSUMPTIONS_EXP3 = {
    "random_state_standalone": "OCR suggests random_state=0 for standalone split snippet.",
    "random_state_end_to_end": "OCR suggests random_state=32 for end-to-end example.",
    "test_size": "test_size not clearly specified in OCR; sklearn default (0.25) used.",
    "train_test_split_name": "OCR corruption 'train_best_split' resolved to 'train_test_split'.",
    "model_selection_module": "OCR corruption 'model_selection->model_selection' confirmed as sklearn.model_selection.",
}


def run_split_demo(
    input_format: str = 'numpy',
    random_state: int = 0,
    test_size: float = 0.25,
) -> Dict[str, Any]:
    """
    Demonstrate train_test_split on Iris data in numpy or pandas format.

    Methodology per exp_3:
    1. Load Iris dataset
    2. Optionally convert to pandas
    3. Apply train_test_split
    4. Validate partition shapes and alignment
    5. Validate deterministic behavior under fixed random_state

    Parameters
    ----------
    input_format : str
        'numpy' uses NumPy ndarray (baseline). 'pandas' converts to DataFrame/Series.
    random_state : int
        Random seed for train_test_split. OCR-derived default: 0 for standalone demo.
    test_size : float
        Test fraction. sklearn default: 0.25.

    Returns
    -------
    dict with partition shapes, row counts, dtype info, and validation flags.
    """
    iris = load_iris()
    X_raw: np.ndarray = iris.data
    y_raw: np.ndarray = iris.target
    n_total = len(X_raw)

    if input_format == 'numpy':
        X: Union[np.ndarray, pd.DataFrame] = X_raw
        y: Union[np.ndarray, pd.Series] = y_raw
        x_dtype_info = str(X.dtype)
        y_dtype_info = str(y.dtype)
    elif input_format == 'pandas':
        X = pd.DataFrame(X_raw, columns=iris.feature_names)
        y = pd.Series(y_raw, name='target')
        # Verify numeric dtype
        assert all(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns), \
            "All DataFrame columns must be numeric."
        assert pd.api.types.is_numeric_dtype(y), "Target Series must be numeric."
        x_dtype_info = str(X.dtypes.to_dict())
        y_dtype_info = str(y.dtype)
    else:
        raise ValueError(f"Unknown input_format: {input_format}")

    assert len(X) == len(y), "X and y must have equal length."
    logger.info(f"Input: format={input_format}, n_total={n_total}, n_features={X_raw.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    n_train = len(X_train)
    n_test = len(X_test)

    # Validate partition sizes
    assert n_train + n_test == n_total, \
        f"Partition sizes must sum to total: {n_train} + {n_test} != {n_total}"
    assert len(y_train) == n_train, "y_train length must match X_train rows."
    assert len(y_test) == n_test, "y_test length must match X_test rows."

    logger.info(f"Split: n_train={n_train}, n_test={n_test}, random_state={random_state}")

    # Determinism check: re-run with same seed and verify same indices
    X_train2, X_test2, y_train2, y_test2 = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    if input_format == 'numpy':
        deterministic = np.array_equal(y_train, y_train2) and np.array_equal(y_test, y_test2)
    else:
        deterministic = y_train.equals(y_train2) and y_test.equals(y_test2)
    assert deterministic, "train_test_split must be deterministic under fixed random_state."
    logger.info(f"Determinism check: {deterministic}")

    return {
        "input_format": input_format,
        "random_state": random_state,
        "test_size": test_size,
        "n_total": n_total,
        "n_train": n_train,
        "n_test": n_test,
        "n_features": X_raw.shape[1],
        "x_dtype_info": x_dtype_info,
        "y_dtype_info": y_dtype_info,
        "deterministic": deterministic,
        "train_plus_test_equals_total": (n_train + n_test == n_total),
        "y_train_len_matches_x_train": (len(y_train) == n_train),
        "y_test_len_matches_x_test": (len(y_test) == n_test),
    }
