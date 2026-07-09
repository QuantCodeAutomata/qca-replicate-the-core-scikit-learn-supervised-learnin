"""
Exp 1: Core Scikit-Learn Supervised Learning Workflow on the Iris Dataset.
# Using scikit-learn KNeighborsClassifier, StandardScaler — Context7 confirmed
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import json
import logging
from typing import Dict, Any, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OCR_ASSUMPTIONS = {
    "random_state": "OCR text suggests random_state=32 in main snippet; used as default.",
    "feature_mode": "OCR source ambiguous on feature subset; default='all_features' uses all 4 Iris features.",
    "classifier": "OCR-corrupted classifier name resolved to KNeighborsClassifier(n_neighbors=5).",
    "n_neighbors": "n_neighbors=5 is high-confidence from OCR document.",
    "scaler": "StandardScaler identified from OCR context.",
}

def run_core_iris_workflow(
    feature_mode: str = 'all_features',
    random_state: int = 32,
    test_size: float = 0.25,
    n_neighbors: int = 5,
) -> Dict[str, Any]:
    """
    Run the end-to-end supervised learning workflow on the Iris dataset.

    Steps (per methodology):
    1. Load Iris dataset
    2. Select features (configurable via feature_mode)
    3. Train/test split with fixed random_state
    4. Fit StandardScaler on training data only
    5. Transform train and test sets
    6. Fit KNeighborsClassifier on scaled training data
    7. Predict on scaled test data
    8. Compute accuracy_score

    Parameters
    ----------
    feature_mode : str
         'all_features' uses all 4 Iris features (default).
         'first_two' uses only the first 2 features (alternative if PDF confirms subset).
    random_state : int
        Random seed for train_test_split. OCR-derived default: 32.
    test_size : float
        Fraction of data for test set. sklearn default: 0.25.
    n_neighbors : int
        Number of neighbors for KNN. High-confidence: 5.

    Returns
    -------
    dict with keys: accuracy, n_train, n_test, n_features, random_state,
                    scaler_type, classifier_settings, ocr_assumptions, y_pred.
    """
    # Step 1-2: Load dataset and select features
    iris = load_iris()
    X: np.ndarray = iris.data
    y: np.ndarray = iris.target

    if feature_mode == 'first_two':
        X = X[:, :2]
        logger.info("feature_mode='first_two': using columns 0 and 1 only.")
    elif feature_mode == 'all_features':
        pass  # use all 4 features
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode}")

    assert len(X) == len(y), "X and y must have equal length."
    n_features = X.shape[1]
    logger.info(f"Dataset: X.shape={X.shape}, y.shape={y.shape}")

    # Step 3: Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(f"Split: n_train={len(X_train)}, n_test={len(X_test)}, random_state={random_state}")

    # Steps 4-7: Scale only on train, apply to both
    scaler = StandardScaler()
    scaler.fit(X_train)  # fit on training data ONLY — avoids data leakage
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Validate consistent column counts
    assert X_train_scaled.shape[1] == X_test_scaled.shape[1], "Scaled train/test column mismatch."

    # Step 8: Fit classifier and predict
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    assert len(y_pred) == len(y_test), "Prediction length must match test label length."

    # Step 9: Evaluate
    accuracy = float(accuracy_score(y_test, y_pred))
    assert 0.0 <= accuracy <= 1.0, "Accuracy must be in [0, 1]."
    logger.info(f"Accuracy: {accuracy:.4f}")

    return {
        "accuracy": accuracy,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(n_features),
        "random_state": random_state,
        "test_size": test_size,
        "scaler_type": "StandardScaler",
        "classifier_settings": {"type": "KNeighborsClassifier", "n_neighbors": n_neighbors},
        "feature_mode": feature_mode,
        "ocr_assumptions": OCR_ASSUMPTIONS,
        "y_pred": y_pred.tolist(),
        "y_test": y_test.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def validate_determinism(config: Optional[Dict[str, Any]] = None) -> bool:
    """
    Validate that the workflow is deterministic under a fixed random_state.
    Runs the pipeline twice and checks identical outputs.
    """
    if config is None:
        config = {}
    result1 = run_core_iris_workflow(**config)
    result2 = run_core_iris_workflow(**config)
    identical = (result1["y_pred"] == result2["y_pred"] and
                 result1["accuracy"] == result2["accuracy"])
    logger.info(f"Determinism check passed: {identical}")
    return identical
