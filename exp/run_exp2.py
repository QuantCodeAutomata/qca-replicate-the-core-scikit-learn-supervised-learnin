"""
Experiment 2 runner: Preprocessing Demonstrations.
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn import __version__ as sklearn_version
from exp2_preprocessing import (
    run_standardization_demo, run_normalization_demo, run_binarization_demo,
    OCR_ASSUMPTIONS_EXP2
)

def main():
    print(f"scikit-learn version: {sklearn_version}")
    print("=" * 60)
    print("EXP 2: Preprocessing Demonstrations")
    print("=" * 60)

    iris = load_iris()
    X = iris.data  # shape (150, 4)
    print(f"Input matrix: X.shape={X.shape}")
    print(f"Sample rows (first 3):\n{X[:3]}")

    # --- Standardization ---
    print("\n--- Standardization ---")
    std_result = run_standardization_demo(X)
    print(f"  Input shape:  {std_result['input_shape']}")
    print(f"  Output shape: {std_result['output_shape']}")
    print(f"  Scaler mean:  {[f'{v:.4f}' for v in std_result['scaler_mean']]}")
    print(f"  Scaler scale: {[f'{v:.4f}' for v in std_result['scaler_scale']]}")
    print(f"  Sample transformed (first 3 rows):\n{std_result['X_standardized'][:3].round(4)}")

    # --- Normalization ---
    print("\n--- Normalization ---")
    norm_result = run_normalization_demo(X)
    print(f"  Input shape:  {norm_result['input_shape']}")
    print(f"  Output shape: {norm_result['output_shape']}")
    print(f"  Row norms (first 5, should be 1): {norm_result['row_norms_sample'][:5]}")
    print(f"  Sample transformed (first 3 rows):\n{norm_result['X_normalized'][:3].round(4)}")

    # --- Binarization ---
    print("\n--- Binarization (threshold=1.0, OCR-derived) ---")
    bin_result = run_binarization_demo(X, threshold=1.0)
    print(f"  Input shape:   {bin_result['input_shape']}")
    print(f"  Output shape:  {bin_result['output_shape']}")
    print(f"  Threshold:     {bin_result['threshold']}")
    print(f"  Unique values: {bin_result['unique_values']}")
    print(f"  Sample transformed (first 3 rows):\n{bin_result['X_binarized'][:3]}")

    # OCR assumptions
    print("\nOCR Assumptions:")
    for k, v in OCR_ASSUMPTIONS_EXP2.items():
        print(f"  {k}: {v}")

    # Save results
    os.makedirs('../results', exist_ok=True)
    results_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'exp2_results.json')
    out = {
        "standardization": {
            "input_shape": list(std_result['input_shape']),
            "output_shape": list(std_result['output_shape']),
            "scaler_mean": std_result['scaler_mean'],
            "scaler_scale": std_result['scaler_scale'],
        },
        "normalization": {
            "input_shape": list(norm_result['input_shape']),
            "output_shape": list(norm_result['output_shape']),
            "norm": norm_result['norm'],
            "row_norms_sample": norm_result['row_norms_sample'],
        },
        "binarization": {
            "input_shape": list(bin_result['input_shape']),
            "output_shape": list(bin_result['output_shape']),
            "threshold": bin_result['threshold'],
            "unique_values": bin_result['unique_values'],
        },
        "ocr_assumptions": OCR_ASSUMPTIONS_EXP2,
        "sklearn_version": sklearn_version,
    }
    with open(results_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Visualisation: compare original vs. transformed (first feature, first 30 samples)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    n = 30
    feature_idx = 0
    feature_name = iris.feature_names[feature_idx]

    axes[0].plot(X[:n, feature_idx], label='Original', color='steelblue')
    axes[0].plot(std_result['X_standardized'][:n, feature_idx], label='Standardized', color='orange', linestyle='--')
    axes[0].set_title(f'Standardization\n({feature_name})')
    axes[0].set_xlabel('Sample index')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(X[:n, feature_idx], label='Original', color='steelblue')
    axes[1].plot(norm_result['X_normalized'][:n, feature_idx], label='Normalized (L2)', color='green', linestyle='--')
    axes[1].set_title(f'Normalization\n({feature_name})')
    axes[1].set_xlabel('Sample index')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(X[:n, feature_idx], label='Original', color='steelblue')
    axes[2].plot(bin_result['X_binarized'][:n, feature_idx], label='Binarized (thr=1)', color='red', linestyle='--')
    axes[2].set_title(f'Binarization (threshold=1.0)\n({feature_name})')
    axes[2].set_xlabel('Sample index')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle('Exp 2: Preprocessing Transformations on Iris Feature 0', fontsize=13, y=1.02)
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'exp2_preprocessing.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {plot_path}")

    return {
        "standardization": std_result,
        "normalization": norm_result,
        "binarization": bin_result,
    }

if __name__ == '__main__':
    main()
