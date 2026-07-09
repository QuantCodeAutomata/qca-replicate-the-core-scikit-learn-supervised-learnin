"""
Experiment 1 runner: Core Scikit-Learn Supervised Learning Workflow.
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn import __version__ as sklearn_version
from exp1_workflow import run_core_iris_workflow, validate_determinism, OCR_ASSUMPTIONS

def main():
    print(f"scikit-learn version: {sklearn_version}")
    print("=" * 60)
    print("EXP 1: Core Iris Supervised Learning Workflow")
    print("=" * 60)

    # Primary replication run (OCR-derived: random_state=32)
    result = run_core_iris_workflow(
        feature_mode='all_features',
        random_state=32,
        test_size=0.25,
        n_neighbors=5,
    )

    print(f"\nResults:")
    print(f"  Accuracy:      {result['accuracy']:.4f}")
    print(f"  n_train:       {result['n_train']}")
    print(f"  n_test:        {result['n_test']}")
    print(f"  n_features:    {result['n_features']}")
    print(f"  random_state:  {result['random_state']}")
    print(f"  Scaler:        {result['scaler_type']}")
    print(f"  Classifier:    {result['classifier_settings']}")
    print(f"  feature_mode:  {result['feature_mode']}")

    # OCR assumptions log
    print("\nOCR Assumptions:")
    for k, v in OCR_ASSUMPTIONS.items():
        print(f"  {k}: {v}")

    # Determinism check
    is_deterministic = validate_determinism({
        'feature_mode': 'all_features',
        'random_state': 32,
        'test_size': 0.25,
        'n_neighbors': 5,
    })
    print(f"\nDeterminism check: {'PASSED' if is_deterministic else 'FAILED'}")

    # Alternative run with random_state=0 (second OCR snippet)
    result_alt = run_core_iris_workflow(
        feature_mode='all_features',
        random_state=0,
        test_size=0.25,
        n_neighbors=5,
    )
    print(f"\nAlternative run (random_state=0): Accuracy={result_alt['accuracy']:.4f}")

    # Save JSON results
    os.makedirs('../results', exist_ok=True)
    results_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'exp1_results.json')
    out = {
        "primary": {k: v for k, v in result.items() if k not in ('y_pred', 'y_test', 'scaler_mean', 'scaler_scale', 'ocr_assumptions')},
        "alternative_random_state_0": {k: v for k, v in result_alt.items() if k not in ('y_pred', 'y_test', 'scaler_mean', 'scaler_scale', 'ocr_assumptions')},
        "determinism_check": is_deterministic,
        "ocr_assumptions": OCR_ASSUMPTIONS,
        "sklearn_version": sklearn_version,
    }
    with open(results_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Visualisation: bar chart of accuracy
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ['random_state=32 (primary)', 'random_state=0 (alternative)']
    accuracies = [result['accuracy'], result_alt['accuracy']]
    bars = ax.bar(labels, accuracies, color=['steelblue', 'orange'], alpha=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Accuracy')
    ax.set_title('Exp 1: KNN Classifier Accuracy on Iris Test Set')
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.01, f'{acc:.4f}', ha='center', va='bottom', fontsize=11)
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'exp1_accuracy.png')
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot saved to {plot_path}")

    return result

if __name__ == '__main__':
    main()
