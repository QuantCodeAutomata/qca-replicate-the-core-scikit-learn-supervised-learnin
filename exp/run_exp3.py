"""
Experiment 3 runner: Data Interface and Train/Test Split Demonstration.
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn import __version__ as sklearn_version
from exp3_split import run_split_demo, OCR_ASSUMPTIONS_EXP3

def main():
    print(f"scikit-learn version: {sklearn_version}")
    print("=" * 60)
    print("EXP 3: Data Interface and Train/Test Split")
    print("=" * 60)

    # Run with numpy format (baseline)
    print("\n--- NumPy input format (random_state=0) ---")
    numpy_result = run_split_demo(input_format='numpy', random_state=0)
    print(f"  n_total:    {numpy_result['n_total']}")
    print(f"  n_train:    {numpy_result['n_train']}")
    print(f"  n_test:     {numpy_result['n_test']}")
    print(f"  n_features: {numpy_result['n_features']}")
    print(f"  x_dtype:    {numpy_result['x_dtype_info']}")
    print(f"  y_dtype:    {numpy_result['y_dtype_info']}")
    print(f"  Train+Test == Total: {numpy_result['train_plus_test_equals_total']}")
    print(f"  Deterministic:       {numpy_result['deterministic']}")

    # Run with pandas format
    print("\n--- Pandas input format (random_state=0) ---")
    pandas_result = run_split_demo(input_format='pandas', random_state=0)
    print(f"  n_total:    {pandas_result['n_total']}")
    print(f"  n_train:    {pandas_result['n_train']}")
    print(f"  n_test:     {pandas_result['n_test']}")
    print(f"  Deterministic:       {pandas_result['deterministic']}")

    # Run aligned to end-to-end example (random_state=32)
    print("\n--- Aligned with exp_1 (random_state=32) ---")
    exp1_aligned = run_split_demo(input_format='numpy', random_state=32)
    print(f"  n_train={exp1_aligned['n_train']}, n_test={exp1_aligned['n_test']}")
    print(f"  Deterministic: {exp1_aligned['deterministic']}")

    # OCR assumptions
    print("\nOCR Assumptions:")
    for k, v in OCR_ASSUMPTIONS_EXP3.items():
        print(f"  {k}: {v}")

    # Save results
    os.makedirs('../results', exist_ok=True)
    results_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'exp3_results.json')
    out = {
        "numpy_format": {k: v for k, v in numpy_result.items() if k != 'x_dtype_info'},
        "pandas_format": {k: v for k, v in pandas_result.items() if k != 'x_dtype_info'},
        "exp1_aligned_random_state_32": {k: v for k, v in exp1_aligned.items() if k != 'x_dtype_info'},
        "ocr_assumptions": OCR_ASSUMPTIONS_EXP3,
        "sklearn_version": sklearn_version,
    }
    with open(results_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Visualisation: partition size bar chart
    fig, ax = plt.subplots(figsize=(8, 4))
    runs = [
        ('NumPy rs=0', numpy_result),
        ('Pandas rs=0', pandas_result),
        ('NumPy rs=32', exp1_aligned),
    ]
    x_positions = range(len(runs))
    train_sizes = [r['n_train'] for _, r in runs]
    test_sizes = [r['n_test'] for _, r in runs]
    labels = [label for label, _ in runs]

    bars1 = ax.bar(x_positions, train_sizes, label='Train', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x_positions, test_sizes, bottom=train_sizes, label='Test', color='orange', alpha=0.8)
    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(labels)
    ax.set_ylabel('Number of samples')
    ax.set_title('Exp 3: Train/Test Split Sizes Across Configurations')
    ax.legend()
    ax.axhline(y=150, color='gray', linestyle='--', alpha=0.5, label='Total=150')
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'exp3_split.png')
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot saved to {plot_path}")

    return {'numpy': numpy_result, 'pandas': pandas_result, 'exp1_aligned': exp1_aligned}

if __name__ == '__main__':
    main()
