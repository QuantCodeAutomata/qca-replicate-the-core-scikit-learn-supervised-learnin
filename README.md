# Replicate the Core Scikit-Learn Supervised Learning Workflow

A reproducible Python repository implementing three experiments that replicate the end-to-end scikit-learn supervised learning workflow and preprocessing demonstrations from an OCR-corrupted scikit-learn cheat sheet.

## Experiments

| ID | Title | Key Output |
|----|-------|-----------|
| exp_1 | Core KNN Supervised Workflow (Iris) | Accuracy: **0.9737** |
| exp_2 | Preprocessing Demos: Standardization, Normalization, Binarization | Shape-preserving transforms validated |
| exp_3 | Data Interface & Train/Test Split Claims | Partition integrity and determinism validated |

## Repository Structure

```
.
├── data/               # Data source documentation (Iris is built-in to sklearn)
├── src/                # Core implementation modules
│   ├── exp1_workflow.py        # KNN pipeline with StandardScaler
│   ├── exp2_preprocessing.py   # StandardScaler, Normalizer, Binarizer demos
│   └── exp3_split.py           # train_test_split validation
├── exp/                # Experiment runner scripts
│   ├── run_exp1.py
│   ├── run_exp2.py
│   └── run_exp3.py
├── tests/              # pytest test suite (41 tests)
│   ├── test_exp1.py
│   ├── test_exp2.py
│   └── test_exp3.py
├── results/            # Generated outputs
│   ├── RESULTS.md              # Summary of all findings
│   ├── exp1_results.json
│   ├── exp1_accuracy.png
│   ├── exp2_results.json
│   ├── exp2_preprocessing.png
│   ├── exp3_results.json
│   └── exp3_split.png
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run individual experiments

```bash
python exp/run_exp1.py   # Core KNN workflow
python exp/run_exp2.py   # Preprocessing demonstrations
python exp/run_exp3.py   # Train/test split validation
```

### Run the full test suite

```bash
pytest tests/ -v
```

## Key Design Decisions

### Libraries Used (Context7-confirmed)
- **scikit-learn** — KNeighborsClassifier, StandardScaler, Normalizer, Binarizer, train_test_split, accuracy_score, load_iris
- **matplotlib** — visualizations
- **numpy / pandas** — array operations and optional tabular interface

### OCR Ambiguity Handling
All OCR-derived assumptions are explicitly documented:
- `random_state=32` derived from the main OCR snippet
- `n_neighbors=5` is high-confidence from the document
- `Binarizer(1)` resolved to `threshold=1.0`
- Feature subset ambiguous → defaulted to `all_features` (4 Iris features)
- `train_best_split` OCR corruption → `train_test_split`

See each module's `OCR_ASSUMPTIONS` dictionary and `results/RESULTS.md` for full details.

## Results

| Experiment | Primary Metric | Value |
|------------|---------------|-------|
| exp_1 (KNN, rs=32) | Accuracy | 0.9737 |
| exp_1 (KNN, rs=0) | Accuracy | 0.9737 |
| exp_2 StandardScaler | Zero-mean columns | ✅ |
| exp_2 Normalizer (L2) | Unit row norms | ✅ |
| exp_2 Binarizer (thr=1) | Binary outputs | ✅ |
| exp_3 NumPy split | Partition integrity | ✅ |
| exp_3 Pandas split | Partition integrity | ✅ |

Full details in [`results/RESULTS.md`](results/RESULTS.md).
