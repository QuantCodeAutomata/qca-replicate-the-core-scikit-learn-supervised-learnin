# Experiment Results

## Overview

This repository replicates the end-to-end scikit-learn supervised learning workflow and standalone preprocessing demonstrations as implied by an OCR-corrupted scikit-learn cheat sheet. Three independent experiments are implemented.

**scikit-learn version:** 1.5.1  
**Python version:** 3.12  
**Test suite:** 41/41 tests passed

---

## Experiment 1: Core Scikit-Learn Supervised Learning Workflow (Iris / KNN)

**Goal:** Replicate the full supervised pipeline — data loading → train/test split → StandardScaler → KNeighborsClassifier → accuracy evaluation.

### Configuration

| Parameter | Value | Source |
|-----------|-------|--------|
| Dataset | Iris (sklearn built-in) | Specification |
| feature_mode | `all_features` (4 features) | OCR-derived default |
| random_state | 32 | OCR-derived (main snippet) |
| test_size | 0.25 (sklearn default) | Specification |
| Scaler | `StandardScaler` | OCR-confirmed |
| Classifier | `KNeighborsClassifier(n_neighbors=5)` | OCR high-confidence |

### Results

| Run | random_state | n_train | n_test | Accuracy |
|-----|-------------|---------|--------|----------|
| Primary (OCR seed) | 32 | 112 | 38 | **0.9737** |
| Alternative (2nd OCR snippet) | 0 | 112 | 38 | **0.9737** |

**Determinism check:** PASSED — identical outputs on re-run with same seed.

### OCR Assumptions Documented

- `random_state=32` derived from OCR main snippet (may contain corruption)
- feature_mode ambiguous → defaulted to `all_features` (all 4 Iris features)
- Classifier name OCR-corrupted → resolved to `KNeighborsClassifier`
- `n_neighbors=5` is high-confidence from document

### Artifacts
- `results/exp1_results.json` — full JSON metrics
- `results/exp1_accuracy.png` — accuracy bar chart for both random_state runs

---

## Experiment 2: Preprocessing Demonstrations

**Goal:** Demonstrate scikit-learn's `StandardScaler`, `Normalizer`, and `Binarizer` independently on the Iris feature matrix.

### Configuration

| Transformer | Parameter | Value | Source |
|-------------|-----------|-------|--------|
| StandardScaler | — | defaults | scikit-learn default |
| Normalizer | norm | `l2` | scikit-learn default |
| Binarizer | threshold | `1.0` | OCR-derived from `Binarizer(1)` |

### Results

#### Standardization
| Metric | Value |
|--------|-------|
| Input shape | (150, 4) |
| Output shape | (150, 4) |
| Column means post-transform | ≈ 0 (tol 1e-6) ✅ |
| Column stds post-transform | ≈ 1 (tol 1e-6) ✅ |
| Scaler mean (feature 0) | 5.8433 |
| Scaler scale (feature 0) | 0.8253 |

#### Normalization (L2)
| Metric | Value |
|--------|-------|
| Input shape | (150, 4) |
| Output shape | (150, 4) |
| All row norms ≈ 1.0 | ✅ |

#### Binarization (threshold=1.0)
| Metric | Value |
|--------|-------|
| Input shape | (150, 4) |
| Output shape | (150, 4) |
| Unique output values | {0.0, 1.0} ✅ |

### OCR Assumptions Documented

- Input matrix: OCR source shows a synthetic matrix; Iris used as robust alternative
- Binarizer threshold: OCR text `Binarizer(1)` → `threshold=1.0`
- Normalizer norm: OCR silent → scikit-learn default `l2`

### Artifacts
- `results/exp2_results.json` — full JSON metrics
- `results/exp2_preprocessing.png` — three-panel comparison: Original vs. Standardized / Normalized / Binarized

---

## Experiment 3: Data Interface and Train/Test Split

**Goal:** Validate that scikit-learn's `train_test_split` produces structurally correct and deterministic partitions from both NumPy and pandas input formats.

### Configuration

| Parameter | Value | Source |
|-----------|-------|--------|
| Dataset | Iris (150 samples, 4 features) | Specification |
| input_format | `numpy` (baseline) + `pandas` (optional) | Specification |
| random_state (standalone) | 0 | OCR second snippet |
| random_state (exp1-aligned) | 32 | OCR main snippet |
| test_size | 0.25 | sklearn default (unspecified in OCR) |

### Results

| Configuration | Format | n_train | n_test | n_total | Deterministic |
|---------------|--------|---------|--------|---------|---------------|
| Standalone (rs=0) | NumPy | 112 | 38 | 150 | ✅ |
| Standalone (rs=0) | Pandas | 112 | 38 | 150 | ✅ |
| Exp1-aligned (rs=32) | NumPy | 112 | 38 | 150 | ✅ |

**Partition integrity:** n_train + n_test = 150 ✅  
**Shape alignment:** len(y_train) == len(X_train), len(y_test) == len(X_test) ✅  
**pandas compatibility:** numeric dtypes verified, scikit-learn accepts DataFrame/Series ✅

### OCR Assumptions Documented

- `train_best_split` in OCR → resolved to `train_test_split`
- `model, selection` in OCR → resolved to `sklearn.model_selection`
- random_state=0 for standalone demo, random_state=32 for end-to-end alignment
- test_size unspecified → sklearn default (0.25) used

### Artifacts
- `results/exp3_results.json` — full JSON metrics
- `results/exp3_split.png` — stacked bar chart of train/test sizes across configurations

---

## Test Suite Summary

| Module | Tests | Passed | Failed |
|--------|-------|--------|--------|
| test_exp1.py | 12 | 12 | 0 |
| test_exp2.py | 17 | 17 | 0 |
| test_exp3.py | 12 | 12 | 0 |
| **Total** | **41** | **41** | **0** |

---

## Conclusions

1. **Exp 1** confirms that the scikit-learn KNN supervised workflow executes end-to-end with 97.37% accuracy on the Iris holdout set. The workflow is deterministic under fixed random_state and correctly avoids data leakage by fitting the scaler on training data only.

2. **Exp 2** confirms that StandardScaler, Normalizer, and Binarizer all produce correctly shaped outputs with validated mathematical properties (zero-mean/unit-variance, unit L2 row norms, binary {0, 1} outputs).

3. **Exp 3** confirms that `train_test_split` produces structurally valid, deterministic partitions from both NumPy arrays and pandas DataFrame/Series inputs, with correct shape alignment between features and labels.

All OCR-derived assumptions are explicitly documented in each module's `OCR_ASSUMPTIONS` dictionary and in this report.
