# CST 3170 Machine Learning Coursework: Handwritten Digit Classifier

Student number: M00951628

Classifies handwritten digits (0 to 9) from the UCI Optical Recognition of
Handwritten Digits data set using:

- **1-nearest neighbour** (baseline), Euclidean distance
- **k-nearest neighbour** with Euclidean, Manhattan and cosine distance
  (k = 1, 3, 5, 7)
- **Support vector machine** with an RBF kernel, trained with simplified SMO
  and combined one-vs-one across the 10 digits

All algorithms are written from scratch in Python using only the standard
library (`csv`, `math`, `random`).

## Files

| File | Contents |
|---|---|
| `digit_classifier.py` | All the code |
| `dataSet1.csv`, `dataSet2.csv` | The two data sets (2,810 samples each) |

## How to run

Requires Python 3.8 or later. No packages need installing.

```
python digit_classifier.py
```

Keep the two CSV files in the same folder as the script.

The constants near the top of the file choose what runs:

| Constant | Default | Runs |
|---|---|---|
| `RUN_BASELINE` | `True` | 1-NN two-fold test with confusion matrices |
| `RUN_KNN` | `False` | k-NN table for every distance and k (adds about 10 minutes) |
| `RUN_SVM` | `True` | One-vs-one RBF SVM two-fold test with confusion matrices |

With the defaults, a full run takes about 7 to 8 minutes.

## Results (two-fold test)

| Algorithm | Fold 1 | Fold 2 | Average |
|---|---|---|---|
| 1-NN, Euclidean (baseline) | 2755 / 2810 | 2767 / 2810 | 98.26% |
| SVM, RBF, C = 10, gamma = 0.002 | 2767 / 2810 | 2776 / 2810 | **98.63%** |
