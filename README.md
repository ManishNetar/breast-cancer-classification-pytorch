


# Breast Cancer Classification using PyTorch

This project predicts whether a breast tumour is **Benign** (not cancer) or **Malignant** (cancer) using a neural network built in PyTorch.

## Dataset

Wisconsin Diagnostic Breast Cancer dataset

- 569 patient records
- 30 features (size, shape and texture of cell nuclei)
- 357 Benign and 212 Malignant cases

## Steps

1. **Data Cleaning:** Removed unwanted columns.
2. **Data Split:** 70% train, 15% validation, 15% test.
3. **Scaling:** Scaled features using only the training data to avoid data leakage.
4. **Model Training:** Trained a neural network with Dropout and early stopping.
5. **Threshold Tuning:** Picked the best threshold on validation data to catch more cancer cases.
6. **Evaluation:** Checked precision, recall, F1, ROC-AUC, confusion matrix and 5-fold cross-validation.

## Model

- **Layers:** 30 → 32 → 16 → 1
- **Functions used:** ReLU, BatchNorm, Dropout
- **Loss:** BCEWithLogitsLoss
- **Optimizer:** AdamW

## Results (5-fold cross-validation)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Neural Network | 97.7% | 98.3% | 95.8% | 96.9% | 0.995 |
| Logistic Regression | 97.4% | 98.6% | 94.4% | 96.3% | 0.995 |
| Random Forest | 95.4% | 94.6% | 93.4% | 93.8% | 0.990 |

The neural network and Logistic Regression perform almost the same, so a simple model also works well on this data.

## Tools

Python, PyTorch, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn

## How to Run

```bash
pip install torch pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

Open the notebook and run all cells. Keep `breast_cancer_data.csv` in the same folder.

## Note

This project is for learning purposes only and should not be used for medical diagnosis.
