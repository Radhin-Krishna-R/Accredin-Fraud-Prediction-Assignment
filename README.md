#  Accredin Fraud Prediction Assignment

This repository presents a structured approach to a recruitment assignment provided by **Accredin** for the position of **Data Scientist**.

>  **Note:** This repository contains a **partial solution only**. I’ve intentionally withheld the full implementation to discourage blind replication and ensure the evaluation process remains thoughtful and merit-based.

---

##  Problem Statement

The objective is to build a machine learning model that can detect fraudulent financial transactions from a large, highly imbalanced dataset. The challenge lies in identifying rare fraud cases without being overwhelmed by the dominant legitimate class.

---

##  Project Structure
Accredin-Fraud-Prediction-Assignment/
│
├── data/                   # Placeholder for raw and processed data
├── notebooks/              # Jupyter notebooks with exploratory analysis and modeling
├── models/                 # Saved models (excluded from public repo)
├── utils/                  # Helper functions and preprocessing scripts
├── README.md               # Project overview and documentation
└── requirements.txt        # Python dependencies

---

## ⚙️ Techniques & Workflow

### 🔍 Data Preprocessing
- Dropped high-cardinality identifiers (`nameOrig`, `nameDest`)
- Encoded categorical features (`type`) using `LabelEncoder`

### ⚖️ Class Imbalance Handling
- Applied **SMOTE** post train-test split to avoid leakage
- Experimented with **SMOTE-ENN** for noise reduction

### 🧪 Modeling
- Trained:
  - `RandomForestClassifier` with `RandomizedSearchCV`
  - `GradientBoostingClassifier` with early stopping
- Evaluated using precision, recall, F1-score, and ROC-AUC

### 📈 Evaluation Focus
- Prioritized **recall** for the fraud class to minimize false negatives
- Used stratified splits and confusion matrices for validation

---

## 📊 Results Summary

| Model               | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | ROC-AUC |
|--------------------|-------------------|----------------|------------------|---------|
| Random Forest       | 0.96              | 0.85           | 0.90             | 0.89    |
| Gradient Boosting   | 0.96              | 0.85           | 0.90             | 0.89    |

> Accuracy was misleading due to class imbalance. **Recall** was the key metric for fraud detection.

---

## 🧮 Computational Constraints

- Original dataset: ~3.4 million rows
- After SMOTE: ~12 million rows
- Faced `MemoryError` during `GridSearchCV`:

  - Mitigation strategies:
- Subsampled 500,000 rows for tuning
- Switched to `RandomizedSearchCV`
- Converted data to `float32` to reduce memory usage

---

## 🙋 Author

**Radhin Krishna**  
Data Scientist | Python & SQL Expert | Statistician
📄 Resume available upon request


## 📦 Requirements

To install dependencies:

```bash
pip install -r requirements.txt



