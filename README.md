# Trust-Weighted Machine Learning and UTAUT Framework for Predicting MFA Adoption

<img width="761" height="317" alt="Screenshot 2026-12-18 at 02 34 32" src="https://github.com/user-attachments/assets/a4ea3310-d53b-454e-8a7e-18b82e1aabcb" />

## 1. Overview

This repository implements a Trust-Weighted Machine Learning and UTAUT framework for predicting Multi-Factor Authentication (MFA) adoption in financial services, using FinScope Uganda 2023 data and supplementary synthetic data.

The framework integrates UTAUT constructs, NIST security principles, trust quantification and machine learning.

## 2. Repository Files

| File | Description |
|---|---|
| `trust_mfa_pipeline.py` | Implements data preparation, feature engineering, trust quantification, trust integration, model training and evaluation. |
| `compare_strategies.py` | Compares conventional and trust-weighted machine learning strategies to assess predictive performance. |

## 3. Requirements

- Python 3.10+
- pandas, numpy
- scikit-learn
- XGBoost
- imbalanced-learn
- matplotlib, seaborn
- SHAP

Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn shap
```

## 4. Execution Instructions

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Run the main trust-weighted pipeline:

```bash
python trust_mfa_pipeline.py
```

Run the strategy comparison:

```bash
python compare_strategies.py
```

Ensure the required datasets are available in the paths specified in the Python scripts.

## 5. Expected Outputs

The implementation supports:

- Data preparation and UTAUT feature engineering.
- Trust quantification and integration.
- Logistic Regression, Random Forest, Gradient Boosting and XGBoost.
- Conventional versus trust-weighted model comparison.
- Evaluation using Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC and PR-AUC.

## 6. Reproducibility

Researchers should use the same dataset, preprocessing procedures, model configurations and random seeds to reproduce the reported findings. Consult the Python scripts for the implementation details.
