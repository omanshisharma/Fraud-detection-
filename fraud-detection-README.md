# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using supervised classification models trained on real-world financial data.

---

## Problem Statement

Credit card fraud causes billions in losses annually. Traditional rule-based systems struggle with evolving fraud patterns. This project applies machine learning to classify transactions as fraudulent or legitimate with high precision, minimising false negatives that lead to financial loss.

---

## Models Used

| Model | Description |
|---|---|
| Logistic Regression | Baseline linear classifier with probability calibration |
| Random Forest | Ensemble method robust to noisy features |
| Support Vector Machine (SVM) | Effective for high-dimensional, imbalanced classification |

---

## Results

| Metric | Score |
|---|---|
| Precision | **95%** |
| Technique | Feature selection + hyperparameter tuning |
| Imbalance Handling | SMOTE / class weighting *(update with your actual method)* |

> ⚑ Add your Recall, F1-score, and AUC-ROC scores here — pull from your confusion matrix output.

---

## Key Steps

1. **Data Loading & EDA** — explored class imbalance, feature distributions, and correlation patterns
2. **Preprocessing** — handled missing values, scaled numerical features, encoded categoricals
3. **Feature Selection** — identified top predictors using feature importance and correlation thresholds
4. **Model Training** — trained and cross-validated all three classifiers
5. **Hyperparameter Tuning** — used GridSearchCV / RandomSearchCV to optimise model performance
6. **Evaluation** — assessed using precision, recall, F1-score, confusion matrix, and ROC-AUC

---

## Tech Stack

- **Language:** Python
- **Libraries:** Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Imbalanced-learn
- **Environment:** Jupyter Notebook

---

## Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 492 fraudulent (0.17% fraud rate)
- **Features:** 30 anonymised numerical features (PCA-transformed) + Amount + Time

> ⚑ If you used a different dataset, update the source link and description above.

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/omanshisharma/credit-card-fraud-detection
cd credit-card-fraud-detection

# Install dependencies
pip install -r requirements.txt

# Launch notebook
jupyter notebook fraud_detection.ipynb
```

---

## Project Structure

```
credit-card-fraud-detection/
│
├── data/                  # Raw and processed data (add .gitignore for large files)
├── notebooks/
│   └── fraud_detection.ipynb
├── models/                # Saved model files (.pkl)
├── requirements.txt
└── README.md
```

---

## Author

**Omanshi Sharma** — [LinkedIn](https://linkedin.com/in/omanshi-sharma) · [GitHub](https://github.com/omanshisharma)
