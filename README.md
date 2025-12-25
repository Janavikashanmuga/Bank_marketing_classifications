# Finance/Marketing Classification — Bank Marketing (Term Deposit)

## Goal
Predict whether a customer will **subscribe a term deposit** (Yes/No) using client and campaign features.
This is a **supervised binary classification** task.

## Dataset
- OpenML data_id=1558: https://www.openml.org/d/1558
- UCI reference page: https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing

The script downloads the dataset automatically using `sklearn.datasets.fetch_openml` and exports it to:
- `data/bank_marketing.csv`

## What the code does
1. Loads dataset and saves it to CSV
2. Splits data into train/test sets (stratified)
3. Preprocesses data:
   - OneHotEncoding for categorical features
   - Standard scaling for numeric features
4. Trains multiple models and compares them using 5-fold cross-validation:
   - Logistic Regression
   - SVC (RBF)
   - Random Forest
   - Gradient Boosting
5. Selects the best model by ROC-AUC and improves it with GridSearchCV
6. Evaluates on the test set and saves results and plots

## How to run (Windows PowerShell / VS Code)
```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
py bank_marketing_classification.py
```

## Outputs (auto-generated)
- `outputs/cv_results.csv` — CV comparison
- `outputs/final_metrics.json` — test metrics + best params
- `outputs/confusion_matrix.png`
- `outputs/roc_curve.png`
