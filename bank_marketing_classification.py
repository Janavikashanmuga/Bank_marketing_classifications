"""
Finance/Marketing | Classification - Bank Marketing (Term Deposit Subscription)
Goal: Predict whether a client subscribes a term deposit (yes/no).

Process (same as your regression assignment):
- Load dataset from OpenML (data_id=1558)
- Save dataset to data/bank_marketing.csv
- Train multiple models with cross-validation
- Pick best by ROC-AUC and tune with GridSearchCV
- Evaluate on test set (accuracy, F1, ROC-AUC) + save plots + metrics

Run (Windows PowerShell):
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
py bank_marketing_classification.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, RocCurveDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC


def ensure_dirs() -> None:
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)


def save_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def pick_target_column(df: pd.DataFrame) -> str:
    """
    OpenML versions sometimes name the target differently.
    Common names: 'y', 'deposit', 'Class', 'class', 'target'
    """
    candidates = ["y", "deposit", "Class", "class", "target"]
    for c in candidates:
        if c in df.columns:
            return c

    # Fallback: try last column if it looks like a label
    last = df.columns[-1]
    if df[last].nunique() <= 10:
        return last

    raise ValueError(
        "Could not find target column automatically. "
        f"Columns are: {list(df.columns)}"
    )


def to_binary_target(y: pd.Series) -> pd.Series:
    """
    Convert target to 0/1 safely.
    Common labels: 'yes'/'no'. We'll map yes->1 else->0.
    If already numeric, cast to int.
    """
    if y.dtype == object or str(y.dtype).startswith("category"):
        y_str = y.astype(str).str.lower().str.strip()
        return (y_str == "yes").astype(int)
    return y.astype(int)


def main() -> None:
    ensure_dirs()

    # 1) Load dataset from OpenML (data_id=1558)
    # Dataset page: https://www.openml.org/d/1558
    ds = fetch_openml(data_id=1558, as_frame=True)
    df = ds.frame.copy()

    print("Dataset loaded from OpenML (data_id=1558).")
    print("Shape:", df.shape)

    # 2) Separate target
    target_col = pick_target_column(df)
    y_raw = df[target_col]
    X = df.drop(columns=[target_col])
    y = to_binary_target(y_raw)

    print("Target column:", target_col)
    print("Class balance:\n", y.value_counts(), "\n")

    # 3) Save dataset to CSV for GitHub submission
    out_df = X.copy()
    out_df["target"] = y
    csv_path = os.path.join("data", "bank_marketing.csv")
    out_df.to_csv(csv_path, index=False)
    print(f"Saved dataset to: {csv_path}\n")

    # 4) Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 5) Preprocessing
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ],
        remainder="drop"
    )

    # 6) Multiple models
    models = {
        "LogReg": Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42))
        ]),
        "SVC_RBF": Pipeline([
            ("prep", preprocessor),
            ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42))
        ]),
        "RandomForest": Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1, class_weight="balanced"))
        ]),
        "GradientBoosting": Pipeline([
            ("prep", preprocessor),
            ("clf", GradientBoostingClassifier(random_state=42))
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}

    rows = []
    for name, model in models.items():
        out = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "model": name,
            "cv_accuracy_mean": float(out["test_accuracy"].mean()),
            "cv_f1_mean": float(out["test_f1"].mean()),
            "cv_roc_auc_mean": float(out["test_roc_auc"].mean())
        })

    results_df = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False)
    print("Cross-validated model comparison (sorted by ROC-AUC):")
    print(results_df.to_string(index=False), "\n")
    results_df.to_csv(os.path.join("outputs", "cv_results.csv"), index=False)

    best_name = str(results_df.iloc[0]["model"])
    best_baseline = models[best_name]
    print(f"Best baseline model: {best_name}\n")

    # 7) Improve performance with tuning
    if best_name == "SVC_RBF":
        param_grid = {
            "clf__C": [0.5, 1, 5, 10],
            "clf__gamma": ["scale", 0.01, 0.1, 1]
        }
    elif best_name == "RandomForest":
        param_grid = {
            "clf__n_estimators": [300, 500],
            "clf__max_depth": [None, 10, 20],
            "clf__min_samples_split": [2, 5],
            "clf__min_samples_leaf": [1, 2]
        }
    elif best_name == "LogReg":
        param_grid = {
            "clf__C": [0.2, 1, 5, 10]
        }
    else:  # GradientBoosting
        param_grid = {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [2, 3]
        }

    tuned = GridSearchCV(
        best_baseline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1
    )

    print("Tuning best model with GridSearchCV...")
    tuned.fit(X_train, y_train)
    print("Best params:", tuned.best_params_)
    print("Best CV ROC-AUC:", tuned.best_score_, "\n")

    # 8) Final evaluation on test set
    final_model = tuned.best_estimator_
    final_model.fit(X_train, y_train)

    y_pred = final_model.predict(X_test)

    if hasattr(final_model, "predict_proba"):
        y_proba = final_model.predict_proba(X_test)[:, 1]
    else:
        # SVC probability=True already provides predict_proba; this is safe-guard
        scores = final_model.decision_function(X_test)
        y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    metrics = {
        "best_model": best_name,
        "best_params": tuned.best_params_,
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_f1": float(f1_score(y_test, y_pred)),
        "test_roc_auc": float(roc_auc_score(y_test, y_proba))
    }

    print("Test metrics:")
    print(f"  Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"  F1-score:  {metrics['test_f1']:.4f}")
    print(f"  ROC-AUC:   {metrics['test_roc_auc']:.4f}\n")

    print("Classification report:\n", classification_report(y_test, y_pred))
    save_json(os.path.join("outputs", "final_metrics.json"), metrics)

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix (Test Set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], ["No(0)", "Yes(1)"])
    plt.yticks([0, 1], ["No(0)", "Yes(1)"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "confusion_matrix.png"), dpi=200)
    plt.close()

    # ROC curve plot
    plt.figure()
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("ROC Curve (Test Set)")
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "roc_curve.png"), dpi=200)
    plt.close()

    print("Saved outputs to /outputs:")
    print("- cv_results.csv")
    print("- final_metrics.json")
    print("- confusion_matrix.png")
    print("- roc_curve.png")


if __name__ == "__main__":
    main()
