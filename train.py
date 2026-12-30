import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)


def main():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv("02_student_performance.csv")

    features = [
        "attendance_pct",
        "study_hours_week",
        "internal_marks_pct",
        "assignment_completion_pct",
        "previous_grade_pct",
    ]
    X = df[features]
    y_reg = df["final_score"]
    y_clf = df["needs_support"]

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    reg_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])
    reg_pipe.fit(X_train, y_reg_train)
    reg_preds = reg_pipe.predict(X_test)
    print(f"Linear Regression -> MAE: {mean_absolute_error(y_reg_test, reg_preds):.4f} | "
          f"RMSE: {np.sqrt(mean_squared_error(y_reg_test, reg_preds)):.4f} | "
          f"R2: {r2_score(y_reg_test, reg_preds):.4f}")
    joblib.dump(reg_pipe, "models/reg_pipeline.pkl")

    clf_models = {
        "Dummy Baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=42, class_weight="balanced")),
        ]),
        "KNN (k=7)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=7)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(max_depth=6, random_state=42, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")),
        ]),
    }

    for name, pipe in clf_models.items():
        pipe.fit(X_train, y_clf_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        print(f"{name:20s} -> Acc: {accuracy_score(y_clf_test, preds):.4f} | "
              f"P: {precision_score(y_clf_test, preds, zero_division=0):.4f} | "
              f"R: {recall_score(y_clf_test, preds, zero_division=0):.4f} | "
              f"F1: {f1_score(y_clf_test, preds, zero_division=0):.4f} | "
              f"ROC-AUC: {roc_auc_score(y_clf_test, probs):.4f} | "
              f"PR-AUC: {average_precision_score(y_clf_test, probs):.4f}")
        if name == "Logistic Regression":
            joblib.dump(pipe, "models/clf_pipeline.pkl")


if __name__ == "__main__":
    main()