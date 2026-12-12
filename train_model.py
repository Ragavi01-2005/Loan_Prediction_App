from pathlib import Path
import json
import warnings

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils import (
    clean_dataset, FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "loan_approval_dataset.csv"
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "loan_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place loan_approval_dataset.csv inside the data folder."
        )

    MODEL_DIR.mkdir(exist_ok=True)
    df = clean_dataset(pd.read_csv(DATA_PATH))

    required = FEATURES + [TARGET]
    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.title()

    valid_labels = {"Approved", "Rejected"}
    unexpected = sorted(set(df[TARGET].unique()) - valid_labels)
    if unexpected:
        raise ValueError(f"Unexpected loan_status labels: {unexpected}")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_split=10, random_state=42,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=2,
            random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    fitted_pipelines = {}

    print(f"Dataset records: {len(df)}")
    print(f"Training records: {len(X_train)} | Test records: {len(X_test)}")
    print("\nTraining and comparing models...\n")

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ])

        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)
        classes = list(pipeline.named_steps["classifier"].classes_)
        approved_index = classes.index("Approved")
        approved_probabilities = probabilities[:, approved_index]

        metrics = {
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "test_precision_approved": round(float(
                precision_score(y_test, predictions, pos_label="Approved", zero_division=0)
            ), 4),
            "test_recall_approved": round(float(
                recall_score(y_test, predictions, pos_label="Approved", zero_division=0)
            ), 4),
            "test_f1_approved": round(float(
                f1_score(y_test, predictions, pos_label="Approved", zero_division=0)
            ), 4),
            "test_balanced_accuracy": round(float(
                balanced_accuracy_score(y_test, predictions)
            ), 4),
            "test_roc_auc": round(float(
                roc_auc_score((y_test == "Approved").astype(int), approved_probabilities)
            ), 4),
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=["Rejected", "Approved"]
            ).tolist(),
            "classification_report": classification_report(
                y_test, predictions, labels=["Rejected", "Approved"],
                output_dict=True, zero_division=0
            ),
        }
        results[name] = metrics
        fitted_pipelines[name] = pipeline
        print(
            f"{name}: CV ROC-AUC={metrics['cv_roc_auc_mean']:.4f}, "
            f"Test Accuracy={metrics['test_accuracy']:.4f}, "
            f"Test ROC-AUC={metrics['test_roc_auc']:.4f}"
        )

    best_name = max(results, key=lambda name: results[name]["cv_roc_auc_mean"])
    best_pipeline = fitted_pipelines[best_name]
    joblib.dump(best_pipeline, MODEL_PATH)

    output = {
        "dataset": {
            "file": "data/loan_approval_dataset.csv",
            "records": int(len(df)),
            "features": FEATURES,
            "target": TARGET,
            "training_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "class_distribution": {
                str(k): int(v) for k, v in y.value_counts().items()
            },
        },
        "selected_model": best_name,
        "selection_metric": "Mean 5-fold cross-validation ROC-AUC on training data",
        "models": results,
        "notes": [
            "loan_id is excluded because it is an identifier, not an applicant feature.",
            "cibil_score is used as a numerical feature.",
            "All preprocessing is fitted inside each training fold through a pipeline.",
            "This is an educational model and not an actual bank approval decision.",
        ],
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print(f"\nSelected model: {best_name}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
