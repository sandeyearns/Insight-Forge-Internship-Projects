

import json
import os
import sys
import time
import uuid
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------
# Settings (change them here, in one place)
# ----------------------------------------------------------------------
RANDOM_STATE = 42  # same number everywhere -> same results every run
DATA_PATH = "dataset/diabetes_prediction_dataset.csv"
LOG_PATH = "logs/pipeline_run_log.json"
PLOT_DIR = "plots"

TARGET = "diabetes"
NUMERIC_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
CATEGORICAL_COLS = ["gender", "smoking_history"]
BINARY_COLS = ["hypertension", "heart_disease"]  # already 0/1, left as they are


# ----------------------------------------------------------------------
# Logging helper: writes every stage in the required field format
# ----------------------------------------------------------------------
class RunLogger:
    def __init__(self, path):
        self.path = path
        self.run_id = uuid.uuid4().hex[:8]
        self.stages = []

    def add(self, name, action, input_shape, summary, passed, start, **bonus):
        entry = {
            # 6 required fields
            "stage_number": len(self.stages) + 1,
            "stage_name": name,
            "action_taken": action,
            "input_shape": input_shape,
            "output_summary": summary,
            "stage_passed": passed,
            # bonus fields
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "duration_ms": round((time.time() - start) * 1000),
        }
        entry.update(bonus)
        self.stages.append(entry)

    def save(self):
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.stages, f, indent=2, default=str)


def run_stage(log, name, action, input_shape, func):
    """Run one stage. Log it as passed, or as failed if an error happens."""
    start = time.time()
    try:
        result, summary, bonus = func()
    except Exception as error:
        log.add(name, action, input_shape, f"FAILED: {error}", False, start,
                notes=str(error))
        log.save()
        print(f"[FAILED] {name}: {error}")
        raise
    log.add(name, action, input_shape, summary, True, start, **bonus)
    print(f"[OK] {name}: {summary}")
    return result


# ----------------------------------------------------------------------
# Stage 1: load and inspect
# ----------------------------------------------------------------------
def load_and_inspect(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Pass the CSV path as an argument."
        )
    df = pd.read_csv(path)
    balance = df[TARGET].value_counts(normalize=True).round(3).to_dict()
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "class_balance": {str(k): float(v) for k, v in balance.items()},
        "missing_values": int(df.isna().sum().sum()),
    }
    diabetic_pct = round(100 * df[TARGET].mean(), 1)
    notes = f"Only {diabetic_pct}% of patients are diabetic -> class imbalance."
    return df, summary, {"notes": notes}


# ----------------------------------------------------------------------
# Stage 2: cleaning
# ----------------------------------------------------------------------
def clean_data(df):
    before = len(df)
    # impossible values: zero/negative age or bmi, or -999 style codes
    invalid = (df["age"] <= 0) | (df["bmi"] <= 0) | (df[NUMERIC_COLS] < 0).any(axis=1)
    invalid_count = int(invalid.sum())
    df = df[~invalid]
    # duplicate rows would let the same patient appear in train AND test
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    # "No Info" in smoking_history is about a third of rows: kept as its own category
    summary = {
        "rows_before": before,
        "rows_after": int(len(df)),
        "invalid_rows_removed": invalid_count,
        "duplicates_removed": duplicates,
    }
    notes = "smoking_history 'No Info' kept as its own category (too many rows to drop)."
    return df, summary, {"notes": notes}


# ----------------------------------------------------------------------
# Stage 3: EDA (plots saved to the plots/ folder)
# ----------------------------------------------------------------------
def explore(df):
    os.makedirs(PLOT_DIR, exist_ok=True)

    df[NUMERIC_COLS].hist(figsize=(10, 6), bins=30)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/histograms.png")
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, [TARGET, "gender", "smoking_history"]):
        sns.countplot(data=df, x=col, ax=ax)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/countplots.png")
    plt.close()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.boxplot(data=df, x=TARGET, y=col, ax=ax)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/boxplots.png")
    plt.close()

    corr_cols = NUMERIC_COLS + BINARY_COLS + [TARGET]
    corr = df[corr_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/correlation_heatmap.png")
    plt.close()

    top = corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3)
    summary = {
        "plots_saved": 4,
        "strongest_correlations_with_diabetes": top.head(3).to_dict(),
    }
    return None, summary, {}


# ----------------------------------------------------------------------
# Stage 4: feature engineering (the recipe only - nothing is fitted yet)
# ----------------------------------------------------------------------
def build_preprocessor():
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), NUMERIC_COLS),
            ("onehot", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("keep", "passthrough", BINARY_COLS),
        ]
    )
    summary = "Recipe built: StandardScaler (4 numeric), OneHotEncoder (2 categorical), 2 binary kept."
    notes = (
        "Not fitted yet. It is fitted inside the Pipeline on training rows only, "
        "so no test data leaks into scaling or encoding."
    )
    return preprocessor, summary, {"notes": notes}


# ----------------------------------------------------------------------
# Stage 5: train/test split (done BEFORE anything is fitted)
# ----------------------------------------------------------------------
def split_data(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    summary = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "diabetic_in_test": int(y_test.sum()),
    }
    return (X_train, X_test, y_train, y_test), summary, {
        "notes": "Stratified so train and test keep the same diabetic percentage."
    }


# ----------------------------------------------------------------------
# Stages 6 and 7: training
# ----------------------------------------------------------------------
def make_models(preprocessor, balanced):
    weight = "balanced" if balanced else None
    return {
        "Logistic Regression": Pipeline([
            ("prep", clone(preprocessor)),
            ("model", LogisticRegression(
                max_iter=1000, class_weight=weight, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("prep", clone(preprocessor)),
            ("model", RandomForestClassifier(
                n_estimators=100, class_weight=weight, random_state=RANDOM_STATE,
                n_jobs=-1)),
        ]),
    }


def train_models(preprocessor, X_train, y_train, balanced):
    models = make_models(preprocessor, balanced)
    for model in models.values():
        model.fit(X_train, y_train)
    label = "balanced" if balanced else "no balancing"
    summary = f"Trained {', '.join(models)} ({label}) on {len(X_train)} rows."
    bonus = {
        "hyperparameters": {
            "class_weight": "balanced" if balanced else None,
            "random_state": RANDOM_STATE,
            "n_estimators": 100,
        }
    }
    return models, summary, bonus


# ----------------------------------------------------------------------
# Stage 8: evaluation
# ----------------------------------------------------------------------
def evaluate(model_sets, X_train, X_test, y_train, y_test):
    results = {}
    for set_name, models in model_sets.items():
        for model_name, model in models.items():
            pred = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]
            tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
            results[f"{model_name} ({set_name})"] = {
                "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
                "recall": round(float(recall_score(y_test, pred)), 3),
                "f1": round(float(f1_score(y_test, pred)), 3),
                "roc_auc_test": round(float(roc_auc_score(y_test, proba)), 3),
                # train vs test AUC: a big gap means overfitting
                "roc_auc_train": round(float(roc_auc_score(
                    y_train, model.predict_proba(X_train)[:, 1])), 3),
                "found_diabetic": int(tp),
                "missed_diabetic": int(fn),
                "false_alarms": int(fp),
            }
    # best = highest ROC-AUC; if tied, the one that finds more diabetic patients
    best = max(results, key=lambda k: (results[k]["roc_auc_test"], results[k]["recall"]))
    summary = {"best_model_by_roc_auc": best, "results": results}
    return results, summary, {"model_name": best,
                              "metric_value": results[best]["roc_auc_test"]}


def print_results(results):
    print("\n=== Test results (20% held-out data) ===")
    print(f"{'Model':40s} {'Prec':>6s} {'Recall':>7s} {'F1':>6s} {'AUC':>6s}")
    for name, r in results.items():
        print(f"{name:40s} {r['precision']:6.2f} {r['recall']:7.2f} "
              f"{r['f1']:6.2f} {r['roc_auc_test']:6.2f}")


# ----------------------------------------------------------------------
# Main: runs all stages in order
# ----------------------------------------------------------------------
def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    log = RunLogger(LOG_PATH)
    print(f"Run id: {log.run_id}\n")

    df = run_stage(log, "load_and_inspect", "pandas.read_csv + class balance check",
                   "CSV file", lambda: load_and_inspect(data_path))

    df = run_stage(log, "cleaning", "invalid-value check + drop duplicates",
                   list(df.shape), lambda: clean_data(df))

    run_stage(log, "eda", "histograms, count plots, box plots, correlation heatmap",
              list(df.shape), lambda: explore(df))

    preprocessor = run_stage(log, "feature_engineering",
                             "StandardScaler + OneHotEncoder (recipe only)",
                             list(df.shape), build_preprocessor)

    X_train, X_test, y_train, y_test = run_stage(
        log, "train_test_split", "stratified 80/20 split, random_state=42",
        list(df.shape), lambda: split_data(df))

    baseline = run_stage(
        log, "training_baseline",
        "Logistic Regression + Random Forest, no class balancing",
        list(X_train.shape), lambda: train_models(preprocessor, X_train, y_train, False))

    balanced = run_stage(
        log, "training_balanced",
        "Logistic Regression + Random Forest, class_weight='balanced'",
        list(X_train.shape), lambda: train_models(preprocessor, X_train, y_train, True))

    results = run_stage(
        log, "evaluation", "precision, recall, F1, ROC-AUC, confusion matrix on test set",
        list(X_test.shape),
        lambda: evaluate({"no balancing": baseline, "balanced": balanced},
                         X_train, X_test, y_train, y_test))

    log.save()
    print_results(results)
    print(f"\nLog saved to {LOG_PATH}")


if __name__ == "__main__":
    main()
