"""
Model Training, Evaluation & Experiment Tracking
-------------------------------------------------
Trains three models on the preprocessed Telco Churn data:
  1. Logistic Regression  (fast baseline, interpretable)
  2. Random Forest        (ensemble, handles non-linearity)
  3. XGBoost              (gradient boosting, usually best performer)

For each model:
  - Handles class imbalance with class_weight / scale_pos_weight
  - Logs hyperparameters, metrics, and artifacts to MLflow
  - Generates a SHAP summary plot saved as PNG

Run:
    python -m src.train
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import mlflow
import mlflow.sklearn
import mlflow.xgboost

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)
import xgboost as xgb

from src.data_loader import load_raw_data
from src.pipeline import prepare_data

warnings.filterwarnings("ignore")

# ── Output directory for plots ────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)

MLFLOW_EXPERIMENT = "churn-prediction"


# ── Evaluation helper ─────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test) -> dict:
    """
    Compute classification metrics on the test set.

    Why ROC-AUC and F1 instead of just accuracy?
    - Dataset is imbalanced (26% churn). A model that always predicts 'No churn'
      gets 73.5% accuracy but is completely useless.
    - ROC-AUC measures ranking ability regardless of threshold.
    - F1 balances precision and recall — important when false negatives
      (missed churners) are costly.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
        "f1":        round(f1_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall":    round(recall_score(y_test, y_pred), 4),
    }
    return metrics, y_pred, y_prob


# ── SHAP plot helper ──────────────────────────────────────────────────────────
def save_shap_plot(model, X_train, feature_names: list, model_name: str) -> str:
    """
    Generate a SHAP beeswarm plot and save to outputs/.

    SHAP (SHapley Additive exPlanations) answers: 'Why did the model
    predict churn for this customer?' Each dot is one customer;
    red = high feature value, blue = low feature value.
    The x-axis shows how much that feature pushed the prediction
    toward churn (positive) or away from churn (negative).
    """
    plt.figure()

    if hasattr(model, "feature_importances_"):
        # Tree-based models: use TreeExplainer (fast, exact)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_train)
        # For classifiers shap_values is a list [class0, class1] — take class 1
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        # Linear models: use LinearExplainer
        explainer = shap.LinearExplainer(model, X_train)
        shap_values = explainer.shap_values(X_train)

    shap.summary_plot(
        shap_values,
        X_train,
        feature_names=np.array(feature_names),
        show=False,
        max_display=15,
    )
    plt.title(f"SHAP Feature Importance — {model_name}", pad=12)
    plt.tight_layout()

    path = f"outputs/shap_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    return path


# ── Train one model (single MLflow run) ──────────────────────────────────────
def train_model(
    model,
    model_name: str,
    params: dict,
    X_train, X_test,
    y_train, y_test,
    feature_names: list,
):
    print(f"\n{'='*55}")
    print(f"  Training: {model_name}")
    print(f"{'='*55}")

    with mlflow.start_run(run_name=model_name):
        # Log hyperparameters
        mlflow.log_params(params)

        # Fit
        model.fit(X_train, y_train)

        # Evaluate
        metrics, y_pred, y_prob = evaluate(model, X_test, y_test)
        mlflow.log_metrics(metrics)

        # Print report
        print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
        print(f"  ROC-AUC : {metrics['roc_auc']}")
        print(f"  F1      : {metrics['f1']}")

        # SHAP plot
        shap_path = save_shap_plot(model, X_train, feature_names, model_name)
        mlflow.log_artifact(shap_path)
        print(f"  SHAP plot saved → {shap_path}")

        # Log model artifact
        if isinstance(model, xgb.XGBClassifier):
            mlflow.xgboost.log_model(model, artifact_path="model")
        else:
            mlflow.sklearn.log_model(model, artifact_path="model")

        run_id = mlflow.active_run().info.run_id
        print(f"  MLflow run_id: {run_id}")

    return metrics


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Load and preprocess data
    df = load_raw_data()
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_data(df)

    # Class imbalance ratio — used by XGBoost scale_pos_weight
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    imbalance_ratio = round(neg / pos, 2)
    print(f"\nClass imbalance ratio (neg/pos): {imbalance_ratio}")

    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    results = {}

    # ── Model 1: Logistic Regression ─────────────────────────────────────────
    lr_params = {
        "model": "LogisticRegression",
        "C": 1.0,
        "max_iter": 1000,
        "class_weight": "balanced",
        "solver": "lbfgs",
    }
    lr = LogisticRegression(
        C=lr_params["C"],
        max_iter=lr_params["max_iter"],
        class_weight=lr_params["class_weight"],
        solver=lr_params["solver"],
        random_state=42,
    )
    results["Logistic Regression"] = train_model(
        lr, "Logistic Regression", lr_params,
        X_train, X_test, y_train, y_test, feature_names
    )

    # ── Model 2: Random Forest ────────────────────────────────────────────────
    rf_params = {
        "model": "RandomForest",
        "n_estimators": 200,
        "max_depth": 10,
        "class_weight": "balanced",
        "min_samples_leaf": 4,
    }
    rf = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        class_weight=rf_params["class_weight"],
        min_samples_leaf=rf_params["min_samples_leaf"],
        random_state=42,
        n_jobs=-1,
    )
    results["Random Forest"] = train_model(
        rf, "Random Forest", rf_params,
        X_train, X_test, y_train, y_test, feature_names
    )

    # ── Model 3: XGBoost ─────────────────────────────────────────────────────
    xgb_params = {
        "model": "XGBoost",
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": imbalance_ratio,  # handles imbalance natively
    }
    xgb_model = xgb.XGBClassifier(
        n_estimators=xgb_params["n_estimators"],
        max_depth=xgb_params["max_depth"],
        learning_rate=xgb_params["learning_rate"],
        subsample=xgb_params["subsample"],
        colsample_bytree=xgb_params["colsample_bytree"],
        scale_pos_weight=xgb_params["scale_pos_weight"],
        random_state=42,
        eval_metric="logloss",
        verbosity=0,
    )
    results["XGBoost"] = train_model(
        xgb_model, "XGBoost", xgb_params,
        X_train, X_test, y_train, y_test, feature_names
    )

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  Results Summary")
    print(f"{'='*55}")
    summary = pd.DataFrame(results).T
    summary = summary[["accuracy", "roc_auc", "f1", "precision", "recall"]]
    print(summary.to_string())
    print(f"\nAll runs logged to MLflow experiment: '{MLFLOW_EXPERIMENT}'")
    print("View at: http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
