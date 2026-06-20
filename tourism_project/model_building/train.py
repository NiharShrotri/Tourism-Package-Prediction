# =============================================================================
# train.py
# -----------------------------------------------------------------------------
# Model building, experiment tracking, and model registration.
#   1. Configure MLflow (tracking URI + experiment name).
#   2. Connect to Hugging Face using HF_TOKEN.
#   3. Load the train/test splits from the Hugging Face dataset space.
#   4. Build a preprocessing + XGBoost pipeline.
#   5. Tune hyper-parameters with GridSearchCV.
#   6. Log parameters and metrics to MLflow.
#   7. Evaluate the best model on train and test sets.
#   8. Save the best model and register it on the Hugging Face model hub.
# =============================================================================

import os
import joblib
import pandas as pd

import mlflow
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

# ---- Configuration ----------------------------------------------------------
HF_TOKEN = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME", "NiharShrotri")
DATASET_REPO = os.getenv("HF_DATASET_REPO", "Tourism-Package-Prediction")
MODEL_REPO = os.getenv("HF_MODEL_REPO", "Tourism-Package-Prediction-Model")

dataset_id = f"{HF_USERNAME}/{DATASET_REPO}"
model_id = f"{HF_USERNAME}/{MODEL_REPO}"

api = HfApi(token=HF_TOKEN)

# ---- Step 1: MLflow setup ---------------------------------------------------
# Use a local file store so the run works both locally and inside GitHub Actions.
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
mlflow.set_experiment("Tourism-Wellness-Package-Prediction-Experiment")

# ---- Step 2 & 3: load train/test data from Hugging Face ----------------------
Xtrain_path = f"hf://datasets/{dataset_id}/Xtrain.csv"
Xtest_path = f"hf://datasets/{dataset_id}/Xtest.csv"
ytrain_path = f"hf://datasets/{dataset_id}/ytrain.csv"
ytest_path = f"hf://datasets/{dataset_id}/ytest.csv"

X_train = pd.read_csv(Xtrain_path)
X_test = pd.read_csv(Xtest_path)
y_train = pd.read_csv(ytrain_path).squeeze()
y_test = pd.read_csv(ytest_path).squeeze()

print("Loaded data:", X_train.shape, X_test.shape)

# ---- Step 4: identify feature types and build preprocessing ------------------
numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()
print("Numeric:", numeric_features)
print("Categorical:", categorical_features)

preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
)

# Handle class imbalance via scale_pos_weight (neg/pos ratio).
pos = int((y_train == 1).sum())
neg = int((y_train == 0).sum())
scale_pos_weight = round(neg / pos, 3)

xgb = XGBClassifier(
    random_state=42,
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", xgb),
    ]
)

# ---- Step 5: hyper-parameter grid -------------------------------------------
param_grid = {
    "model__n_estimators": [150, 300],
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.05, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
}

# ---- Steps 6-8: train, tune, log, evaluate, register ------------------------
with mlflow.start_run():
    grid = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    print("Best params:", grid.best_params_)

    # Log all tuned parameters.
    mlflow.log_params(grid.best_params_)
    mlflow.log_param("scale_pos_weight", scale_pos_weight)

    # Predictions.
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    # Evaluate on train and test.
    metrics = {
        "train_accuracy": accuracy_score(y_train, y_train_pred),
        "train_precision": precision_score(y_train, y_train_pred),
        "train_recall": recall_score(y_train, y_train_pred),
        "train_f1": f1_score(y_train, y_train_pred),
        "test_accuracy": accuracy_score(y_test, y_test_pred),
        "test_precision": precision_score(y_test, y_test_pred),
        "test_recall": recall_score(y_test, y_test_pred),
        "test_f1": f1_score(y_test, y_test_pred),
    }
    mlflow.log_metrics(metrics)

    print("\n=== Test classification report ===")
    print(classification_report(y_test, y_test_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_test_pred))
    print("Metrics:", {k: round(v, 4) for k, v in metrics.items()})

    # ---- Save the best model -------------------------------------------------
    model_filename = "best_tourism_model_v1.joblib"
    joblib.dump(best_model, model_filename)
    mlflow.log_artifact(model_filename)

    # ---- Register on the Hugging Face model hub ------------------------------
    try:
        api.repo_info(repo_id=model_id, repo_type="model")
        print(f"Model repo '{model_id}' already exists. Using it.")
    except RepositoryNotFoundError:
        print(f"Model repo '{model_id}' not found. Creating...")
        create_repo(repo_id=model_id, repo_type="model", private=False, token=HF_TOKEN)

    api.upload_file(
        path_or_fileobj=model_filename,
        path_in_repo=model_filename,
        repo_id=model_id,
        repo_type="model",
    )
    print(f"Registered model '{model_filename}' to '{model_id}'.")

print("Training and registration complete.")
