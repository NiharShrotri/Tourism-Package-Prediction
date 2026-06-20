# Tourism Wellness Package Prediction — MLOps Pipeline

End-to-end MLOps project for **"Visit with Us"** that predicts whether a customer
will purchase the **Wellness Tourism Package**. The pipeline automates data
registration, preparation, model training (XGBoost) with MLflow experiment
tracking, model registration, and deployment of a Streamlit frontend — all
orchestrated with GitHub Actions.

## Repository structure

```
.
├── .github/workflows/
│   └── pipeline.yml              # CI/CD: register → prep → train → deploy
└── tourism_project/
    ├── data/
    │   └── tourism.csv           # raw dataset (registered to HF dataset hub)
    ├── model_building/
    │   ├── data_register.py      # push raw data to HF dataset space
    │   ├── prep.py               # clean, split, upload train/test to HF
    │   ├── train.py              # XGBoost + GridSearchCV + MLflow + register model
    │   └── requirements.txt      # CI dependencies for the ML steps
    ├── deployment/
    │   ├── app.py                # Streamlit app (loads model from HF model hub)
    │   ├── Dockerfile            # container config for the HF Space
    │   ├── requirements.txt      # app runtime dependencies
    │   └── README.md             # HF Space metadata header
    └── hosting/
        └── hosting.py            # push deployment folder to the HF Space
```

## Pipeline stages

1. **Data Registration** — `data_register.py` uploads `tourism.csv` to a Hugging Face dataset repo.
2. **Data Preparation** — `prep.py` loads from HF, cleans (fixes `Fe Male`→`Female`, `Unmarried`→`Single`, drops `CustomerID`/index), splits 80/20 stratified, and uploads `Xtrain/Xtest/ytrain/ytest`.
3. **Model Training** — `train.py` builds a preprocessing + XGBoost pipeline, tunes via `GridSearchCV`, logs params/metrics to MLflow, and registers the best model to the HF model hub.
4. **Deployment** — `hosting.py` pushes the Streamlit app + Dockerfile to a Hugging Face Space.

## Configuration

The scripts read configuration from environment variables (with sensible defaults):

| Variable | Purpose |
|----------|---------|
| `HF_TOKEN` | Hugging Face **write** token (stored as a GitHub Actions secret) |
| `HF_USERNAME` | Hugging Face username |
| `HF_DATASET_REPO` | dataset repo name |
| `HF_MODEL_REPO` | model repo name |
| `HF_SPACE_REPO` | Space repo name |

Add `HF_TOKEN` under **Settings → Secrets and variables → Actions** in GitHub.

## Model performance (test set)

| Metric | Score |
|--------|-------|
| Accuracy | 0.947 |
| Precision | 0.894 |
| Recall | 0.819 |
| F1 | 0.855 |
| ROC-AUC | 0.962 |
```
