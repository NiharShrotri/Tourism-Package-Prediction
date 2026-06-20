# =============================================================================
# prep.py
# -----------------------------------------------------------------------------
# Data preparation step of the MLOps pipeline.
#   1. Load the raw dataset directly from the Hugging Face dataset space.
#   2. Clean the data (fix categorical typos, drop unnecessary columns).
#   3. Separate target (ProdTaken) from the independent variables.
#   4. Split into train / test sets (stratified on the target).
#   5. Save Xtrain / Xtest / ytrain / ytest locally as CSV files.
#   6. Upload these CSV files back to the Hugging Face dataset space.
# =============================================================================

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi

# ---- Configuration ----------------------------------------------------------
HF_TOKEN = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME", "NiharShrotri")
DATASET_REPO = os.getenv("HF_DATASET_REPO", "Tourism-Package-Prediction")

repo_id = f"{HF_USERNAME}/{DATASET_REPO}"
repo_type = "dataset"

api = HfApi(token=HF_TOKEN)

# Local folder for the prepared splits.
OUTPUT_DIR = os.getenv("PREP_OUTPUT_DIR", "tourism_project/data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_COL = "ProdTaken"

# ---- Step 1: load the raw data from Hugging Face -----------------------------
DATASET_PATH = f"hf://datasets/{repo_id}/tourism.csv"
print(f"Loading dataset from: {DATASET_PATH}")
df = pd.read_csv(DATASET_PATH)
print("Raw shape:", df.shape)

# ---- Step 2: clean the data --------------------------------------------------
# Drop the unnamed index column and the unique identifier (no predictive value).
drop_cols = [c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns]
df = df.drop(columns=drop_cols)

# Fix inconsistent category labels.
if "Gender" in df.columns:
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
if "MaritalStatus" in df.columns:
    # Merge "Unmarried" into "Single" as instructed.
    df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

# Drop exact duplicate rows, if any.
df = df.drop_duplicates().reset_index(drop=True)

# Handle missing values (defensive: this dataset version has none, but the
# pipeline must be robust). Numerical -> median, categorical -> mode.
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())

print("Cleaned shape:", df.shape)

# ---- Step 3: separate target and features -----------------------------------
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

# ---- Step 4: train / test split (stratified) --------------------------------
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train shape:", Xtrain.shape, " Test shape:", Xtest.shape)

# ---- Step 5: save the splits locally ----------------------------------------
Xtrain.to_csv(os.path.join(OUTPUT_DIR, "Xtrain.csv"), index=False)
Xtest.to_csv(os.path.join(OUTPUT_DIR, "Xtest.csv"), index=False)
ytrain.to_csv(os.path.join(OUTPUT_DIR, "ytrain.csv"), index=False)
ytest.to_csv(os.path.join(OUTPUT_DIR, "ytest.csv"), index=False)
print("Saved Xtrain / Xtest / ytrain / ytest to", OUTPUT_DIR)

# ---- Step 6: upload the splits back to Hugging Face --------------------------
for fname in ["Xtrain.csv", "Xtest.csv", "ytrain.csv", "ytest.csv"]:
    api.upload_file(
        path_or_fileobj=os.path.join(OUTPUT_DIR, fname),
        path_in_repo=fname,
        repo_id=repo_id,
        repo_type=repo_type,
    )
    print(f"Uploaded {fname} to {repo_id}")

print("Data preparation complete.")
