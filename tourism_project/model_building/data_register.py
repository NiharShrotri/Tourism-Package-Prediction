# =============================================================================
# data_register.py
# -----------------------------------------------------------------------------
# Registers the raw tourism dataset on the Hugging Face Hub (dataset repo).
#   1. Read the HF token from the environment (HF_TOKEN).
#   2. Define the repo_id and repo_type ("dataset").
#   3. Initialise the HfApi connection using the token.
#   4. Create the dataset repo if it does not already exist.
#   5. Upload the local "data" folder (containing tourism.csv) to the repo.
# =============================================================================

import os
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

# ---- Configuration ----------------------------------------------------------
# HF_TOKEN must be available as an environment variable (or GitHub secret in CI).
HF_TOKEN = os.getenv("HF_TOKEN")

# Hugging Face username / dataset repo. Override via env vars if needed.
HF_USERNAME = os.getenv("HF_USERNAME", "NiharShrotri")
DATASET_REPO = os.getenv("HF_DATASET_REPO", "Tourism-Package-Prediction")

repo_id = f"{HF_USERNAME}/{DATASET_REPO}"
repo_type = "dataset"

# Path to the local folder that holds the raw data (tourism.csv).
DATA_FOLDER = os.getenv("DATA_FOLDER", "tourism_project/data")

# ---- Establish connection ---------------------------------------------------
api = HfApi(token=HF_TOKEN)

# ---- Step 1: create the dataset repo if it does not exist --------------------
try:
    api.repo_info(repo_id=repo_id, repo_type=repo_type)
    print(f"Dataset repo '{repo_id}' already exists. Using it.")
except RepositoryNotFoundError:
    print(f"Dataset repo '{repo_id}' not found. Creating a new one...")
    create_repo(repo_id=repo_id, repo_type=repo_type, private=False, token=HF_TOKEN)
    print(f"Dataset repo '{repo_id}' created.")

# ---- Step 2: upload the data folder -----------------------------------------
api.upload_folder(
    folder_path=DATA_FOLDER,
    repo_id=repo_id,
    repo_type=repo_type,
)
print(f"Uploaded contents of '{DATA_FOLDER}' to '{repo_id}'.")
