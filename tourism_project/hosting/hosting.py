# =============================================================================
# hosting.py
# -----------------------------------------------------------------------------
# Pushes the deployment files to a Hugging Face Space (Docker SDK).
#   1. Initialise the HF connection using HF_TOKEN.
#   2. Create the Space if it does not already exist.
#   3. Upload the entire "deployment" folder to the Space.
# =============================================================================

import os
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

# ---- Configuration ----------------------------------------------------------
HF_TOKEN = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME", "NiharShrotri")
SPACE_REPO = os.getenv("HF_SPACE_REPO", "Tourism-Package-Prediction")

repo_id = f"{HF_USERNAME}/{SPACE_REPO}"
repo_type = "space"

DEPLOYMENT_FOLDER = os.getenv("DEPLOYMENT_FOLDER", "tourism_project/deployment")

api = HfApi(token=HF_TOKEN)

# ---- Step 1: create the Space if needed -------------------------------------
try:
    api.repo_info(repo_id=repo_id, repo_type=repo_type)
    print(f"Space '{repo_id}' already exists. Using it.")
except RepositoryNotFoundError:
    print(f"Space '{repo_id}' not found. Creating a new Docker Space...")
    create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        space_sdk="docker",
        private=False,
        token=HF_TOKEN,
    )
    print(f"Space '{repo_id}' created.")

# ---- Step 2: upload the deployment folder -----------------------------------
api.upload_folder(
    folder_path=DEPLOYMENT_FOLDER,
    repo_id=repo_id,
    repo_type=repo_type,
)
print(f"Uploaded '{DEPLOYMENT_FOLDER}' to Space '{repo_id}'.")
