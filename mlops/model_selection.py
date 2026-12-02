from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(
    "/content/drive/MyDrive/Road_Sign_Reflectivity_Project"
)

MLFLOW_DIR = PROJECT_DIR / "MLOps"
MLFLOW_DB = MLFLOW_DIR / "mlflow.db"

EXPERIMENT_NAME = "RoadSight_AI_Model_Experiments_V7"


# ==========================================
# 2. MODEL SELECTION CRITERIA
# ==========================================

MIN_MATCHED_ACCURACY = 95.0
MIN_MASK_MAP = 0.68


# ==========================================
# 3. CONNECT TO MLFLOW
# ==========================================

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB}"
)

client = MlflowClient()

print("MLflow connection established.")
print("Experiment:", EXPERIMENT_NAME)



# 11 SAVE SELECTED MODEL METADATA

import json

selected_model_metadata = {
    "model_name": selected_model["model_name"],
    "run_id": selected_model["run_id"],
    "matched_accuracy": float(selected_model["matched_accuracy"]),
    "mask_map50_95": float(selected_model["mask_map50_95"]),
    "box_map50_95": float(selected_model["box_map50_95"]),
    "selection_thresholds": {
        "minimum_matched_accuracy": MIN_MATCHED_ACCURACY,
        "minimum_mask_map50_95": MIN_MASK_MAP
    },
    "registered_model_name": "RoadSightAI_YOLO11s_V7",
    "registered_model_version": "1"
}

metadata_path = MLFLOW_DIR / "selected_model.json"

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(selected_model_metadata, f, indent=4)

print("\\nSelected model metadata saved:", metadata_path)
print(json.dumps(selected_model_metadata, indent=4))

