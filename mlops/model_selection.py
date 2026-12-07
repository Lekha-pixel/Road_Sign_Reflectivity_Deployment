
from pathlib import Path
import json
import os

import mlflow
from mlflow.tracking import MlflowClient

try:
    from .selection_logic import select_best_model
except ImportError:
    from selection_logic import select_best_model

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Read the MLflow database path from the environment.
# Default: mlflow.db in the project root.
MLFLOW_DB = Path(
    os.environ.get(
        "MLFLOW_TRACKING_DB",
        str(PROJECT_DIR / "mlflow.db")
    )
).expanduser()

MLFLOW_DIR = MLFLOW_DB.parent
EXPERIMENT_NAME = "RoadSight_AI_Model_Experiments_V7"

REGISTERED_MODEL_NAME = "RoadSightAI_YOLO11s_V7"


# ==========================================
# 2. VERIFIED MODEL RUN IDS
# ==========================================

MODEL_RUNS = {
    "YOLO11s": "9cf2542651dd4242a3cdb9ebd2fcb6ed",
    "YOLO11n": "98f0e1c4634f436f9a527c2112de519d",
    "YOLO26n": "93626d5095df42e6829be22f1743b25d",
    "YOLOv8n": "37a48ab2a8ef480f8b94bf2457e84b0f",
    "YOLO26s": "32f1d352f17a4e17a2580492140918fa",
}


# ==========================================
# 3. CONNECT TO MLFLOW
# ==========================================

if not MLFLOW_DB.exists():
    raise FileNotFoundError(
        f"MLflow database not found: {MLFLOW_DB}"
    )

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.resolve().as_posix()}"
    )

client = MlflowClient()

experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    raise ValueError(
        f"Experiment not found: {EXPERIMENT_NAME}"
    )

print("MLflow connection established.")
print("Experiment:", experiment.name)
print("Experiment ID:", experiment.experiment_id)


# ==========================================
# 4. RETRIEVE MODEL METRICS
# ==========================================

models = []

required_metrics = [
    "mask_map50_95",
    "mask_map50",
    "mask_precision",
    "mask_recall",
    "box_map50_95",
    "matched_object_accuracy",
]

for model_name, run_id in MODEL_RUNS.items():

    run = client.get_run(run_id)

    if run.info.status != "FINISHED":
        raise ValueError(
            f"{model_name} run is not FINISHED."
        )

    metrics = run.data.metrics

    missing_metrics = [
        metric
        for metric in required_metrics
        if metric not in metrics
    ]

    if missing_metrics:
        raise ValueError(
            f"{model_name} is missing metrics: {missing_metrics}"
        )

    model_data = {
        "model_name": model_name,
        "run_id": run_id,
        "mask_map50_95": metrics["mask_map50_95"],
        "mask_map50": metrics["mask_map50"],
        "mask_precision": metrics["mask_precision"],
        "mask_recall": metrics["mask_recall"],
        "box_map50_95": metrics["box_map50_95"],
        "matched_accuracy": metrics["matched_object_accuracy"],
    }

    models.append(model_data)

    print(
        f"Retrieved {model_name}: "
        f"Mask mAP50-95 = {model_data['mask_map50_95']}"
    )


# ==========================================
# 5. SELECT BEST MODEL
# ==========================================

selected_model = select_best_model(models)

print("\nSelected Model:", selected_model["model_name"])
print(
    "Mask mAP50-95:",
    selected_model["mask_map50_95"]
)


# ==========================================
# 6. SAVE SELECTED MODEL METADATA
# ==========================================

selected_model_metadata = {
    "model_name": selected_model["model_name"],
    "run_id": selected_model["run_id"],
    "matched_accuracy": float(
        selected_model["matched_accuracy"]
    ),
    "mask_map50_95": float(
        selected_model["mask_map50_95"]
    ),
    "mask_map50": float(
        selected_model["mask_map50"]
    ),
    "mask_precision": float(
        selected_model["mask_precision"]
    ),
    "mask_recall": float(
        selected_model["mask_recall"]
    ),
    "box_map50_95": float(
        selected_model["box_map50_95"]
    ),
    "selection_criteria": {
        "minimum_mask_map50_95": 0.68,
        "ranking_priority": [
            "mask_map50_95",
            "mask_map50",
            "mask_precision",
            "mask_recall"
        ],
        "matched_accuracy_used_for_selection": False
    },
    "registered_model_name": REGISTERED_MODEL_NAME,
    "registered_model_version": "1"
}

OUTPUT_DIR = PROJECT_DIR / "outputs"
metadata_path = OUTPUT_DIR / "selected_model.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(
        selected_model_metadata,
        file,
        indent=4
    )

print("\nSelected model metadata saved:", metadata_path)
print(json.dumps(selected_model_metadata, indent=4))
