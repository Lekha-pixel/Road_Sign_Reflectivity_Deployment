
from pathlib import Path
from datetime import datetime
import os
from evidently import Report
from evidently.presets import DataDriftPreset

from image_features import extract_dataset_features


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = os.environ.get("ROAD_SIGN_DATASET_DIR")

if not DATASET_PATH:
    raise RuntimeError(
        "Set the ROAD_SIGN_DATASET_DIR environment variable "
        "to your Road Sign Reflectivity dataset folder."
    )

DATASET_DIR = Path(DATASET_PATH).expanduser()

if not DATASET_DIR.is_dir():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_DIR}"
    )

REFERENCE_DIR = DATASET_DIR / "train" / "images"
CURRENT_DIR = DATASET_DIR / "test" / "images"

REPORT_DIR = PROJECT_DIR / "monitoring" / "reports"


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("===== ROADSIGHT AI: EVIDENTLY MONITORING =====")

    print("\nExtracting reference image features...")
    reference_data = extract_dataset_features(REFERENCE_DIR)

    print("\nExtracting comparison image features...")
    current_data = extract_dataset_features(CURRENT_DIR)

    # Exclude constant features identified during diagnostics.
    feature_columns = [
        "brightness",
        "contrast",
        "red_mean",
        "green_mean",
        "blue_mean",
        "sharpness",
        "file_size_kb",
    ]

    reference_data = reference_data[feature_columns]
    current_data = current_data[feature_columns]

    print("\nReference images:", len(reference_data))
    print("Comparison images:", len(current_data))

    print("\nFeatures included in drift analysis:")
    for feature in feature_columns:
        print("-", feature)

    print("\nGenerating Evidently data drift report...")

    report = Report([
        DataDriftPreset()
    ])

    result = report.run(
        reference_data,
        current_data
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = REPORT_DIR / f"roadsight_drift_{timestamp}.html"

    result.save_html(str(report_path))

    print("\n===== MONITORING COMPLETED =====")
    print("Report saved to:", report_path)


if __name__ == "__main__":
    main()
