
import pytest

from mlops.selection_logic import select_best_model


@pytest.fixture
def sample_models():
    return [
        {
            "model_name": "YOLO11s",
            "matched_accuracy": 98.39,
            "mask_precision": 0.893,
            "mask_recall": 0.809,
            "mask_map50": 0.856,
            "mask_map50_95": 0.722,
        },
        {
            "model_name": "YOLO11n",
            "matched_accuracy": 95.20,
            "mask_precision": 0.877,
            "mask_recall": 0.766,
            "mask_map50": 0.831,
            "mask_map50_95": 0.685,
        },
        {
            "model_name": "YOLO26n",
            "matched_accuracy": 96.81,
            "mask_precision": 0.856,
            "mask_recall": 0.810,
            "mask_map50": 0.829,
            "mask_map50_95": 0.701,
        },
        {
            "model_name": "YOLOv8n",
            "matched_accuracy": 91.94,
            "mask_precision": 0.8208,
            "mask_recall": 0.7587,
            "mask_map50": 0.8234,
            "mask_map50_95": 0.6829,
        },
        {
            "model_name": "YOLO26s",
            "matched_accuracy": 97.20,
            "mask_precision": 0.907,
            "mask_recall": 0.790,
            "mask_map50": 0.854,
            "mask_map50_95": 0.710,
        },
    ]


def test_selects_yolo11s(sample_models):
    selected = select_best_model(sample_models)

    assert selected["model_name"] == "YOLO11s"


def test_matched_accuracy_does_not_affect_selection():
    models = [
        {
            "model_name": "High_Accuracy_Model",
            "matched_accuracy": 99.0,
            "mask_map50_95": 0.70,
            "mask_map50": 0.82,
            "mask_precision": 0.90,
            "mask_recall": 0.80,
        },
        {
            "model_name": "Better_Segmentation_Model",
            "matched_accuracy": 80.0,
            "mask_map50_95": 0.75,
            "mask_map50": 0.85,
            "mask_precision": 0.88,
            "mask_recall": 0.82,
        },
    ]

    selected = select_best_model(models)

    assert selected["model_name"] == "Better_Segmentation_Model"

def test_selected_model_meets_mask_threshold(sample_models):
    selected = select_best_model(sample_models)

    assert selected["mask_map50_95"] >= 0.68


def test_selects_highest_mask_map50_95(sample_models):
    selected = select_best_model(sample_models)

    assert selected["mask_map50_95"] == 0.722


def test_uses_mask_map50_as_first_tiebreaker():
    models = [
        {
            "model_name": "Model_A",
            "mask_map50_95": 0.70,
            "mask_map50": 0.82,
            "mask_precision": 0.90,
            "mask_recall": 0.80,
        },
        {
            "model_name": "Model_B",
            "mask_map50_95": 0.70,
            "mask_map50": 0.85,
            "mask_precision": 0.85,
            "mask_recall": 0.80,
        },
    ]

    selected = select_best_model(models)

    assert selected["model_name"] == "Model_B"


def test_raises_error_when_no_model_qualifies():
    models = [
        {
            "model_name": "YOLOv8n",
            "mask_precision": 0.8208,
            "mask_recall": 0.7587,
            "mask_map50": 0.8234,
            "mask_map50_95": 0.65,
        }
    ]

    with pytest.raises(ValueError):
        select_best_model(models)
