
import pytest

from mlops.selection_logic import select_best_model


@pytest.fixture
def sample_models():
    return [
        {
            "model_name": "YOLO11s",
            "matched_accuracy": 98.39,
            "mask_map50_95": 0.722,
            "box_map50_95": 0.757,
        },
        {
            "model_name": "YOLO11n",
            "matched_accuracy": 95.20,
            "mask_map50_95": 0.685,
            "box_map50_95": 0.742,
        },
        {
            "model_name": "YOLO26n",
            "matched_accuracy": 96.81,
            "mask_map50_95": 0.701,
            "box_map50_95": 0.737,
        },
        {
            "model_name": "YOLOv8n",
            "matched_accuracy": 91.94,
            "mask_map50_95": 0.6829,
            "box_map50_95": 0.7347,
        },
        {
            "model_name": "YOLO26s",
            "matched_accuracy": 97.20,
            "mask_map50_95": 0.710,
            "box_map50_95": 0.762,
        },
    ]


def test_selects_yolo11s(sample_models):
    selected = select_best_model(sample_models)

    assert selected["model_name"] == "YOLO11s"


def test_excludes_model_below_accuracy_threshold(sample_models):
    selected = select_best_model(sample_models)

    assert selected["model_name"] != "YOLOv8n"


def test_selected_model_meets_thresholds(sample_models):
    selected = select_best_model(sample_models)

    assert selected["matched_accuracy"] >= 95.0
    assert selected["mask_map50_95"] >= 0.68


def test_selects_highest_mask_map_among_eligible_models(sample_models):
    selected = select_best_model(sample_models)

    assert selected["mask_map50_95"] == 0.722


def test_raises_error_when_no_model_qualifies():
    models = [
        {
            "model_name": "YOLOv8n",
            "matched_accuracy": 91.94,
            "mask_map50_95": 0.6829,
            "box_map50_95": 0.7347,
        }
    ]

    with pytest.raises(ValueError):
        select_best_model(models)
