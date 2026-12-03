
MIN_MATCHED_ACCURACY = 95.0
MIN_MASK_MAP = 0.68


def select_best_model(models):
    """
    Select the eligible model with the highest mask mAP50-95.

    Eligibility criteria:
    - Matched accuracy >= 95.0
    - Mask mAP50-95 >= 0.68
    """

    eligible_models = [
        model
        for model in models
        if model["matched_accuracy"] >= MIN_MATCHED_ACCURACY
        and model["mask_map50_95"] >= MIN_MASK_MAP
    ]

    if not eligible_models:
        raise ValueError("No models meet the selection criteria.")

    selected_model = max(
        eligible_models,
        key=lambda model: model["mask_map50_95"]
    )

    return selected_model
