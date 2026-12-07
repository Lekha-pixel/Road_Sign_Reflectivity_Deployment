
MIN_MASK_MAP = 0.68


def select_best_model(models):
    """
    Select the best eligible model using segmentation metrics.

    Eligibility:
    - Mask mAP50-95 >= 0.68

    Ranking priority:
    1. Mask mAP50-95
    2. Mask mAP50
    3. Mask Precision
    4. Mask Recall
    """

    eligible_models = [
        model
        for model in models
        if model["mask_map50_95"] >= MIN_MASK_MAP
    ]

    if not eligible_models:
        raise ValueError("No models meet the selection criteria.")

    selected_model = max(
        eligible_models,
        key=lambda model: (
            model["mask_map50_95"],
            model["mask_map50"],
            model["mask_precision"],
            model["mask_recall"]
        )
    )

    return selected_model
