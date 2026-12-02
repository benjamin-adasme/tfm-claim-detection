from itertools import product

import pandas as pd


def generate_robustness_conditions(models):

    conditions = []

    for model, adaptation, order in product(
        models,
        ["zero_shot", "few_shot"],
        ["inverse", "random"]
    ):
        conditions.append({
            "model_id": model["model_id"],
            "family": model["family"],
            "size": model["size"],
            "adaptation": adaptation,
            "evidence_condition": "E1",
            "evidence_order": order,
            "evidence_quantity": 1.0,
            "experiment_type": "order_robustness"
        })

    for model, adaptation, quantity in product(
        models,
        ["zero_shot", "few_shot"],
        [0.5, 0.25]
    ):
        conditions.append({
            "model_id": model["model_id"],
            "family": model["family"],
            "size": model["size"],
            "adaptation": adaptation,
            "evidence_condition": "E1",
            "evidence_order": "original",
            "evidence_quantity": quantity,
            "experiment_type": "quantity_robustness"
        })

    return pd.DataFrame(conditions)