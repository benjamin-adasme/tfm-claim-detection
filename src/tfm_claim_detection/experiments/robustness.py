from itertools import product

import pandas as pd


def generate_robustness_conditions(
    models, robustness_order, robustness_quantity, adaptations
):

    combinations_order = product(
        models,
        robustness_order,
        adaptations,
    )

    conditions = []

    for idx, (model, order, adaptation) in enumerate(combinations_order, start=1):
        conditions.append(
            {
                "condition_id": f"O{idx:02d}",
                "model_id": model["model_id"],
                "family": model["family"],
                "size": model["size"],
                "adaptation": adaptation,
                "evidence_condition": "E1",
                "evidence_order": order,
                "evidence_quantity": 1.0,
                "experiment_type": "order_robustness",
            }
        )

    combinations_quantity = product(models, robustness_quantity, adaptations)

    for idx, (model, quantity, adaptation) in enumerate(combinations_quantity, start=1):
        conditions.append(
            {
                "condition_id": f"Q{idx:02d}",
                "model_id": model["model_id"],
                "family": model["family"],
                "size": model["size"],
                "adaptation": adaptation,
                "evidence_condition": "E1",
                "evidence_order": "original",
                "evidence_quantity": quantity,
                "experiment_type": "quantity_robustness",
            }
        )

    return pd.DataFrame(conditions)
