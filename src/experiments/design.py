"""Crea las condiciones de experimentación

"""

from itertools import product

import pandas as pd


def generate_main_conditions(
    models,
    evidence_conditions,
    adaptations
):

    combinations = product(
        models,
        evidence_conditions,
        adaptations
    )

    conditions = []

    for idx, (model, evidence, adaptation) in enumerate(combinations, start = 1):

        conditions.append({
            "condition_id": f"C{idx:02d}",
            "model_id": model["model_id"],
            "family": model["family"],
            "size": model["size"],
            "evidence_condition": evidence,
            "adaptation": adaptation
        })

    return pd.DataFrame(conditions)