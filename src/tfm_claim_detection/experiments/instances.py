def generate_experiment_instances(claims, conditions):

    import pandas as pd

    claims = pd.DataFrame(claims).reset_index().rename(columns={'index': 'claim_index'})

    claims = claims[[
        "claim_index",
        "claim_id",
        "claim",
        "label"
    ]]

    instances = claims.merge(conditions, how="cross")

    instances["experiment_id"] = (
        instances["claim_id"].astype(str)
        + "_"
        + instances["condition_id"]
    )

    return instances