import pandas as pd


def attach_evidence(instances, evidence_records):
    evidence = pd.DataFrame(evidence_records)

    evidence = evidence[[
        "claim_index",
        "claim_id",
        "evidence_condition",
        "evidence",
    ]]

    # 1 fila de evidencia por (claim, condición)
    assert not evidence.duplicated(
        ["claim_index", "claim_id", "evidence_condition"]
    ).any()

    joined = instances.merge(
        evidence,
        on=["claim_index", "claim_id", "evidence_condition"],
        how="left",
        validate="many_to_one",
    )

    assert joined["evidence"].notna().all(), "Hay instancias sin evidencia"

    return joined