import pandas as pd


def attach_evidence(instances, evidence_records, on_cols: list[str] | None = None):
    evidence = pd.DataFrame(evidence_records)

    if on_cols is None:
        candidate_cols = [
            "claim_index",
            "claim_id",
            "evidence_condition",
            "experiment_type",
            "evidence_order",
            "evidence_quantity",
        ]
        on_cols = [
            c
            for c in candidate_cols
            if c in instances.columns and c in evidence.columns
        ]

    # 1 fila de evidencia por (claim, condición)
    assert not evidence.duplicated(on_cols).any(), (
        f"Evidencia duplicada para claves {on_cols}"
    )

    joined = instances.merge(
        evidence,
        on=on_cols,
        how="left",
        validate="many_to_one",
    )

    assert joined["evidence"].notna().all(), "Hay instancias sin evidencia"

    return joined
