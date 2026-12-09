def build_evidence(
    claim,
    condition,
    irrelevant_qa_selector,
    claims_base,
    dataset_name,
    base_seed=42,
    near_duplicate_index=None
):
    
    import math
    
    qa_pairs = claim["questions"]

    evidence = {
        "condition": condition,
        "qa_pairs": [],
        "metadata": {
            "n_relevant": 0,
            "n_irrelevant": 0,
            "irrelevant_selection": None
        }
    }

    if condition == "E0":
        return evidence

    if condition == "E1":
        evidence["qa_pairs"] = qa_pairs
        evidence["metadata"]["n_relevant"] = len(qa_pairs)
        return evidence

    if condition == "E2":
        evidence["qa_pairs"] = [
            {
                "question": qa["question"],
                "answer": None
            }
            for qa in qa_pairs
        ]
        evidence["metadata"]["n_relevant"] = len(qa_pairs)
        return evidence

    if condition in ["E3", "E4"]:

        if condition == "E3":
            n_irrelevant = len(qa_pairs)
            relevant = []

        else:
            relevant = qa_pairs
            n_irrelevant = math.ceil(len(qa_pairs) * 0.50)

        ir_qa = irrelevant_qa_selector(
            target_claim=claim,
            claims=claims_base,
            n_qa=n_irrelevant,
            base_seed=base_seed,
            dataset_name=dataset_name,
            near_duplicate_index=near_duplicate_index
        )

        irrelevant = ir_qa["qa_pairs"]

        evidence["qa_pairs"] = relevant + irrelevant

        evidence["metadata"].update({
            "n_relevant": len(relevant),
            "n_irrelevant": len(irrelevant),
            "irrelevant_selection": {
                k: v
                for k, v in ir_qa.items()
                if k != "qa_pairs"
            }
        })

        return evidence
    
    
    raise ValueError(f"Unknown condition: {condition}")