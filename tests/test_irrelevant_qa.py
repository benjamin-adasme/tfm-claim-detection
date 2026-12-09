from tfm_claim_detection.experiments.irrelevant_qa import select_irrelevant_evidence


def _claim(claim_id, claim, answer):
    return {
        "claim_id": claim_id,
        "claim": claim,
        "questions": [
            {
                "question": f"Question for {claim_id}?",
                "answers": [{"answer": answer}],
            }
        ],
    }


def _claims():
    return [
        _claim("c0", "Target claim", "target answer"),
        _claim("c1", "Near duplicate of target", "near answer"),
        _claim("c2", "Unrelated claim", "unrelated answer"),
        _claim("c3", "Another unrelated claim", "other answer"),
    ]


def _index():
    return {
        "metadata": {
            "method": "test-model",
            "threshold": 0.95,
        },
        "claim_to_cluster": {
            "c0": 0,
            "c1": 0,
            "c2": 1,
            "c3": 2,
        },
    }


def test_near_duplicate_donor_is_excluded_and_metadata_recorded():
    result = select_irrelevant_evidence(
        target_claim=_claims()[0],
        claims=_claims(),
        n_qa=1,
        base_seed=42,
        dataset_name="test",
        near_duplicate_index=_index(),
    )

    assert "c1" not in result["source_claim_ids"]
    assert result["near_duplicate_excluded_claim_ids"] == ["c1"]
    assert result["candidate_pool"]["near_duplicate_applied"] is True
    assert result["candidate_pool"]["n_claims_total"] == 4
    assert result["candidate_pool"]["n_claims_after_exact_filter"] == 3
    assert result["candidate_pool"]["n_claims_after_near_duplicate_filter"] == 2
    assert result["candidate_pool"]["n_near_duplicate_claims_excluded"] == 1
    assert result["candidate_pool"]["n_qa_pairs_available"] == 2
    assert result["candidate_pool"]["n_qa_pairs_requested"] == 1
    assert result["candidate_pool"]["target_near_duplicate_cluster"] == 0
    assert result["selected_n_qa"] == 1
    assert result["n_source_claims_used"] == 1


def test_without_near_duplicate_index_records_skip_reason():
    result = select_irrelevant_evidence(
        target_claim=_claims()[0],
        claims=_claims(),
        n_qa=1,
        base_seed=42,
        dataset_name="test",
        near_duplicate_index=None,
    )

    assert result["candidate_pool"]["near_duplicate_applied"] is False
    assert (
        result["candidate_pool"]["near_duplicate_skip_reason"]
        == "index_not_provided"
    )
    assert result["near_duplicate_excluded_claim_ids"] == []
    assert result["candidate_pool"]["n_claims_after_near_duplicate_filter"] == 3


def test_target_not_in_index_records_skip_reason():
    result = select_irrelevant_evidence(
        target_claim=_claims()[0],
        claims=_claims(),
        n_qa=1,
        base_seed=42,
        dataset_name="test",
        near_duplicate_index={
            "metadata": {
                "method": "test-model",
                "threshold": 0.95,
            },
            "claim_to_cluster": {
                "c1": 0,
                "c2": 0,
            },
        },
    )

    assert result["candidate_pool"]["near_duplicate_applied"] is False
    assert (
        result["candidate_pool"]["near_duplicate_skip_reason"]
        == "target_not_in_index"
    )
    assert result["near_duplicate_excluded_claim_ids"] == []
