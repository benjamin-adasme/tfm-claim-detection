import torch

from tfm_claim_detection.baselines.majority import (
    build_majority_predictions,
    compute_train_priors,
    majority_label,
)
from tfm_claim_detection.baselines.train import (
    collate_batch,
    compute_class_weights,
    is_better_checkpoint,
)


def _rows():
    return [
        {"claim_id": "t1", "label": "Supported"},
        {"claim_id": "t2", "label": "Refuted"},
        {"claim_id": "t3", "label": "Refuted"},
        {"claim_id": "t4", "label": "Not Enough Evidence"},
    ]


def test_majority_label_and_priors_are_canonical():
    rows = _rows()
    assert majority_label(rows) == "Refuted"
    priors = compute_train_priors(rows)
    assert len(priors) == 4
    assert priors[0] == 0.25
    assert priors[1] == 0.5


def test_build_majority_predictions_covers_conditions_and_eval_rows():
    records = build_majority_predictions(
        _rows(),
        [
            {"claim_id": "d1", "label": "Supported"},
            {"claim_id": "d2", "label": "Refuted"},
        ],
        conditions=("E0", "E1"),
    )
    assert len(records) == 4
    assert {record["evidence_condition"] for record in records} == {"E0", "E1"}
    assert all(record["label_parsed"] == "B" for record in records)
    assert all(record["model_id"] == "majority" for record in records)
    assert len(records[0]["class_probabilities_raw"]) == 4


def test_compute_class_weights_inverse_frequency():
    weights = compute_class_weights([0, 0, 0, 1, 2, 3])
    expected = torch.tensor([0.5, 1.5, 1.5, 1.5])
    assert torch.allclose(weights, expected)


def test_is_better_checkpoint_uses_macro_f1_then_loss():
    assert is_better_checkpoint(0.5, 1.0, None, None)
    assert is_better_checkpoint(0.6, 1.0, 0.5, 0.8)
    assert not is_better_checkpoint(0.5, 0.7, 0.6, 0.8)
    assert is_better_checkpoint(0.5, 0.7, 0.5, 0.8)
    assert not is_better_checkpoint(0.5, 0.9, 0.5, 0.8)


def test_collate_batch_applies_dynamic_padding():
    batch = [
        {
            "input_ids": [1, 2],
            "attention_mask": [1, 1],
            "label_idx": 0,
        },
        {
            "input_ids": [3, 4, 5],
            "attention_mask": [1, 1, 1],
            "label_idx": 2,
        },
    ]
    features = collate_batch(batch, pad_token_id=0)
    assert features["input_ids"].shape == (2, 3)
    assert features["attention_mask"].tolist() == [[1, 1, 0], [1, 1, 1]]
    assert features["labels"].tolist() == [0, 2]
    assert "token_type_ids" not in features


def test_collate_batch_keeps_token_types_only_when_all_present():
    batch = [
        {
            "input_ids": [1, 2],
            "attention_mask": [1, 1],
            "token_type_ids": [0, 0],
            "label_idx": 0,
        },
        {
            "input_ids": [3, 4, 5],
            "attention_mask": [1, 1, 1],
            "token_type_ids": [0, 1, 1],
            "label_idx": 1,
        },
    ]
    features = collate_batch(batch, pad_token_id=0)
    assert features["token_type_ids"].shape == (2, 3)
    assert features["token_type_ids"][1].tolist() == [0, 1, 1]
