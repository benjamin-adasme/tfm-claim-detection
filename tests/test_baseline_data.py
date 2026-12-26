import pandas as pd
import pytest

from tfm_claim_detection.baselines.data import (
    build_token_audit,
    encode_example,
    format_condition_text,
    load_split,
    token_length_stats,
    validate_split,
)


class FakeTokenizer:
    pad_token_id = 0

    def __call__(
        self,
        text,
        text_pair=None,
        add_special_tokens=True,
        truncation=False,
        max_length=None,
        **kwargs,
    ):
        claim_tokens = text.split()
        evidence_tokens = text_pair.split() if text_pair is not None else []
        tokens = claim_tokens + evidence_tokens
        special = 3 if text_pair is not None else 2

        if truncation:
            if truncation == "only_second" and text_pair is not None:
                budget = max(max_length - special - len(claim_tokens), 0)
                tokens = claim_tokens + evidence_tokens[:budget]
            else:
                tokens = tokens[: max(max_length - special, 0)]

        tokens = ["<special>"] * special + tokens
        input_ids = list(range(1, len(tokens) + 1))
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
        }


def _record():
    return {
        "claim_id": "dev_0",
        "claim": "The sky is blue today",
        "label": "Supported",
        "questions": [
            {
                "question": "What color is the sky?",
                "answers": [{"answer": "Blue"}],
            }
        ],
    }


def test_format_condition_text_e0_and_e1():
    record = _record()
    claim, evidence = format_condition_text(record, "E0")
    assert claim == "The sky is blue today"
    assert evidence is None

    claim, evidence = format_condition_text(record, "E1")
    assert claim == "The sky is blue today"
    assert "Question 1: What color is the sky?" in evidence
    assert "Answer: Blue" in evidence

    with pytest.raises(ValueError):
        format_condition_text(record, "E2")


def test_encode_example_marks_truncation_and_preserves_claim():
    record = _record()
    tokenizer = FakeTokenizer()
    example = encode_example(
        tokenizer,
        record,
        condition="E1",
        max_length=12,
        truncation="only_second",
    )
    assert example["truncated"] is True
    assert example["input_tokens"] == 12
    assert example["raw_sequence_tokens"] > 12
    assert example["label_idx"] == 0
    assert example["y_true_code"] == "A"


def test_token_length_stats_reports_truncation_rate():
    stats = token_length_stats([10, 20, 50, 100], max_length=40)
    assert stats["n"] == 4
    assert stats["max"] == 100
    assert stats["n_truncated"] == 2
    assert stats["pct_truncated"] == 50.0


def test_build_token_audit_has_expected_columns_and_splits():
    record = _record()
    audit = build_token_audit(
        FakeTokenizer(),
        splits={"train": [record], "dev": [record]},
        model_config={
            "model_id": "fake",
            "max_length": 20,
            "truncation": "only_second",
        },
        conditions=("E0", "E1"),
    )
    assert list(audit.columns) == [
        "model_id",
        "split",
        "evidence_condition",
        "n",
        "mean",
        "median",
        "p75",
        "p90",
        "p95",
        "p99",
        "max",
        "max_length",
        "n_truncated",
        "pct_truncated",
    ]
    assert len(audit) == 4
    assert set(audit["evidence_condition"]) == {"E0", "E1"}


def test_validate_split_rejects_duplicate_claim_ids():
    rows = [_record(), _record()]
    with pytest.raises(ValueError, match="duplicados"):
        validate_split(rows, "dev")


def test_load_split_does_not_modify_file(tmp_path):
    import json

    rows = [_record()]
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    loaded = load_split("dev", processed_dir=tmp_path)
    assert loaded == rows
    assert pd.read_json(path).shape[0] == 1
