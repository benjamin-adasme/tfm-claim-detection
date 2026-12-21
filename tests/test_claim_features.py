import json

import pandas as pd
import pytest
import spacy

from tfm_claim_detection.cli import COMMANDS
from tfm_claim_detection.data.claim_features import (
    CLAIM_ONLY_COLUMNS,
    EVIDENCE_GOLD_COLUMNS,
    SOURCE_MEDIUM_SUFFIXES,
    build_feature_tables,
    build_split_feature_outputs,
    extract_qa_features,
    extract_regex_features,
    join_processed_with_raw,
    load_spacy_model,
    parse_claim_date,
)


def _processed_record(**overrides):
    record = {
        "claim_id": "dev_1",
        "orig_index": 1,
        "split": "dev",
        "claim": "The population grew by 10% in 2020.",
        "label": "Supported",
        "claim_date": "25-8-2020",
        "speaker": "Alice",
        "location_ISO_code": "US",
        "reporting_source": "Speech",
        "claim_types": ["Numerical Claim"],
        "questions": [
            {
                "question": "By how much did it grow?",
                "answers": [
                    {
                        "answer": "10%",
                        "answer_type": "Extractive",
                        "boolean_explanation": "",
                    }
                ],
            }
        ],
    }
    record.update(overrides)
    return record


def _raw_record(**overrides):
    record = {
        "claim": "The population grew by 10% in 2020.",
        "label": "Supported",
        "fact_checking_strategies": ["Written Evidence"],
        "required_reannotation": False,
        "questions": [
            {
                "question": "By how much did it grow?",
                "answers": [
                    {
                        "answer": "10%",
                        "answer_type": "Extractive",
                        "source_url": "https://example.org/source",
                        "cached_source_url": "https://web.archive.org/x",
                        "source_medium": "Web text",
                    }
                ],
            }
        ],
    }
    record.update(overrides)
    return record


def _blank_nlp():
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


def test_join_processed_with_raw_attaches_sources_and_metadata():
    processed = [_processed_record()]
    raw = [{"claim": "Other claim"}, _raw_record()]

    joined, stats = join_processed_with_raw(processed, raw, split="dev")

    assert len(joined) == 1
    answer = joined[0]["questions"][0]["answers"][0]
    assert answer["source_url"] == "https://example.org/source"
    assert answer["cached_source_url"] == "https://web.archive.org/x"
    assert answer["source_medium"] == "Web text"
    assert joined[0]["fact_checking_strategies"] == ["Written Evidence"]
    assert joined[0]["required_reannotation"] is False
    assert stats["matched_rows"] == 1
    assert stats["matched_answers"] == 1
    assert stats["claim_text_verified"] is True
    assert stats["label_verified"] is True


def test_join_validates_claim_and_label_against_raw():
    with pytest.raises(ValueError, match="no coincide"):
        join_processed_with_raw(
            [_processed_record()],
            [{"claim": "Other claim"}, _raw_record(claim="Different claim")],
            split="dev",
        )

    with pytest.raises(ValueError, match="etiqueta"):
        join_processed_with_raw(
            [_processed_record()],
            [{"claim": "Other claim"}, _raw_record(label="Refuted")],
            split="dev",
        )


def test_join_rejects_out_of_range_and_duplicate_ids():
    with pytest.raises(ValueError, match="fuera de rango"):
        join_processed_with_raw(
            [_processed_record(orig_index=3)],
            [_raw_record()],
            split="dev",
        )

    duplicate = _processed_record()
    with pytest.raises(ValueError, match="duplicado"):
        join_processed_with_raw(
            [duplicate, dict(duplicate)],
            [{"claim": "Other claim"}, _raw_record()],
            split="dev",
        )


def test_join_accepts_calib_records_with_train_split():
    processed = [_processed_record(claim_id="train_1", orig_index=1, split="train")]

    joined, _ = join_processed_with_raw(
        processed,
        [{"claim": "Other"}, _raw_record()],
        split="calib",
    )

    assert len(joined) == 1


def test_extract_qa_features_has_fixed_source_medium_columns():
    record = {
        "questions": [
            {
                "question": "How much?",
                "answers": [
                    {
                        "answer": "10%",
                        "answer_type": "Extractive",
                        "source_url": "https://a.example",
                        "source_medium": "Web text",
                    },
                    {
                        "answer": "More",
                        "answer_type": "Abstractive",
                        "cached_source_url": "https://b.example",
                        "source_medium": "Image/graphic",
                    },
                ],
            },
            {
                "question": "Where?",
                "answers": [
                    {
                        "answer": "Slides",
                        "answer_type": "Boolean",
                        "source_url": "https://c.example",
                        "source_medium": "Slides",
                    }
                ],
            },
        ]
    }

    features = extract_qa_features(record)

    assert features["qa_question_count_gold"] == 2
    assert features["qa_answer_object_count_gold"] == 3
    assert features["qa_answered_question_count_gold"] == 2
    assert features["qa_unique_source_url_count_gold"] == 3
    assert features["qa_answer_type_extractive_count_gold"] == 1
    assert features["qa_answer_type_abstractive_count_gold"] == 1
    assert features["qa_answer_type_boolean_count_gold"] == 1
    assert features["qa_answer_type_unanswerable_count_gold"] == 0
    assert features["qa_source_medium_web_text_count_gold"] == 1
    assert features["qa_source_medium_image_graphic_count_gold"] == 1
    assert features["qa_source_medium_unknown_count_gold"] == 1
    for suffix in SOURCE_MEDIUM_SUFFIXES:
        assert f"qa_source_medium_{suffix}_count_gold" in features


def test_parse_claim_date_handles_aveirtec_day_first_format():
    assert parse_claim_date("25-8-2020") == ("25-8-2020", 2020, 8)
    assert parse_claim_date("") == (None, None, None)
    assert parse_claim_date("not a date") == ("not a date", None, None)


def test_extract_regex_features():
    features = extract_regex_features("It rose 10% to $1,500 on 25-8-2020.")

    assert features["regex_number_count"] == 5
    assert features["regex_percent_count"] == 1
    assert features["regex_currency_count"] == 1
    assert features["regex_date_expression_count"] == 1


def test_build_feature_tables_separates_tables_and_columns():
    records, _ = join_processed_with_raw(
        [_processed_record()],
        [{"claim": "Other"}, _raw_record()],
        split="dev",
    )

    claim_only, evidence_gold = build_feature_tables(
        records,
        _blank_nlp(),
        split="dev",
    )

    assert tuple(claim_only.columns) == CLAIM_ONLY_COLUMNS
    assert tuple(evidence_gold.columns) == EVIDENCE_GOLD_COLUMNS
    assert claim_only.loc[0, "claim_id"] == "dev_1"
    assert claim_only.loc[0, "label"] == "Supported"
    assert claim_only.loc[0, "claim_date_year"] == 2020
    assert evidence_gold.loc[0, "claim_id"] == "dev_1"
    assert evidence_gold.loc[0, "qa_question_count_gold"] == 1


def test_build_split_feature_outputs_writes_parquet_and_manifest(tmp_path):
    processed_path = tmp_path / "dev.json"
    raw_path = tmp_path / "raw_train.json"
    out_dir = tmp_path / "features"

    processed_path.write_text(
        json.dumps([_processed_record()]),
        encoding="utf-8",
    )
    raw_path.write_text(
        json.dumps([{"claim": "Other"}, _raw_record()]),
        encoding="utf-8",
    )

    manifest = build_split_feature_outputs(
        processed_path=processed_path,
        raw_path=raw_path,
        out_dir=out_dir,
        split="dev",
        nlp=_blank_nlp(),
        command_args={"split": "dev"},
    )

    claim_only = pd.read_parquet(out_dir / "dev_claim_only.parquet")
    evidence_gold = pd.read_parquet(out_dir / "dev_evidence_gold.parquet")
    manifest_path = out_dir / "dev_claim_features_manifest.json"

    assert tuple(claim_only.columns) == CLAIM_ONLY_COLUMNS
    assert tuple(evidence_gold.columns) == EVIDENCE_GOLD_COLUMNS
    assert len(claim_only) == len(evidence_gold) == 1
    assert manifest_path.exists()

    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert stored["schema_version"] == "v1"
    assert stored["split"] == "dev"
    assert stored["validation"]["rows"] == 1
    assert stored["validation"]["join"]["matched_answers"] == 1
    assert stored["schema"]["claim_only"] == list(CLAIM_ONLY_COLUMNS)
    assert stored["schema"]["evidence_gold"] == list(EVIDENCE_GOLD_COLUMNS)
    assert stored["inputs"]["processed"]["rows"] == 1
    assert stored["inputs"]["raw"]["rows"] == 2
    assert stored["outputs"]["claim_only"]["sha256"]
    assert stored["outputs"]["evidence_gold"]["sha256"]
    assert manifest["manifest_path"] == str(manifest_path)


def test_load_spacy_model_reports_install_command_when_missing():
    with pytest.raises(RuntimeError, match="spacy download en_core_web_sm"):
        load_spacy_model("modelo_inexistente")


def test_cli_registers_build_claim_features():
    assert COMMANDS["build-claim-features"] == "build_claim_features.py"
