import json

import pandas as pd

from tfm_claim_detection.experiments.runner_state import (
    load_completed_ids,
    sample_claims_by_class,
    summarize_results,
)


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)


def test_load_completed_ids_skips_errors_and_corrupt_lines(tmp_path):
    path = tmp_path / "results.jsonl"

    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "experiment_id": "ok_1",
            "error_type": None,
        }) + "\n")
        f.write(json.dumps({
            "experiment_id": "err_1",
            "error_type": "RuntimeError",
        }) + "\n")
        f.write("{linea corrupta\n")
        f.write(json.dumps({
            "experiment_id": "ok_2",
            "error_type": None,
        }) + "\n")

    completed = load_completed_ids(path)

    assert completed == {"ok_1", "ok_2"}

    # El archivo reparado solo conserva filas completadas.
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    assert [r["experiment_id"] for r in records] == ["ok_1", "ok_2"]


def test_load_completed_ids_missing_file_returns_empty(tmp_path):
    assert load_completed_ids(tmp_path / "missing.jsonl") == set()


def test_sample_claims_by_class_respects_per_class_limit():
    rows = []
    for label, n in [("Supported", 5), ("Refuted", 3)]:
        for i in range(n):
            rows.append({
                "claim_id": f"{label}_{i}",
                "label": label,
                "experiment_id": f"{label}_{i}_E0",
            })

    df = pd.DataFrame(rows)
    sampled = sample_claims_by_class(df, n_per_class=2, seed=42)

    counts = sampled.drop_duplicates("claim_id")["label"].value_counts()
    assert counts["Supported"] == 2
    assert counts["Refuted"] == 2
    assert len(sampled) == 4


def test_summarize_results_aggregates_by_model(tmp_path):
    path = tmp_path / "results.jsonl"
    _write_jsonl(path, [
        {
            "model_id": "m1",
            "valid_output": True,
            "error_type": None,
            "latency": 1.0,
            "input_tokens": 10,
            "output_tokens": 1,
        },
        {
            "model_id": "m1",
            "valid_output": False,
            "error_type": "RuntimeError",
            "latency": None,
            "input_tokens": None,
            "output_tokens": None,
        },
        {
            "model_id": "m2",
            "valid_output": True,
            "error_type": None,
            "latency": 2.0,
            "input_tokens": 20,
            "output_tokens": 2,
        },
    ])

    summary = summarize_results(path, ["m1", "m2"])

    assert summary["m1"]["total"] == 2
    assert summary["m1"]["valid"] == 1
    assert summary["m1"]["errors"] == 1
    assert summary["m2"]["total"] == 1
    assert summary["m2"]["valid"] == 1
    assert summary["m2"]["latency"] == 2.0
