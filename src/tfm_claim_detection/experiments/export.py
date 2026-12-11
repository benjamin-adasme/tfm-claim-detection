"""Proyección analítica de resultados de inferencia para el análisis en R.

El JSONL de resultados es la fuente inmutable; este módulo construye una
proyección tabular plana, tipada y versionada (``SCHEMA_VERSION``) con las
claves estables ``condition_key`` y ``sample_key``.

Contrato resumido:

- ``condition_key = model_id | evidence_condition | adaptation | perturbation``
  identifica una celda experimental (no incluye ``claim_id``).
- ``sample_key = claim_id | model_id | adaptation`` es la unidad de
  emparejamiento para el bootstrap y el modelo mixto.
- ``perturbation`` es ``none`` en el experimento principal, ``order:*`` en
  robustez de orden y ``quantity:*`` en robustez de cantidad.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from tfm_claim_detection.experiments.run_manifest import (
    git_metadata,
    sha256_file,
)
from tfm_claim_detection.models.labels import CLASS_CODES, LABEL_TO_CODE

SCHEMA_VERSION = "v1"
DELIMITER = "|"

ALLOWED_FAMILY = {"qwen", "mistral", "ibm"}
ALLOWED_SIZE = {"small", "large"}
ALLOWED_ADAPTATION = {"zero_shot", "few_shot"}
ALLOWED_EVIDENCE = {"E0", "E1", "E2", "E3", "E4"}
EXPECTED_SCOPE_KEYS = {"main": 60, "robustness": 48}

PREDICTION_COLUMNS = (
    "run_id",
    "schema_version",
    "experiment_scope",
    "experiment_id",
    "claim_id",
    "condition_id",
    "condition_key",
    "sample_key",
    "perturbation",
    "model_id",
    "family",
    "size",
    "adaptation",
    "evidence_condition",
    "experiment_type",
    "evidence_order",
    "evidence_quantity",
    "n_qa",
    "y_true",
    "y_true_code",
    "y_pred_code",
    "y_pred",
    "y_pred_logits_code",
    "evaluable",
    "is_correct",
    "p_a",
    "p_b",
    "p_c",
    "p_d",
    "logit_a",
    "logit_b",
    "logit_c",
    "logit_d",
    "predicted_confidence",
    "valid_output",
    "parse_valid",
    "error_type",
    "input_tokens",
    "output_tokens",
    "latency",
    "cluster_id",
    "seed",
)

CLAIM_COLUMNS = (
    "claim_id",
    "split",
    "claim",
    "label",
    "y_true_code",
    "cluster_id",
    "cluster_size",
    "claim_date",
    "speaker",
    "location_ISO_code",
)

CLUSTER_COLUMNS = ("cluster_id", "n_claims", "claim_ids")

NULLABLE_BOOL = ("evaluable", "is_correct", "valid_output", "parse_valid")
NULLABLE_FLOAT = (
    "evidence_quantity",
    "p_a",
    "p_b",
    "p_c",
    "p_d",
    "logit_a",
    "logit_b",
    "logit_c",
    "logit_d",
    "predicted_confidence",
    "latency",
)
NULLABLE_INT = (
    "n_qa",
    "input_tokens",
    "output_tokens",
    "cluster_id",
    "seed",
)


def _require(record, field):
    value = record.get(field)
    if value is None or value == "":
        raise ValueError(
            f"Falta {field} en {record.get('experiment_id')}"
        )
    return value


def normalize_record(record):
    """Completa ``experiment_type`` y normaliza main a sus valores canónicos."""
    normalized = dict(record)

    if not normalized.get("experiment_type"):
        normalized["experiment_type"] = "main"

    if normalized["experiment_type"] == "main":
        normalized["experiment_scope"] = "main"
        normalized["evidence_order"] = (
            normalized.get("evidence_order") or "original"
        )
        if normalized.get("evidence_quantity") is None:
            normalized["evidence_quantity"] = 1.0
    else:
        normalized["experiment_scope"] = "robustness"

    return normalized


def perturbation(record):
    """Token canónico que distingue las variantes de una misma celda base."""
    experiment_type = record.get("experiment_type") or "main"

    if experiment_type == "main":
        return "none"

    if experiment_type == "order_robustness":
        order = record.get("evidence_order") or "original"
        return f"order:{order}"

    if experiment_type == "quantity_robustness":
        quantity = record.get("evidence_quantity")
        if quantity is None:
            raise ValueError(
                "quantity_robustness sin evidence_quantity en "
                f"{record.get('experiment_id')}"
            )
        return f"quantity:{float(quantity):.2f}"

    raise ValueError(
        f"experiment_type desconocido: {experiment_type} "
        f"({record.get('experiment_id')})"
    )


def _join(*parts):
    for part in parts:
        if DELIMITER in str(part):
            raise ValueError(
                f"Componente con delimitador {DELIMITER!r}: {part!r}"
            )
    return DELIMITER.join(str(part) for part in parts)


def condition_key(record):
    """Clave de celda experimental: modelo × evidencia × adaptación × perturbación."""
    return _join(
        _require(record, "model_id"),
        _require(record, "evidence_condition"),
        _require(record, "adaptation"),
        perturbation(normalize_record(record)),
    )


def sample_key(record):
    """Unidad de emparejamiento: claim × modelo × adaptación."""
    return _join(
        _require(record, "claim_id"),
        _require(record, "model_id"),
        _require(record, "adaptation"),
    )


def flatten_probabilities(record):
    """Aplana probabilidades y logits a columnas canónicas ``p_a..p_d``."""
    labels = record.get("class_labels") or list(CLASS_CODES)
    probabilities = record.get("class_probabilities_raw")
    logits = record.get("class_logits")

    if probabilities is not None and len(labels) != len(probabilities):
        raise ValueError(
            "class_labels y class_probabilities_raw desalineados en "
            f"{record.get('experiment_id')}"
        )
    if logits is not None and len(labels) != len(logits):
        raise ValueError(
            "class_labels y class_logits desalineados en "
            f"{record.get('experiment_id')}"
        )

    probability_by_code = (
        dict(zip(labels, probabilities, strict=True))
        if probabilities is not None
        else {}
    )
    logit_by_code = (
        dict(zip(labels, logits, strict=True)) if logits is not None else {}
    )

    flattened = {}
    for code in CLASS_CODES:
        key = code.lower()

        if probabilities is None:
            flattened[f"p_{key}"] = None
        else:
            if code not in probability_by_code:
                raise ValueError(
                    f"Falta la clase {code} en class_probabilities_raw"
                )
            flattened[f"p_{key}"] = float(probability_by_code[code])

        if logits is None:
            flattened[f"logit_{key}"] = None
        else:
            if code not in logit_by_code:
                raise ValueError(f"Falta la clase {code} en class_logits")
            flattened[f"logit_{key}"] = float(logit_by_code[code])

    return flattened


def derive_outcomes(record):
    """Deriva la predicción canónica, ``evaluable`` e ``is_correct``."""
    y_pred_code = record.get("label_parsed")
    y_true_code = record.get("y_true_code")

    evaluable = (
        record.get("error_type") is None
        and bool(record.get("valid_output"))
        and y_pred_code in CLASS_CODES
        and y_true_code in CLASS_CODES
    )

    probabilities = [
        record.get(f"p_{code.lower()}") for code in CLASS_CODES
    ]
    confidence = (
        max(probabilities)
        if all(value is not None for value in probabilities)
        else None
    )

    return {
        "y_pred_code": y_pred_code,
        "y_pred": record.get("label_parsed_name"),
        "y_pred_logits_code": record.get(
            "predicted_class_from_logits"
        ),
        "evaluable": evaluable,
        "is_correct": (
            y_pred_code == y_true_code if evaluable else None
        ),
        "predicted_confidence": confidence,
    }


def build_row(record, claim_to_cluster, run_id, seed=None):
    """Construye una fila del esquema ``predictions``."""
    normalized = normalize_record(record)

    claim_id = _require(normalized, "claim_id")
    cluster_id = claim_to_cluster.get(claim_id)
    if cluster_id is None:
        raise ValueError(f"claim sin cluster: {claim_id}")

    row = {
        "run_id": run_id,
        "schema_version": SCHEMA_VERSION,
        "experiment_scope": normalized["experiment_scope"],
        "experiment_id": _require(normalized, "experiment_id"),
        "claim_id": claim_id,
        "condition_id": normalized.get("condition_id"),
        "condition_key": condition_key(normalized),
        "sample_key": sample_key(normalized),
        "perturbation": perturbation(normalized),
        "model_id": normalized["model_id"],
        "family": normalized["family"],
        "size": normalized["size"],
        "adaptation": normalized["adaptation"],
        "evidence_condition": normalized["evidence_condition"],
        "experiment_type": normalized["experiment_type"],
        "evidence_order": normalized.get("evidence_order"),
        "evidence_quantity": normalized.get("evidence_quantity"),
        "n_qa": normalized.get("n_qa"),
        "y_true": normalized.get("y_true"),
        "y_true_code": normalized.get("y_true_code"),
        "valid_output": normalized.get("valid_output"),
        "parse_valid": normalized.get("parse_valid"),
        "error_type": normalized.get("error_type"),
        "input_tokens": normalized.get("input_tokens"),
        "output_tokens": normalized.get("output_tokens"),
        "latency": normalized.get("latency"),
        "cluster_id": cluster_id,
        "seed": seed,
    }

    row.update(flatten_probabilities(normalized))
    row.update(derive_outcomes({**normalized, **row}))

    return row


def build_claims_table(split, index):
    """Construye la tabla ``claims`` con cluster y tamaño de cluster."""
    cluster_sizes = {
        claim_id: len(claim_ids)
        for claim_ids in index.get("clusters", {}).values()
        for claim_id in claim_ids
    }
    claim_to_cluster = index.get("claim_to_cluster", {})

    rows = []
    for claim in split:
        claim_id = claim["claim_id"]
        label = claim.get("label")
        rows.append({
            "claim_id": claim_id,
            "split": claim.get("split"),
            "claim": claim.get("claim"),
            "label": label,
            "y_true_code": LABEL_TO_CODE.get(label),
            "cluster_id": claim_to_cluster.get(claim_id),
            "cluster_size": cluster_sizes.get(claim_id),
            "claim_date": claim.get("claim_date"),
            "speaker": claim.get("speaker"),
            "location_ISO_code": claim.get("location_ISO_code"),
        })

    return rows


def build_clusters_table(index):
    """Construye la tabla ``clusters`` a partir del índice de near-duplicates."""
    clusters = index.get("clusters", {})
    return [
        {
            "cluster_id": int(cluster_id),
            "n_claims": len(claim_ids),
            "claim_ids": ";".join(claim_ids),
        }
        for cluster_id, claim_ids in sorted(
            clusters.items(), key=lambda item: int(item[0])
        )
    ]


def read_results(path):
    """Lee un JSONL tolerando líneas corruptas y reporta cuántas descartó."""
    rows = []
    corrupt_lines = 0

    with open(path, encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                corrupt_lines += 1

    return rows, {
        "rows_read": len(rows),
        "corrupt_lines": corrupt_lines,
    }


def validate_export(rows, expected_scope_keys=None):
    """Valida unicidad, niveles, probabilidades y cardinalidad por scope."""
    if expected_scope_keys is None:
        expected_scope_keys = EXPECTED_SCOPE_KEYS

    if not rows:
        raise ValueError("No hay filas para exportar")

    seen_experiments = set()
    seen_cells = set()
    condition_keys = set()
    sample_keys = set()
    scope_keys = {}
    by_model = {}
    evaluable = 0

    for row in rows:
        experiment_id = row["experiment_id"]
        if experiment_id in seen_experiments:
            raise ValueError(
                f"experiment_id duplicado: {experiment_id}"
            )
        seen_experiments.add(experiment_id)

        cell = (row["condition_key"], row["claim_id"])
        if cell in seen_cells:
            raise ValueError(f"Celda duplicada: {cell}")
        seen_cells.add(cell)

        if row["family"] not in ALLOWED_FAMILY:
            raise ValueError(
                f"family inválida: {row['family']} ({experiment_id})"
            )
        if row["size"] not in ALLOWED_SIZE:
            raise ValueError(
                f"size inválido: {row['size']} ({experiment_id})"
            )
        if row["adaptation"] not in ALLOWED_ADAPTATION:
            raise ValueError(
                f"adaptation inválida: {row['adaptation']} "
                f"({experiment_id})"
            )
        if row["evidence_condition"] not in ALLOWED_EVIDENCE:
            raise ValueError(
                "evidence_condition inválida: "
                f"{row['evidence_condition']} ({experiment_id})"
            )

        probabilities = [
            row[f"p_{code.lower()}"] for code in CLASS_CODES
        ]
        present = [
            value for value in probabilities if value is not None
        ]
        if present and len(present) != len(CLASS_CODES):
            raise ValueError(
                f"Probabilidades parciales en {experiment_id}"
            )
        if present and abs(sum(present) - 1.0) > 1e-6:
            raise ValueError(
                f"Probabilidades no suman 1 en {experiment_id}"
            )

        condition_keys.add(row["condition_key"])
        sample_keys.add(row["sample_key"])
        scope_keys.setdefault(
            row["experiment_scope"], set()
        ).add(row["condition_key"])
        by_model[row["model_id"]] = (
            by_model.get(row["model_id"], 0) + 1
        )
        if row["evaluable"]:
            evaluable += 1

    for scope, expected in expected_scope_keys.items():
        if scope not in scope_keys:
            continue
        found = len(scope_keys[scope])
        if found != expected:
            raise ValueError(
                f"{scope}: {found} condition_key (esperado {expected})"
            )

    return {
        "rows": len(rows),
        "evaluable": evaluable,
        "not_evaluable": len(rows) - evaluable,
        "condition_keys": len(condition_keys),
        "sample_keys": len(sample_keys),
        "by_scope": {
            scope: len(keys) for scope, keys in scope_keys.items()
        },
        "by_model": by_model,
    }


def _run_id(out_dir, results):
    """Deriva un identificador de run desde el manifiesto o el directorio."""
    out = Path(out_dir).resolve()
    results_dir = Path(results).resolve().parent
    run_name = results_dir.name

    for candidate in (
        out / "run_manifest.json",
        out.parent / "run_manifest.json",
        results_dir / "run_manifest.json",
    ):
        if not candidate.exists():
            continue
        manifest = json.loads(candidate.read_text(encoding="utf-8"))
        commit = (manifest.get("git") or {}).get("commit")
        if commit:
            return f"{run_name}@{commit[:7]}"

    return run_name


def _write_frame(frame, out_dir, basename, fmt):
    if fmt == "parquet":
        frame.to_parquet(out_dir / f"{basename}.parquet", index=False)
    else:
        frame.to_csv(
            out_dir / f"{basename}.csv",
            index=False,
            na_rep="",
        )


def _write_predictions(rows, out_dir, fmt):
    frame = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    for column in NULLABLE_BOOL:
        frame[column] = frame[column].astype("boolean")
    for column in NULLABLE_FLOAT:
        frame[column] = frame[column].astype("Float64")
    for column in NULLABLE_INT:
        frame[column] = frame[column].astype("Int64")
    _write_frame(frame, out_dir, "predictions", fmt)


def _write_claims(rows, out_dir, fmt):
    frame = pd.DataFrame(rows, columns=CLAIM_COLUMNS)
    frame["cluster_id"] = frame["cluster_id"].astype("Int64")
    frame["cluster_size"] = frame["cluster_size"].astype("Int64")
    _write_frame(frame, out_dir, "claims", fmt)


def _write_clusters(rows, out_dir, fmt):
    frame = pd.DataFrame(rows, columns=CLUSTER_COLUMNS)
    frame["cluster_id"] = frame["cluster_id"].astype("Int64")
    frame["n_claims"] = frame["n_claims"].astype("Int64")
    _write_frame(frame, out_dir, "clusters", fmt)


def export_run(
    results,
    clusters,
    claims,
    out_dir,
    fmt="csv",
    seed=None,
    strict_cardinality=True,
):
    """Exporta un run a tablas planas y escribe ``analysis_manifest.json``."""
    if fmt not in {"csv", "parquet"}:
        raise ValueError(f"Formato no soportado: {fmt}")

    raw, read_stats = read_results(results)
    if not raw:
        raise ValueError(f"Sin resultados en {results}")

    index = json.loads(Path(clusters).read_text(encoding="utf-8"))
    split = json.loads(Path(claims).read_text(encoding="utf-8"))

    claim_to_cluster = index.get("claim_to_cluster", {})
    missing_clusters = [
        claim["claim_id"]
        for claim in split
        if claim["claim_id"] not in claim_to_cluster
    ]
    if missing_clusters:
        preview = ", ".join(missing_clusters[:5])
        raise ValueError(
            f"{len(missing_clusters)} claims sin cluster "
            f"(ej.: {preview})"
        )

    run_id = _run_id(out_dir, results)

    rows = [
        build_row(record, claim_to_cluster, run_id, seed=seed)
        for record in raw
    ]

    expected = EXPECTED_SCOPE_KEYS if strict_cardinality else {}
    report = validate_export(rows, expected_scope_keys=expected)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    _write_predictions(rows, out, fmt)
    _write_claims(build_claims_table(split, index), out, fmt)
    _write_clusters(build_clusters_table(index), out, fmt)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "command": "export_analysis",
        "git": git_metadata(),
        "schema": {
            "predictions": list(PREDICTION_COLUMNS),
            "claims": list(CLAIM_COLUMNS),
            "clusters": list(CLUSTER_COLUMNS),
        },
        "inputs": {
            "results": {
                "path": str(results),
                "sha256": sha256_file(Path(results)),
                **read_stats,
            },
            "clusters": {
                "path": str(clusters),
                "sha256": sha256_file(Path(clusters)),
            },
            "claims": {
                "path": str(claims),
                "sha256": sha256_file(Path(claims)),
            },
        },
        "validation": report,
    }

    (out / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return manifest
