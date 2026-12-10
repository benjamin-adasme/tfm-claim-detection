"""Construcción homogénea de registros de predicción.

Centraliza el esquema de salida de los runners para que incluyan la
etiqueta real (``y_true``), los logits y las probabilidades de clase,
además de la salida generada y su validación.
"""

from tfm_claim_detection.models.labels import CODE_TO_LABEL, LABEL_TO_CODE

# Columnas presentes solo en ciertos experimentos (p.ej. robustez de orden o
# cantidad de evidencia). Se copian al registro únicamente cuando existen en la
# fila de entrada, de modo que el esquema del experimento principal no cambia.
OPTIONAL_METADATA_COLUMNS = (
    "condition_id",
    "experiment_type",
    "evidence_order",
    "evidence_quantity",
    "n_qa",
)


def _canonical_label(code):
    if code is None:
        return None
    return CODE_TO_LABEL.get(code)


def _true_labels(row):
    y_true = row.get("label")
    y_true_code = LABEL_TO_CODE.get(y_true) if y_true is not None else None
    return y_true, y_true_code


def _base_metadata(row, model_id):
    y_true, y_true_code = _true_labels(row)

    metadata = {
        "experiment_id": row["experiment_id"],
        "claim_id": row["claim_id"],
        "model_id": model_id,
        "family": row["family"],
        "size": row["size"],
        "adaptation": row["adaptation"],
        "evidence_condition": row["evidence_condition"],
        "y_true": y_true,
        "y_true_code": y_true_code,
    }

    for column in OPTIONAL_METADATA_COLUMNS:
        if column in row and row[column] is not None:
            metadata[column] = row[column]

    return metadata


def build_prediction_record(row, model_id, gen_result, parsed, validation):
    """Construye el registro completo de una predicción válida o inválida."""
    record = _base_metadata(row, model_id)

    record.update({
        # Salida de generación
        "raw_response": gen_result["raw_response"],
        "generated_token_ids": gen_result["generated_token_ids"],
        "first_generated_token_id": gen_result["first_generated_token_id"],
        "first_generated_token_label": (
            gen_result["first_generated_token_label"]
        ),
        "input_tokens": gen_result["input_tokens"],
        "output_tokens": gen_result["output_tokens"],
        "latency": gen_result["latency"],

        # Restricción del primer token
        "constrain_first_token": gen_result["constrain_first_token"],
        "allowed_first_token_ids": (
            gen_result["allowed_first_token_ids"]
        ),
        "first_token_matches_class": (
            gen_result["first_token_matches_class"]
        ),
        "first_token_matches_logits_argmax": (
            gen_result["first_token_matches_logits_argmax"]
        ),

        # Puntuaciones de clasificación
        "class_labels": gen_result["class_labels"],
        "class_token_ids": gen_result["class_token_ids"],
        "class_logits": gen_result["class_logits"],
        "class_probabilities_raw": (
            gen_result["class_probabilities_raw"]
        ),
        "predicted_class_from_logits": (
            gen_result["predicted_class_from_logits"]
        ),
        "predicted_label_from_logits": _canonical_label(
            gen_result["predicted_class_from_logits"]
        ),
        "scoring_method": gen_result.get("scoring_method"),
        "scoring_latency": gen_result.get("scoring_latency"),

        # Salida parseada y validación
        "label_parsed": parsed["label"],
        "label_parsed_name": _canonical_label(parsed["label"]),
        "parse_valid": parsed["parse_valid"],
        "parse_error": parsed.get("parse_error"),
        "raw_json": parsed.get("raw_json"),
        "valid_output": validation["valid_output"],

        # Error de ejecución (None si la predicción se completó)
        "error_type": None,
        "error_message": None,
    })

    return record


def build_error_record(row, model_id, error):
    """Registro para una inferencia que falló antes de completarse."""
    record = _base_metadata(row, model_id)

    record.update({
        "raw_response": None,
        "generated_token_ids": None,
        "first_generated_token_id": None,
        "first_generated_token_label": None,
        "input_tokens": None,
        "output_tokens": None,
        "latency": None,

        "constrain_first_token": None,
        "allowed_first_token_ids": None,
        "first_token_matches_class": None,
        "first_token_matches_logits_argmax": None,

        "class_labels": None,
        "class_token_ids": None,
        "class_logits": None,
        "class_probabilities_raw": None,
        "predicted_class_from_logits": None,
        "predicted_label_from_logits": None,
        "scoring_method": None,
        "scoring_latency": None,

        "label_parsed": None,
        "label_parsed_name": None,
        "parse_valid": False,
        "parse_error": None,
        "raw_json": None,
        "valid_output": False,

        "error_type": type(error).__name__,
        "error_message": str(error),
    })

    return record
