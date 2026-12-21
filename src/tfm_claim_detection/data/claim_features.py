"""Construye tablas de features a nivel de claim para AVeriTeC.

La extracción parte de los splits procesados (``data/processed``), que aportan
``claim_id``, ``split`` y ``orig_index``. Como ``prepare.py`` elimina algunos
campos de la evidencia gold (URLs y medio de las respuestas, estrategias de
verificación y ``required_reannotation``), se enlaza cada registro procesado con
el registro crudo correspondiente en ``data/raw`` usando ``orig_index`` y se
verifica que claim y etiqueta coinciden.

La salida se separa en dos tablas con esquema estable, ambas enlazables por
``(split, claim_id)``:

- ``<split>_claim_only.parquet``: texto del claim, features regex, features
  sintácticas/lexicales de spaCy y metadatos del claim.
- ``<split>_evidence_gold.parquet``: features derivadas de las preguntas y
  respuestas gold. No deben usarse como predictores en condiciones sin QA
  (E0 y E2), porque se filtraría información de la evidencia gold.

Cada ejecución escribe además ``<split>_claim_features_manifest.json`` con
hashes de entradas/salidas, esquema, versión del modelo spaCy, metadatos de git
y validaciones del join.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict, deque
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

from tfm_claim_detection.data.prepare import norm_claim
from tfm_claim_detection.experiments.run_manifest import (
    environment_metadata,
    git_metadata,
    sha256_file,
)

SCHEMA_VERSION = "v1"

RAW_SPLIT_FOR_SPLIT = {
    "train": "train",
    "calib": "train",
    "dev": "dev",
}

# ``prepare.py`` parte calib de train y conserva ``split = "train"`` en sus
# registros; se acepta tanto ese valor como "calib".
ALLOWED_PROCESSED_SPLITS = {
    "train": {"train"},
    "calib": {"train", "calib"},
    "dev": {"dev"},
}

DEFAULT_SPACY_MODEL = "en_core_web_sm"

WORD_RE = re.compile(r"\b[\w]+(?:['’-][\w]+)*\b", flags=re.UNICODE)
NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?%?")
PERCENT_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?\s*%")
CURRENCY_RE = re.compile(
    r"(?:[$€£¥]\s?\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s?"
    r"(?:USD|EUR|GBP|CLP|CAD|AUD))",
    flags=re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?"
    r")\b",
    flags=re.IGNORECASE,
)

ENTITY_LABELS = {
    "PERSON": "person",
    "ORG": "org",
    "GPE": "gpe",
    "LOC": "loc",
    "DATE": "date",
    "TIME": "time",
    "MONEY": "money",
    "PERCENT": "percent",
    "CARDINAL": "cardinal",
    "ORDINAL": "ordinal",
    "NORP": "norp",
    "EVENT": "event",
    "PRODUCT": "product",
    "WORK_OF_ART": "work_of_art",
    "LAW": "law",
    "LANGUAGE": "language",
    "FAC": "facility",
}

POS_TAGS = ("NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "PRON", "NUM")
SUBORDINATING_DEPS = {
    "advcl",
    "ccomp",
    "xcomp",
    "acl",
    "relcl",
    "csubj",
}

SOURCE_MEDIUM_SUFFIXES = (
    "web_text",
    "pdf",
    "metadata",
    "web_table",
    "image_graphic",
    "video",
    "audio",
    "other",
    "unknown",
)

SOURCE_MEDIUM_LABELS = {
    "web_text": "web text",
    "pdf": "pdf",
    "metadata": "metadata",
    "web_table": "web table",
    "image_graphic": "image graphic",
    "video": "video",
    "audio": "audio",
    "other": "other",
}

ANSWER_TYPES = ("abstractive", "extractive", "boolean", "unanswerable")

CLAIM_ONLY_COLUMNS = (
    "claim_id",
    "split",
    "orig_index",
    "duplicate_group_id",
    "claim",
    "claim_char_count",
    "claim_word_count_regex",
    "claim_avg_word_length",
    "regex_number_count",
    "regex_percent_count",
    "regex_currency_count",
    "regex_date_expression_count",
    "spacy_token_count",
    "sentence_count_spacy",
    "mean_sentence_tokens",
    "max_sentence_tokens",
    "entity_count",
    "unique_entity_count",
    "entity_density_per_100_tokens",
    "syntactic_mean_tree_depth",
    "syntactic_max_tree_depth",
    "syntactic_mean_dependency_distance",
    "subordinate_clause_token_count",
    *tuple(f"pos_{pos.lower()}_count" for pos in POS_TAGS),
    *tuple(f"ner_{suffix}_count" for suffix in ENTITY_LABELS.values()),
    "claim_date_raw",
    "claim_date_year",
    "claim_date_month",
    "speaker",
    "reporting_source",
    "location_ISO_code",
    "claim_types",
    "fact_checking_strategies",
    "required_reannotation",
    "label",
)

EVIDENCE_GOLD_COLUMNS = (
    "claim_id",
    "split",
    "qa_question_count_gold",
    "qa_answer_object_count_gold",
    "qa_answered_question_count_gold",
    "qa_unanswered_question_count_gold",
    "qa_answer_coverage_gold",
    "qa_question_word_count_total_gold",
    "qa_question_word_count_mean_gold",
    "qa_answer_word_count_total_gold",
    "qa_answer_word_count_mean_gold",
    "qa_answer_word_count_max_gold",
    "qa_unique_source_url_count_gold",
    *tuple(f"qa_answer_type_{answer_type}_count_gold" for answer_type in ANSWER_TYPES),
    *tuple(
        f"qa_source_medium_{suffix}_count_gold" for suffix in SOURCE_MEDIUM_SUFFIXES
    ),
)


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def as_text(value: Any) -> str:
    """Convierte valores anulables en una cadena segura."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def as_list(value: Any) -> list:
    """Normaliza campos JSON anulables o escalares a una lista."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def sha256_text(text: str) -> str:
    """Devuelve el SHA-256 hexadecimal de ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_records(path: Path) -> list[dict]:
    """Carga un JSON array/objeto o JSONL y valida que sean objetos."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        raise ValueError(f"El archivo de entrada está vacío: {path}")

    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            records = obj
        elif isinstance(obj, dict):
            if isinstance(obj.get("data"), list):
                records = obj["data"]
            elif isinstance(obj.get("claims"), list):
                records = obj["claims"]
            else:
                records = [obj]
        else:
            raise ValueError("El JSON de nivel superior debe ser un objeto o un array.")
    except json.JSONDecodeError:
        records = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSONL inválido en la línea {line_number}: {exc}"
                ) from exc
            if not isinstance(item, dict):
                raise ValueError(
                    f"La línea {line_number} del JSONL no es un objeto JSON."
                ) from None
            records.append(item)

    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Todos los registros del dataset deben ser objetos JSON.")
    return records


# ---------------------------------------------------------------------------
# Join processed <-> raw
# ---------------------------------------------------------------------------


def _norm_key(value: Any) -> str:
    return re.sub(r"\s+", " ", as_text(value)).strip().casefold()


def _enrich_questions(
    processed_questions: list,
    raw_questions: list,
) -> tuple[list[dict], int]:
    """Copia las respuestas procesadas añadiendo sus fuentes del registro crudo."""
    raw_by_question: dict[str, deque] = defaultdict(deque)
    for raw_question in as_list(raw_questions):
        if not isinstance(raw_question, dict):
            continue
        raw_by_question[_norm_key(raw_question.get("question"))].append(raw_question)

    enriched_questions: list[dict] = []
    matched_answers = 0

    for question in as_list(processed_questions):
        if not isinstance(question, dict):
            continue
        new_question = dict(question)
        question_key = _norm_key(question.get("question"))
        candidates = raw_by_question.get(question_key)
        raw_question = candidates.popleft() if candidates else None

        raw_by_answer: dict[str, deque] = defaultdict(deque)
        if raw_question is not None:
            for raw_answer in as_list(raw_question.get("answers")):
                if isinstance(raw_answer, dict):
                    raw_by_answer[_norm_key(raw_answer.get("answer"))].append(
                        raw_answer
                    )

        new_answers: list[dict] = []
        for answer in as_list(question.get("answers")):
            if not isinstance(answer, dict):
                continue
            new_answer = dict(answer)
            answer_key = _norm_key(answer.get("answer"))
            answer_candidates = raw_by_answer.get(answer_key)
            raw_answer = answer_candidates.popleft() if answer_candidates else None
            if raw_answer is not None:
                for field in ("source_url", "cached_source_url", "source_medium"):
                    if field in raw_answer:
                        new_answer[field] = raw_answer.get(field)
                matched_answers += 1
            new_answers.append(new_answer)

        new_question["answers"] = new_answers
        enriched_questions.append(new_question)

    return enriched_questions, matched_answers


def join_processed_with_raw(
    processed_records: list[dict],
    raw_records: list[dict],
    split: str,
) -> tuple[list[dict], dict]:
    """Enlaza cada registro procesado con su fila cruda vía ``orig_index``.

    Verifica que el claim normalizado y la etiqueta (cuando existe en ambos
    lados) coinciden. Devuelve los registros enriquecidos y estadísticas del
    join para el manifiesto.
    """
    if not processed_records:
        raise ValueError("El split procesado no contiene registros.")

    seen_ids: set[str] = set()
    joined: list[dict] = []
    matched_answers = 0

    for row_number, processed in enumerate(processed_records):
        claim_id = as_text(processed.get("claim_id"))
        if not claim_id:
            raise ValueError(f"El registro procesado {row_number} no tiene claim_id.")
        if claim_id in seen_ids:
            raise ValueError(f"claim_id duplicado en el split: {claim_id}")
        seen_ids.add(claim_id)

        record_split = as_text(processed.get("split"))
        allowed_splits = ALLOWED_PROCESSED_SPLITS.get(split, {split})
        if record_split and record_split not in allowed_splits:
            raise ValueError(
                f"El registro {claim_id} pertenece al split "
                f"'{record_split}', no a '{split}'."
            )

        raw_index = processed.get("orig_index")
        if not isinstance(raw_index, int) or isinstance(raw_index, bool):
            raise ValueError(f"El registro {claim_id} no tiene un orig_index entero.")
        if raw_index < 0 or raw_index >= len(raw_records):
            raise ValueError(
                f"orig_index fuera de rango para {claim_id}: {raw_index} "
                f"(raw tiene {len(raw_records)} filas)."
            )

        raw_record = raw_records[raw_index]
        processed_claim = as_text(processed.get("claim"))
        raw_claim = as_text(raw_record.get("claim"))
        if norm_claim(processed_claim) != norm_claim(raw_claim):
            raise ValueError(
                f"El claim de {claim_id} no coincide con raw[{raw_index}]. "
                "¿Se regeneró data/processed sin actualizar data/raw?"
            )

        processed_label = processed.get("label")
        raw_label = raw_record.get("label")
        if (
            processed_label is not None
            and raw_label is not None
            and as_text(processed_label) != as_text(raw_label)
        ):
            raise ValueError(
                f"La etiqueta de {claim_id} no coincide con raw[{raw_index}]."
            )

        enriched = dict(processed)
        enriched["fact_checking_strategies"] = raw_record.get(
            "fact_checking_strategies"
        )
        enriched["required_reannotation"] = raw_record.get("required_reannotation")
        enriched_questions, matched = _enrich_questions(
            processed.get("questions", []),
            raw_record.get("questions", []),
        )
        enriched["questions"] = enriched_questions
        matched_answers += matched
        joined.append(enriched)

    stats = {
        "key": "orig_index",
        "processed_rows": len(processed_records),
        "raw_rows": len(raw_records),
        "matched_rows": len(joined),
        "matched_answers": matched_answers,
        "unique_claim_ids": len(seen_ids),
        "claim_text_verified": True,
        "label_verified": True,
    }
    return joined, stats


# ---------------------------------------------------------------------------
# Features de texto, spaCy, QA y metadatos
# ---------------------------------------------------------------------------


def extract_regex_features(text: str) -> dict[str, int]:
    """Cuenta expresiones numéricas, porcentajes, monedas y fechas."""
    return {
        "regex_number_count": len(NUMBER_RE.findall(text)),
        "regex_percent_count": len(PERCENT_RE.findall(text)),
        "regex_currency_count": len(CURRENCY_RE.findall(text)),
        "regex_date_expression_count": len(DATE_RE.findall(text)),
    }


def extract_spacy_features(doc) -> dict[str, Any]:
    """Extrae features de longitud, entidades, POS y dependencias de spaCy."""
    tokens = [token for token in doc if not token.is_space and not token.is_punct]
    sentences = list(doc.sents)

    token_count = len(tokens)
    sentence_count = len(sentences)
    sentence_lengths = [
        sum(1 for token in sentence if not token.is_space and not token.is_punct)
        for sentence in sentences
    ]

    entities = list(doc.ents)
    entity_texts = {
        re.sub(r"\s+", " ", entity.text).strip().casefold()
        for entity in entities
        if entity.text.strip()
    }
    entity_counts = Counter(entity.label_ for entity in entities)

    depths = []
    dependency_distances = []
    for token in tokens:
        depth = 0
        current = token
        visited = set()
        while current.head != current and current.i not in visited:
            visited.add(current.i)
            depth += 1
            current = current.head
        depths.append(depth)
        if token.head != token:
            dependency_distances.append(abs(token.i - token.head.i))

    features: dict[str, Any] = {
        "spacy_token_count": token_count,
        "sentence_count_spacy": sentence_count,
        "mean_sentence_tokens": (
            sum(sentence_lengths) / sentence_count if sentence_count else 0.0
        ),
        "max_sentence_tokens": max(sentence_lengths, default=0),
        "entity_count": len(entities),
        "unique_entity_count": len(entity_texts),
        "entity_density_per_100_tokens": (
            100 * len(entities) / token_count if token_count else 0.0
        ),
        "syntactic_mean_tree_depth": (sum(depths) / len(depths) if depths else 0.0),
        "syntactic_max_tree_depth": max(depths, default=0),
        "syntactic_mean_dependency_distance": (
            sum(dependency_distances) / len(dependency_distances)
            if dependency_distances
            else 0.0
        ),
        "subordinate_clause_token_count": sum(
            token.dep_ in SUBORDINATING_DEPS for token in tokens
        ),
    }

    for pos in POS_TAGS:
        features[f"pos_{pos.lower()}_count"] = sum(
            token.pos_ == pos for token in tokens
        )

    for label, suffix in ENTITY_LABELS.items():
        features[f"ner_{suffix}_count"] = entity_counts.get(label, 0)

    return features


def _canonical_source_medium(value: Any) -> str | None:
    medium = as_text(value).casefold()
    if not medium:
        return None
    normalized = re.sub(r"[^a-z0-9]+", "_", medium).strip("_")
    return normalized if normalized in SOURCE_MEDIUM_LABELS else "unknown"


def extract_qa_features(record: dict) -> dict[str, Any]:
    """Extrae features de las preguntas y respuestas gold del claim."""
    questions = [
        question
        for question in as_list(record.get("questions"))
        if isinstance(question, dict)
    ]
    answer_objects = []
    answered_questions = 0
    question_word_counts = []
    answer_word_counts = []
    answer_type_counts = Counter()
    source_urls = set()
    source_medium_counts = Counter()

    for question_obj in questions:
        question_text = as_text(question_obj.get("question"))
        question_word_counts.append(len(WORD_RE.findall(question_text)))

        answers = as_list(question_obj.get("answers"))
        valid_answer_texts = []

        for answer_obj in answers:
            if not isinstance(answer_obj, dict):
                continue

            answer_objects.append(answer_obj)
            answer_text = as_text(answer_obj.get("answer"))
            if answer_text:
                valid_answer_texts.append(answer_text)
                answer_word_counts.append(len(WORD_RE.findall(answer_text)))

            answer_type = as_text(answer_obj.get("answer_type")).casefold()
            if answer_type:
                answer_type_counts[answer_type] += 1

            source_url = as_text(
                answer_obj.get("source_url") or answer_obj.get("cached_source_url")
            )
            if source_url:
                source_urls.add(source_url)

            medium = _canonical_source_medium(answer_obj.get("source_medium"))
            if medium is not None:
                source_medium_counts[medium] += 1

        if valid_answer_texts:
            answered_questions += 1

    question_count = len(questions)
    answer_count = len(answer_objects)
    unanswered_question_count = max(question_count - answered_questions, 0)

    features: dict[str, Any] = {
        "qa_question_count_gold": question_count,
        "qa_answer_object_count_gold": answer_count,
        "qa_answered_question_count_gold": answered_questions,
        "qa_unanswered_question_count_gold": unanswered_question_count,
        "qa_answer_coverage_gold": (
            answered_questions / question_count if question_count else 0.0
        ),
        "qa_question_word_count_total_gold": sum(question_word_counts),
        "qa_question_word_count_mean_gold": (
            sum(question_word_counts) / len(question_word_counts)
            if question_word_counts
            else 0.0
        ),
        "qa_answer_word_count_total_gold": sum(answer_word_counts),
        "qa_answer_word_count_mean_gold": (
            sum(answer_word_counts) / len(answer_word_counts)
            if answer_word_counts
            else 0.0
        ),
        "qa_answer_word_count_max_gold": max(answer_word_counts, default=0),
        "qa_unique_source_url_count_gold": len(source_urls),
    }

    for answer_type in ANSWER_TYPES:
        features[f"qa_answer_type_{answer_type}_count_gold"] = answer_type_counts.get(
            answer_type, 0
        )

    for suffix in SOURCE_MEDIUM_SUFFIXES:
        features[f"qa_source_medium_{suffix}_count_gold"] = source_medium_counts.get(
            suffix, 0
        )

    return features


def parse_claim_date(value: Any) -> tuple[str | None, int | None, int | None]:
    """Interpreta la fecha del claim priorizando el formato AVeriTeC dd-mm-yyyy."""
    raw = as_text(value)
    if not raw:
        return None, None, None
    parsed = pd.to_datetime(raw, format="%d-%m-%Y", errors="coerce", utc=True)
    if pd.isna(parsed):
        parsed = pd.to_datetime(
            raw,
            errors="coerce",
            utc=True,
            dayfirst=True,
        )
    if pd.isna(parsed):
        return raw, None, None
    return raw, int(parsed.year), int(parsed.month)


def _parse_optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = as_text(value).casefold()
    if not text:
        return None
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def extract_metadata(record: dict) -> dict[str, Any]:
    """Extrae metadatos del claim y campos objetivo/administrativos."""
    raw_date, year, month = parse_claim_date(record.get("claim_date"))
    return {
        "claim_date_raw": raw_date,
        "claim_date_year": year,
        "claim_date_month": month,
        "speaker": as_text(record.get("speaker")) or None,
        "reporting_source": as_text(record.get("reporting_source")) or None,
        "location_ISO_code": (as_text(record.get("location_ISO_code")) or None),
        "claim_types": [
            as_text(item)
            for item in as_list(record.get("claim_types"))
            if as_text(item)
        ],
        "fact_checking_strategies": [
            as_text(item)
            for item in as_list(record.get("fact_checking_strategies"))
            if as_text(item)
        ],
        "required_reannotation": _parse_optional_bool(
            record.get("required_reannotation")
        ),
        # Objetivo/administrativo: se conserva, pero no debe usarse como predictor.
        "label": as_text(record.get("label")) or None,
    }


# ---------------------------------------------------------------------------
# Construcción de tablas y manifiesto
# ---------------------------------------------------------------------------


def build_feature_tables(
    records: list[dict],
    nlp,
    split: str,
    batch_size: int = 128,
    n_process: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye las tablas ``claim_only`` y ``evidence_gold`` para un split."""
    claims = [as_text(record.get("claim")) for record in records]
    docs = nlp.pipe(
        claims,
        batch_size=batch_size,
        n_process=n_process,
    )

    claim_rows = []
    evidence_rows = []

    for record, claim, doc in zip(records, claims, docs, strict=True):
        claim_id = as_text(record.get("claim_id"))
        normalized = norm_claim(claim)
        words = WORD_RE.findall(claim)

        claim_row: dict[str, Any] = {
            "claim_id": claim_id,
            "split": split,
            "orig_index": record.get("orig_index"),
            "duplicate_group_id": sha256_text(normalized),
            "claim": claim,
            "claim_char_count": len(claim),
            "claim_word_count_regex": len(words),
            "claim_avg_word_length": (
                sum(len(word) for word in words) / len(words) if words else 0.0
            ),
        }
        claim_row.update(extract_regex_features(claim))
        claim_row.update(extract_spacy_features(doc))
        claim_row.update(extract_metadata(record))
        claim_rows.append(claim_row)

        evidence_row: dict[str, Any] = {
            "claim_id": claim_id,
            "split": split,
        }
        evidence_row.update(extract_qa_features(record))
        evidence_rows.append(evidence_row)

    claim_only = pd.DataFrame(claim_rows, columns=list(CLAIM_ONLY_COLUMNS))
    evidence_gold = pd.DataFrame(
        evidence_rows,
        columns=list(EVIDENCE_GOLD_COLUMNS),
    )
    return claim_only, evidence_gold


def load_spacy_model(model_name: str = DEFAULT_SPACY_MODEL):
    """Carga un modelo spaCy comprobando que incluye parser de dependencias."""
    try:
        import spacy
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise RuntimeError(
            "spaCy no está instalado. Ejecuta `uv sync` para instalar las "
            "dependencias del proyecto."
        ) from exc

    try:
        nlp = spacy.load(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"El modelo spaCy '{model_name}' no está instalado. "
            "Instálalo con:\n"
            "  uv run python -m spacy download en_core_web_sm"
        ) from exc

    if not nlp.has_pipe("parser"):
        raise RuntimeError(
            f"El modelo '{model_name}' no incluye parser de dependencias. "
            "Usa un modelo que lo incluya (p. ej. en_core_web_sm)."
        )
    return nlp


def spacy_metadata(nlp) -> dict[str, Any]:
    """Devuelve versiones y metadatos del modelo spaCy cargado."""
    try:
        spacy_version = version("spacy")
    except PackageNotFoundError:
        spacy_version = None

    meta = getattr(nlp, "meta", {}) or {}
    pipe_names = getattr(nlp, "pipe_names", [])
    if callable(pipe_names):
        pipe_names = pipe_names()
    return {
        "package_version": spacy_version,
        "model": meta.get("name"),
        "model_version": meta.get("version"),
        "lang": meta.get("lang"),
        "pipeline": list(pipe_names),
    }


def _output_metadata(path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": int(len(frame)),
        "columns": len(frame.columns),
    }


def build_split_feature_outputs(
    *,
    processed_path: Path,
    raw_path: Path,
    out_dir: Path,
    split: str,
    nlp,
    command_args: dict[str, Any] | None = None,
    batch_size: int = 128,
    n_process: int = 1,
) -> dict:
    """Ejecuta el join, escribe las dos tablas Parquet y el manifiesto."""
    processed_path = Path(processed_path)
    raw_path = Path(raw_path)
    out_dir = Path(out_dir)

    processed_records = load_records(processed_path)
    raw_records = load_records(raw_path)
    records, join_stats = join_processed_with_raw(
        processed_records,
        raw_records,
        split=split,
    )

    claim_only, evidence_gold = build_feature_tables(
        records,
        nlp,
        split=split,
        batch_size=batch_size,
        n_process=n_process,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    claim_only_path = out_dir / f"{split}_claim_only.parquet"
    evidence_gold_path = out_dir / f"{split}_evidence_gold.parquet"
    manifest_path = out_dir / f"{split}_claim_features_manifest.json"

    claim_only.to_parquet(
        claim_only_path,
        index=False,
        engine="pyarrow",
    )
    evidence_gold.to_parquet(
        evidence_gold_path,
        index=False,
        engine="pyarrow",
    )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "command": "build_claim_features",
        "split": split,
        "args": command_args or {},
        "git": git_metadata(),
        "environment": environment_metadata(),
        "spacy": spacy_metadata(nlp),
        "inputs": {
            "processed": {
                "path": str(processed_path),
                "sha256": sha256_file(processed_path),
                "rows": len(processed_records),
            },
            "raw": {
                "path": str(raw_path),
                "sha256": sha256_file(raw_path),
                "rows": len(raw_records),
            },
        },
        "outputs": {
            "claim_only": _output_metadata(claim_only_path, claim_only),
            "evidence_gold": _output_metadata(
                evidence_gold_path,
                evidence_gold,
            ),
        },
        "schema": {
            "claim_only": list(CLAIM_ONLY_COLUMNS),
            "evidence_gold": list(EVIDENCE_GOLD_COLUMNS),
        },
        "validation": {
            "rows": len(claim_only),
            "unique_claim_ids": int(claim_only["claim_id"].nunique()),
            "duplicate_groups": int(claim_only["duplicate_group_id"].nunique()),
            "join": join_stats,
        },
    }

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest["manifest_path"] = str(manifest_path)
    return manifest
