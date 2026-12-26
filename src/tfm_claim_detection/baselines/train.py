"""Entrenamiento y predicción de baselines supervisados BERT/ModernBERT."""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from tfm_claim_detection.baselines.data import encode_rows
from tfm_claim_detection.config import load_config
from tfm_claim_detection.models.labels import (
    CLASS_CODES,
    CODE_TO_LABEL,
)

N_CLASSES = len(CLASS_CODES)


def resolve_seed() -> int:
    """Semilla única del proyecto."""
    return int(load_config("project.yaml")["project"]["random_seed"])


def set_seed(seed: int) -> None:
    """Fija la semilla en Python, NumPy y PyTorch/CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class BaselineDataset(Dataset):
    """Dataset mínimo de ejemplos ya tokenizados."""

    def __init__(self, examples: list[dict]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


def _identity_collate(batch: list[dict]) -> list[dict]:
    """Deja que ``collate_batch`` aplique el padding dinámico."""
    return batch


def collate_batch(batch: list[dict], pad_token_id: int) -> dict:
    """Aplica padding dinámico al máximo del lote."""
    max_len = max(len(item["input_ids"]) for item in batch)
    size = len(batch)

    input_ids = torch.full(
        (size, max_len),
        fill_value=pad_token_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros((size, max_len), dtype=torch.long)
    has_token_types = all("token_type_ids" in item for item in batch)
    token_type_ids = (
        torch.zeros((size, max_len), dtype=torch.long)
        if has_token_types
        else None
    )
    labels = torch.empty(size, dtype=torch.long)

    for row, item in enumerate(batch):
        length = len(item["input_ids"])
        input_ids[row, :length] = torch.tensor(
            item["input_ids"], dtype=torch.long
        )
        attention_mask[row, :length] = torch.tensor(
            item["attention_mask"], dtype=torch.long
        )
        if token_type_ids is not None:
            token_type_ids[row, :length] = torch.tensor(
                item["token_type_ids"], dtype=torch.long
            )
        labels[row] = int(item["label_idx"])

    features = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    if token_type_ids is not None:
        features["token_type_ids"] = token_type_ids
    return features


def compute_class_weights(
    label_indices: list[int] | np.ndarray,
    num_classes: int = N_CLASSES,
) -> torch.Tensor:
    """Pesos por frecuencia inversa calculados solo con train."""
    labels = np.asarray(label_indices, dtype=int)
    if labels.size == 0:
        raise ValueError("No hay etiquetas para calcular pesos de clase.")
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    weights = np.zeros(num_classes, dtype=float)
    non_empty = counts > 0
    weights[non_empty] = labels.size / (num_classes * counts[non_empty])
    return torch.tensor(weights, dtype=torch.float32)


def is_better_checkpoint(
    macro_f1: float,
    val_loss: float,
    best_macro_f1: float | None,
    best_val_loss: float | None,
) -> bool:
    """Mejor macro-F1; desempate por menor NLL de validación."""
    if best_macro_f1 is None or best_val_loss is None:
        return True
    if macro_f1 > best_macro_f1 + 1e-12:
        return True
    return (
        abs(macro_f1 - best_macro_f1) <= 1e-12
        and val_loss < best_val_loss - 1e-12
    )


def _model_input_keys() -> tuple[str, ...]:
    return ("input_ids", "attention_mask", "token_type_ids")


def _move_features(
    features: dict,
    device: torch.device,
) -> dict:
    return {
        key: value.to(device)
        for key, value in features.items()
        if key in _model_input_keys() or key == "labels"
    }


def _autocast_context(device: torch.device, use_bf16: bool):
    if use_bf16:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return torch.autocast(device_type=device.type, enabled=False)


def _evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    pad_token_id: int,
) -> dict:
    model.eval()
    logits_chunks = []
    labels_chunks = []

    with torch.no_grad():
        for batch_examples in loader:
            features = collate_batch(batch_examples, pad_token_id)
            labels = features["labels"]
            model_features = _move_features(features, device)
            with _autocast_context(device, use_bf16):
                output = model(
                    **{k: v for k, v in model_features.items() if k != "labels"}
                )
            logits_chunks.append(output.logits.detach().float().cpu())
            labels_chunks.append(labels.cpu())

    logits = torch.cat(logits_chunks, dim=0)
    labels = torch.cat(labels_chunks, dim=0)
    probabilities = torch.softmax(logits, dim=-1)
    loss = torch.nn.functional.cross_entropy(logits, labels).item()
    predictions = logits.argmax(dim=-1).numpy()
    truth = labels.numpy()

    return {
        "logits": logits.numpy(),
        "probabilities": probabilities.numpy(),
        "labels": truth,
        "loss": float(loss),
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(truth, predictions)
        ),
        "macro_f1": float(
            f1_score(
                truth,
                predictions,
                labels=list(range(N_CLASSES)),
                average="macro",
                zero_division=0,
            )
        ),
    }


def _train_one_epoch(
    model,
    loader: DataLoader,
    optimizer,
    scheduler,
    loss_fn,
    device: torch.device,
    use_bf16: bool,
    max_grad_norm: float,
    pad_token_id: int,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch_examples in loader:
        features = collate_batch(batch_examples, pad_token_id)
        labels = features["labels"].to(device)
        model_features = _move_features(features, device)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, use_bf16):
            output = model(
                **{k: v for k, v in model_features.items() if k != "labels"}
            )
            loss = loss_fn(output.logits.float(), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()

        batch_size = labels.numel()
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def build_prediction_records(
    *,
    run_id: str,
    model_config: dict,
    condition: str,
    examples: list[dict],
    logits: np.ndarray,
    probabilities: np.ndarray,
) -> list[dict]:
    """Convierte las salidas del modelo en registros JSONL homogéneos."""
    records = []
    for example, logits_row, probs_row in zip(
        examples, logits, probabilities, strict=True
    ):
        pred_idx = int(np.argmax(probs_row))
        pred_code = CLASS_CODES[pred_idx]
        pred_label = CODE_TO_LABEL[pred_code]
        records.append({
            "experiment_id": f"{run_id}__{example['claim_id']}",
            "run_id": run_id,
            "claim_id": example["claim_id"],
            "model_id": model_config["model_id"],
            "family": model_config["family"],
            "size": model_config["size"],
            "adaptation": "fine_tuned",
            "evidence_condition": condition,
            "y_true": example["label"],
            "y_true_code": example["y_true_code"],
            "class_labels": list(CLASS_CODES),
            "class_logits": [float(value) for value in logits_row],
            "class_probabilities_raw": [float(value) for value in probs_row],
            "predicted_class_from_logits": pred_code,
            "predicted_label_from_logits": pred_label,
            "label_parsed": pred_code,
            "label_parsed_name": pred_label,
            "valid_output": True,
            "error_type": None,
            "error_message": None,
            "input_tokens": example["input_tokens"],
            "raw_sequence_tokens": example["raw_sequence_tokens"],
            "truncated": bool(example["truncated"]),
        })
    return records


def write_jsonl(records: list[dict], path: str | Path) -> Path:
    """Escribe registros en JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in records
        )
    return path


def load_jsonl(path: str | Path) -> list[dict]:
    """Carga un JSONL de registros de predicción."""
    records = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def run_is_complete(run_dir: Path, expected_predictions: int) -> bool:
    """Comprueba si un run tiene marcador y predicciones completas."""
    marker = run_dir / "complete.json"
    predictions = run_dir / "predictions.jsonl"
    if not marker.exists() or not predictions.exists():
        return False
    try:
        return len(load_jsonl(predictions)) == expected_predictions
    except (OSError, json.JSONDecodeError):
        return False


def train_baseline_run(
    *,
    model_config: dict,
    condition: str,
    train_rows: list[dict],
    validation_rows: list[dict],
    test_rows: list[dict],
    seed: int,
    training_config: dict,
    out_dir: str | Path,
    device: torch.device,
    overwrite: bool = False,
) -> dict:
    """Entrena un run (modelo x condición), selecciona en calib y predice dev."""
    run_id = f"{model_config['model_id']}__{condition}"
    run_dir = Path(out_dir) / "runs" / run_id

    if run_is_complete(run_dir, len(test_rows)) and not overwrite:
        print(f"[skip] {run_id}: run completo")
        return _load_run_summary(run_dir)

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["hf_id"],
        revision=model_config["revision"],
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_config["hf_id"],
        revision=model_config["revision"],
        num_labels=N_CLASSES,
    )
    if model_config.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    model.to(device)

    max_length = int(model_config["max_length"])
    truncation = model_config.get("truncation", "only_second")
    train_examples = encode_rows(
        tokenizer,
        train_rows,
        condition=condition,
        max_length=max_length,
        truncation=truncation,
    )
    validation_examples = encode_rows(
        tokenizer,
        validation_rows,
        condition=condition,
        max_length=max_length,
        truncation=truncation,
    )
    test_examples = encode_rows(
        tokenizer,
        test_rows,
        condition=condition,
        max_length=max_length,
        truncation=truncation,
    )
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = 0

    dataset_seed = torch.Generator()
    dataset_seed.manual_seed(seed)
    train_loader = DataLoader(
        BaselineDataset(train_examples),
        batch_size=int(training_config["train_batch_size"]),
        shuffle=True,
        num_workers=0,
        generator=dataset_seed,
        collate_fn=_identity_collate,
    )
    validation_loader = DataLoader(
        BaselineDataset(validation_examples),
        batch_size=int(training_config["eval_batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=_identity_collate,
    )
    test_loader = DataLoader(
        BaselineDataset(test_examples),
        batch_size=int(training_config["eval_batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=_identity_collate,
    )

    use_class_weights = bool(training_config.get("class_weighted_loss", True))
    weights = (
        compute_class_weights(
            [example["label_idx"] for example in train_examples],
            N_CLASSES,
        ).to(device)
        if use_class_weights
        else None
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    max_epochs = int(training_config["num_epochs"])
    total_steps = max(len(train_loader) * max_epochs, 1)
    warmup_steps = int(math.ceil(total_steps * float(
        training_config["warmup_ratio"]
    )))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    use_bf16 = bool(training_config.get("bf16", True)) and device.type == "cuda"
    patience = int(training_config["early_stopping_patience"])

    history = []
    best_macro_f1 = None
    best_val_loss = None
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0
    started = time.perf_counter()

    run_config = {
        "run_id": run_id,
        "model": model_config,
        "condition": condition,
        "seed": seed,
        "training": training_config,
        "device": str(device),
        "use_bf16": use_bf16,
        "class_weights": (
            weights.detach().cpu().tolist() if weights is not None else None
        ),
        "counts": {
            "train": len(train_rows),
            "calibration": len(validation_rows),
            "dev": len(test_rows),
        },
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"[run] {run_id}: train={len(train_rows)} calib={len(validation_rows)} "
        f"dev={len(test_rows)} device={device} bf16={use_bf16}"
    )
    for epoch in range(1, max_epochs + 1):
        epoch_started = time.perf_counter()
        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            loss_fn,
            device,
            use_bf16,
            float(training_config["max_grad_norm"]),
            pad_token_id,
        )
        validation = _evaluate(
            model,
            validation_loader,
            device,
            use_bf16,
            pad_token_id,
        )
        improved = is_better_checkpoint(
            validation["macro_f1"],
            validation["loss"],
            best_macro_f1,
            best_val_loss,
        )
        if improved:
            best_macro_f1 = validation["macro_f1"]
            best_val_loss = validation["loss"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        row = {
            "run_id": run_id,
            "model_id": model_config["model_id"],
            "evidence_condition": condition,
            "epoch": epoch,
            "train_loss": train_loss,
            "calibration_loss": validation["loss"],
            "calibration_accuracy": validation["accuracy"],
            "calibration_balanced_accuracy": validation["balanced_accuracy"],
            "calibration_macro_f1": validation["macro_f1"],
            "seconds": round(time.perf_counter() - epoch_started, 2),
            "is_best": improved,
        }
        history.append(row)
        print(
            f"  epoch {epoch}: train_loss={train_loss:.4f} "
            f"cal_loss={validation['loss']:.4f} "
            f"cal_macro_f1={validation['macro_f1']:.4f} "
            f"best={improved}"
        )
        if epochs_without_improvement >= patience:
            print(f"  early stopping en época {epoch}")
            break

    if best_state is None:
        raise RuntimeError(f"No se obtuvo ningún checkpoint para {run_id}.")

    checkpoint_path = run_dir / "best_model.pt"
    torch.save(best_state, checkpoint_path)
    model.load_state_dict(best_state)
    test_output = _evaluate(
        model,
        test_loader,
        device,
        use_bf16,
        pad_token_id,
    )
    records = build_prediction_records(
        run_id=run_id,
        model_config=model_config,
        condition=condition,
        examples=test_examples,
        logits=test_output["logits"],
        probabilities=test_output["probabilities"],
    )
    write_jsonl(records, run_dir / "predictions.jsonl")
    (run_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "run_id": run_id,
        "model_id": model_config["model_id"],
        "evidence_condition": condition,
        "best_epoch": best_epoch,
        "best_calibration_macro_f1": float(best_macro_f1),
        "best_calibration_loss": float(best_val_loss),
        "dev_accuracy": test_output["accuracy"],
        "dev_balanced_accuracy": test_output["balanced_accuracy"],
        "dev_macro_f1": test_output["macro_f1"],
        "dev_loss": test_output["loss"],
        "n_predictions": len(records),
        "duration_seconds": round(time.perf_counter() - started, 2),
        "completed_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "checkpoint": str(checkpoint_path),
    }
    (run_dir / "complete.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    del model, optimizer, scheduler, weights
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary


def _load_run_summary(run_dir: Path) -> dict:
    marker = run_dir / "complete.json"
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    return {"run_id": run_dir.name, "skipped": True}
