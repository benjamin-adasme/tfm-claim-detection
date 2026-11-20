"""Prepara las particiones train/calib/dev de AVeriTeC (escenario evidencia gold).

Uso:
    # Solo auditoría (no escribe nada)
    python thesis/src/prepare_data.py --audit-only

    # Genera las particiones
    python thesis/src/prepare_data.py --data-dir data --out-dir thesis/data/derived
"""
import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

LABELS = [
    "Supported",
    "Refuted",
    "Not Enough Evidence",
    "Conflicting Evidence/Cherrypicking",
]


def norm_claim(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def audit_raw(examples, split):
    """Resumen de problemas y distribución de los datos crudos."""
    norm_counts = collections.Counter(
        norm_claim(x.get("claim") or "") for x in examples if (x.get("claim") or "").strip()
    )
    duplicates = {k: v for k, v in norm_counts.items() if v > 1}
    answer_types = collections.Counter()
    lengths = []
    empty_questions = empty_answers = 0
    for x in examples:
        text = [x.get("claim") or ""]
        for q in x.get("questions", []):
            if not (q.get("question") or "").strip():
                empty_questions += 1
            text.append(q.get("question") or "")
            for a in q.get("answers", []):
                if not (a.get("answer") or "").strip():
                    empty_answers += 1
                answer_types[a.get("answer_type", "")] += 1
                text.append(a.get("answer") or "")
        lengths.append(len(" ".join(text).split()))
    return {
        "n": len(examples),
        "missing_claim": sum(1 for x in examples if not (x.get("claim") or "").strip()),
        "missing_label": sum(1 for x in examples if x.get("label") not in LABELS),
        "missing_claim_date": sum(1 for x in examples if not x.get("claim_date")),
        "missing_speaker": sum(1 for x in examples if not x.get("speaker")),
        "missing_location": sum(1 for x in examples if not x.get("location_ISO_code")),
        "empty_questions": empty_questions,
        "empty_answers": empty_answers,
        "duplicate_examples": sum(v - 1 for v in duplicates.values()),
        "duplicate_unique_claims": len(duplicates),
        "answer_types": dict(answer_types),
        "claim_evidence_words": {
            "mean": round(sum(lengths) / len(lengths), 1) if lengths else None,
            "p50": percentile(lengths, 0.50),
            "p95": percentile(lengths, 0.95),
            "max": max(lengths) if lengths else None,
        },
        "label_distribution": dict(collections.Counter(x.get("label") for x in examples)),
    }


def clean_split(examples, split, stats):
    out, seen = [], set()
    for i, x in enumerate(examples):
        claim = (x.get("claim") or "").strip()
        if not claim:
            stats[f"{split}.dropped_empty_claim"] += 1
            continue
        label = x.get("label")
        if label not in LABELS:
            stats[f"{split}.dropped_bad_label"] += 1
            continue
        key = norm_claim(claim)
        if key in seen:
            stats[f"{split}.dropped_duplicate"] += 1
            continue
        seen.add(key)

        questions = []
        for q in x.get("questions", []):
            q_text = (q.get("question") or "").strip()
            if not q_text:
                stats[f"{split}.dropped_empty_question"] += 1
                continue
            answers = []
            for a in q.get("answers", []):
                a_text = (a.get("answer") or "").strip()
                if not a_text:
                    continue
                answers.append(
                    {
                        "answer": a_text,
                        "answer_type": a.get("answer_type", ""),
                        "boolean_explanation": (a.get("boolean_explanation") or "").strip(),
                    }
                )
            questions.append({"question": q_text, "answers": answers})

        out.append(
            {
                "claim_id": f"{split}_{i}",
                "orig_index": i,
                "split": split,
                "claim": claim,
                "label": label,
                "claim_date": (x.get("claim_date") or "").strip(),
                "speaker": (x.get("speaker") or "").strip(),
                "location_ISO_code": (x.get("location_ISO_code") or "").strip(),
                "reporting_source": (x.get("reporting_source") or "").strip(),
                "claim_types": x.get("claim_types", []),
                "questions": questions,
            }
        )
    return out


def stratified_split(items, calib_frac, seed):
    rng = random.Random(seed)
    by_label = collections.defaultdict(list)
    for x in items:
        by_label[x["label"]].append(x)
    train, calib = [], []
    for label, xs in by_label.items():
        xs = xs[:]
        rng.shuffle(xs)
        n_calib = max(1, round(calib_frac * len(xs)))
        calib.extend(xs[:n_calib])
        train.extend(xs[n_calib:])
    rng.shuffle(train)
    rng.shuffle(calib)
    return train, calib


def label_dist(items):
    return dict(collections.Counter(x["label"] for x in items))


def write_jsonl(items, path):
    with open(path, "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="thesis/data/derived")
    ap.add_argument("--calib-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    with open(data_dir / "train.json", encoding="utf-8") as f:
        train_raw = json.load(f)
    with open(data_dir / "dev.json", encoding="utf-8") as f:
        dev_raw = json.load(f)

    train_audit = audit_raw(train_raw, "train")
    dev_audit = audit_raw(dev_raw, "dev")
    train_keys = {norm_claim(x.get("claim") or "") for x in train_raw if (x.get("claim") or "").strip()}
    dev_keys = {norm_claim(x.get("claim") or "") for x in dev_raw if (x.get("claim") or "").strip()}
    overlap = {
        "dev_examples_with_claim_in_train": sum(
            1 for x in dev_raw if norm_claim(x.get("claim") or "") in train_keys
        ),
        "unique_dev_claims_in_train": len(dev_keys & train_keys),
    }

    if args.audit_only:
        print(json.dumps({"train": train_audit, "dev": dev_audit, "overlap": overlap}, indent=2, ensure_ascii=False))
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = collections.Counter()
    train = clean_split(train_raw, "train", stats)
    dev = clean_split(dev_raw, "dev", stats)

    # Eliminar de train cualquier claim que aparezca en dev.
    dev_keys_clean = {norm_claim(x["claim"]) for x in dev}
    before = len(train)
    train = [x for x in train if norm_claim(x["claim"]) not in dev_keys_clean]
    stats["train.dropped_dev_overlap"] += before - len(train)

    train, calib = stratified_split(train, args.calib_frac, args.seed)

    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(calib, out_dir / "calib.jsonl")
    write_jsonl(dev, out_dir / "dev.jsonl")

    manifest = {
        "seed": args.seed,
        "calib_frac": args.calib_frac,
        "source_sha256": {
            "train.json": sha256(data_dir / "train.json"),
            "dev.json": sha256(data_dir / "dev.json"),
        },
        "counts": {"train": len(train), "calib": len(calib), "dev": len(dev)},
        "label_distribution": {
            "train": label_dist(train),
            "calib": label_dist(calib),
            "dev": label_dist(dev),
        },
        "cleaning_stats": dict(stats),
        "raw_audit": {"train": train_audit, "dev": dev_audit, "overlap": overlap},
        "overlap_check": {
            "dev_claims_in_train": len(
                dev_keys_clean & {norm_claim(x["claim"]) for x in train + calib}
            )
        },
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(json.dumps(manifest["counts"], indent=2))
    print(json.dumps(manifest["label_distribution"], indent=2))
    print("manifest:", out_dir / "manifest.json")


if __name__ == "__main__":
    main()
