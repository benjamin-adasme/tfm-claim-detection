import collections
import json
import random
from pathlib import Path

from tfm_claim_detection.models.labels import CODE_TO_LABEL, LABEL_TO_CODE


def validate_fewshot_examples(examples):
    """Valida que cada código A-D apunta a la etiqueta correcta."""
    if set(examples) != set(CODE_TO_LABEL):
        raise ValueError(
            f"Se esperaban los códigos {sorted(CODE_TO_LABEL)} y se "
            f"encontraron {sorted(examples)}"
        )

    for code, expected_label in CODE_TO_LABEL.items():
        items = examples[code]
        if not items:
            raise ValueError(f"El código {code} no tiene ejemplos")

        for item in items:
            actual_label = item.get("label")
            if actual_label != expected_label:
                raise ValueError(
                    f"El código {code} debe corresponder a "
                    f"{expected_label!r}, pero el ejemplo "
                    f"{item.get('claim_id')!r} tiene {actual_label!r}"
                )


def build_fewshot_examples(train_path, out_dir="data/experiments", k=1, seed=42):
    train_file = Path(train_path)

    with open(train_file, "r", encoding="utf-8") as f:
        source = json.load(f)

    rng = random.Random(seed)

    by_label = collections.defaultdict(list)
    for x in source:
        by_label[x["label"]].append(x)

    # Fallar si el split no contiene exactamente las cuatro clases.
    unknown = set(by_label) - set(LABEL_TO_CODE)
    if unknown:
        raise ValueError(
            f"Etiquetas no reconocidas en {train_file}: {sorted(unknown)}"
        )

    missing = set(LABEL_TO_CODE) - set(by_label)
    if missing:
        raise ValueError(
            f"Faltan etiquetas en {train_file}: {sorted(missing)}"
        )

    # Orden fijo A -> B -> C -> D, independiente del orden del JSON.
    examples = {}
    for code, label in CODE_TO_LABEL.items():
        if k > len(by_label[label]):
            raise ValueError(
                f"Se piden {k} ejemplos por clase, pero {label!r} "
                f"solo tiene {len(by_label[label])}"
            )
        examples[code] = rng.sample(by_label[label], k)

    validate_fewshot_examples(examples)

    few_shot_examples = ["**EXAMPLES**"]

    for code in CODE_TO_LABEL:
        for content in examples[code]:
            text = [f"Claim: {content['claim']}"]

            for idx, qa in enumerate(content["questions"]):
                text.append(
                    f"Question {idx+1}: {qa['question']}\n"
                    f"Answer: {qa['answers'][0]['answer']}"
                )

            text.append(f"Classification: {code}")

            few_shot_examples.append("\n".join(text))

    few_shot_prompt = "\n\n".join(few_shot_examples)

    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "few_shot_examples.txt", "w", encoding="utf-8") as f:
        f.write(few_shot_prompt)

    with open(output_path / "few_shot_examples.json", "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)

    return few_shot_prompt


def load_fewshot_prompt(examples_path):
    ex_path = Path(examples_path)

    with open(ex_path, "r", encoding="utf-8") as f:
        few_shot_prompt = f.read()

    return few_shot_prompt