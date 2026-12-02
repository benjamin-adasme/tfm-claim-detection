import hashlib
import random
import re
from copy import deepcopy


def normalize_claim(text):
    """Normaliza el texto para detectar duplicados exactos."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def get_claim_seed(claim_id, dataset_name, base_seed):
    """Genera una semilla estable para cada claim y conjunto."""
    key = f"{dataset_name}:{claim_id}:{base_seed}"

    digest = hashlib.blake2b(
        key.encode("utf-8"),
        digest_size=8
    ).digest()

    return int.from_bytes(digest, byteorder="big")


def select_irrelevant_evidence(
    target_claim,
    claims,
    n_qa,
    base_seed=42,
    dataset_name="dev"
):
    if n_qa < 0:
        raise ValueError("n_qa debe ser mayor o igual a cero")

    if n_qa == 0:
        return {
            "qa_pairs": [],
            "qa_provenance": [],
            "source_claim_ids": [],
            "seed": None,
            "requested_n_qa": 0
        }

    target_id = target_claim["claim_id"]
    target_text = normalize_claim(target_claim["claim"])

    seed = get_claim_seed(
        claim_id=target_id,
        dataset_name=dataset_name,
        base_seed=base_seed
    )

    rng = random.Random(seed)

    # Identify eligible donor claims
    candidates = [
        claim for claim in claims
        if (
            claim["claim_id"] != target_id
            and normalize_claim(claim["claim"]) != target_text
            and claim.get("questions", [])
        )
    ]

    if not candidates:
        raise ValueError(
            f"No existen claims donantes para {target_id}"
        )

    # Stable initial order
    candidates.sort(key=lambda x: str(x["claim_id"]))

    # Randomize donor order
    rng.shuffle(candidates)

    selected_qa = []
    qa_provenance = []
    source_claim_ids = []

    for donor in candidates:

        # Preserve original QA index
        donor_qa = list(enumerate(
            deepcopy(donor.get("questions", []))
        ))

        rng.shuffle(donor_qa)

        remaining = n_qa - len(selected_qa)
        selected = donor_qa[:remaining]

        if selected:
            source_claim_ids.append(donor["claim_id"])

            for qa_index, qa in selected:
                selected_qa.append(qa)

                qa_provenance.append({
                    "source_claim_id": donor["claim_id"],
                    "source_qa_index": qa_index
                })

        if len(selected_qa) >= n_qa:
            break

    if len(selected_qa) < n_qa:
        raise ValueError(
            f"Solo se encontraron {len(selected_qa)} pares QA; "
            f"se solicitaron {n_qa}"
        )

    return {
        "qa_pairs": selected_qa,
        "qa_provenance": qa_provenance,
        "source_claim_ids": source_claim_ids,
        "seed": seed,
        "requested_n_qa": n_qa
    }