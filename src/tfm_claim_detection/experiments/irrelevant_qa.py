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
    dataset_name="dev",
    near_duplicate_index=None
):
    if n_qa < 0:
        raise ValueError("n_qa debe ser mayor o igual a cero")

    target_id = target_claim["claim_id"]
    target_text = normalize_claim(target_claim["claim"])

    seed = get_claim_seed(
        claim_id=target_id,
        dataset_name=dataset_name,
        base_seed=base_seed
    )

    rng = random.Random(seed)

    n_claims_total = len(claims)

    # Candidatos tras excluir el propio claim, sus duplicados exactos
    # y claims sin preguntas.
    candidates = [
        claim for claim in claims
        if (
            claim["claim_id"] != target_id
            and normalize_claim(claim["claim"]) != target_text
            and claim.get("questions", [])
        )
    ]

    n_claims_after_exact_filter = len(candidates)

    # Exclusión de near-duplicates del claim objetivo.
    near_duplicate_applied = False
    near_duplicate_skip_reason = None
    target_cluster = None
    excluded_near_duplicate_ids = []

    if near_duplicate_index is not None:
        index_metadata = near_duplicate_index.get("metadata", {})
        claim_to_cluster = near_duplicate_index.get("claim_to_cluster", {})
        target_cluster = claim_to_cluster.get(target_id)

        if target_cluster is None:
            near_duplicate_skip_reason = "target_not_in_index"
        else:
            near_duplicate_applied = True
            filtered_candidates = []

            for claim in candidates:
                donor_cluster = claim_to_cluster.get(claim["claim_id"])
                if donor_cluster == target_cluster:
                    excluded_near_duplicate_ids.append(claim["claim_id"])
                else:
                    filtered_candidates.append(claim)

            candidates = filtered_candidates
    else:
        index_metadata = {}
        near_duplicate_skip_reason = "index_not_provided"

    n_claims_after_near_duplicate_filter = len(candidates)
    n_qa_pairs_available = sum(
        len(claim.get("questions", []))
        for claim in candidates
    )

    candidate_pool = {
        "n_claims_total": n_claims_total,
        "n_claims_after_exact_filter": n_claims_after_exact_filter,
        "n_claims_after_near_duplicate_filter": (
            n_claims_after_near_duplicate_filter
        ),
        "n_near_duplicate_claims_excluded": len(
            excluded_near_duplicate_ids
        ),
        "n_qa_pairs_available": n_qa_pairs_available,
        "n_qa_pairs_requested": n_qa,
        "near_duplicate_applied": near_duplicate_applied,
        "near_duplicate_skip_reason": near_duplicate_skip_reason,
        "near_duplicate_method": index_metadata.get("method"),
        "near_duplicate_threshold": index_metadata.get("threshold"),
        "target_near_duplicate_cluster": target_cluster,
    }

    if n_qa == 0:
        return {
            "qa_pairs": [],
            "qa_provenance": [],
            "source_claim_ids": [],
            "seed": None,
            "requested_n_qa": 0,
            "selected_n_qa": 0,
            "n_source_claims_used": 0,
            "candidate_pool": candidate_pool,
            "near_duplicate_excluded_claim_ids": (
                excluded_near_duplicate_ids
            ),
        }

    if not candidates:
        raise ValueError(
            f"No existen claims donantes para {target_id} tras "
            f"aplicar los filtros. Pool: {candidate_pool}"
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
            f"Solo se encontraron {len(selected_qa)} pares QA para "
            f"{target_id}; se solicitaron {n_qa}. Pool: {candidate_pool}"
        )

    return {
        "qa_pairs": selected_qa,
        "qa_provenance": qa_provenance,
        "source_claim_ids": source_claim_ids,
        "seed": seed,
        "requested_n_qa": n_qa,
        "selected_n_qa": len(selected_qa),
        "n_source_claims_used": len(source_claim_ids),
        "candidate_pool": candidate_pool,
        "near_duplicate_excluded_claim_ids": (
            excluded_near_duplicate_ids
        ),
    }
