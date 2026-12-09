"""Detección y persistencia de claims near-duplicate.

El índice se construye con embeddings de frase y se usa para excluir
claims donantes que sean near-duplicates del claim objetivo en E3/E4.

El modelo se carga con ``transformers`` (no requiere el paquete
``sentence-transformers``). Se usa mean pooling y normalización L2,
equivalente a ``encode(..., normalize_embeddings=True)``.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_THRESHOLD = 0.95
DEFAULT_BATCH_SIZE = 64


def normalize_claim(text):
    """Normaliza el texto para comparar claims."""
    return " ".join(text.split()).strip().casefold()


def cluster_claims(similarity_matrix, claim_ids, threshold=DEFAULT_THRESHOLD):
    """Agrupa claims conectados por similitud >= threshold (union-find).

    Devuelve:
        claim_to_cluster: dict claim_id -> cluster_id
        clusters: lista de listas de claim_id
    """
    n = len(claim_ids)

    if len(similarity_matrix) != n or any(
        len(row) != n for row in similarity_matrix
    ):
        raise ValueError(
            "similarity_matrix debe ser cuadrada y de tamaño len(claim_ids)"
        )

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for i in range(n):
        for j in range(i + 1, n):
            if float(similarity_matrix[i][j]) >= threshold:
                union(i, j)

    clusters_by_root = {}
    for i, claim_id in enumerate(claim_ids):
        root = find(i)
        clusters_by_root.setdefault(root, []).append(claim_id)

    claim_to_cluster = {}
    clusters = []

    for cluster_id, ids in enumerate(clusters_by_root.values()):
        for claim_id in ids:
            claim_to_cluster[claim_id] = cluster_id
        clusters.append(ids)

    return claim_to_cluster, clusters


def _encode_claims(
    texts,
    model_name=DEFAULT_MODEL,
    batch_size=DEFAULT_BATCH_SIZE,
    device="cpu",
):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)

    vectors = []

    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            outputs = model(**inputs)

            mask = inputs["attention_mask"].unsqueeze(-1)
            embeddings = (
                (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
            )
            embeddings = F.normalize(embeddings, p=2, dim=1)

            vectors.append(embeddings.cpu())

    model_revision = getattr(model.config, "_commit_hash", None)

    return torch.cat(vectors, dim=0), model_revision


def build_near_duplicate_index(
    claims,
    dataset_name,
    threshold=DEFAULT_THRESHOLD,
    model_name=DEFAULT_MODEL,
    batch_size=DEFAULT_BATCH_SIZE,
    device="cpu",
):
    """Construye el índice de clusters near-duplicate para un split."""
    claim_ids = [claim["claim_id"] for claim in claims]

    if not claims:
        return {
            "metadata": {
                "dataset": dataset_name,
                "method": model_name,
                "model_revision": None,
                "threshold": threshold,
                "n_claims": 0,
                "n_clusters": 0,
                "n_multi_claim_clusters": 0,
                "n_claims_in_multi_claim_clusters": 0,
            },
            "claim_to_cluster": {},
            "clusters": {},
        }

    texts = [normalize_claim(claim["claim"]) for claim in claims]

    embeddings, model_revision = _encode_claims(
        texts,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
    )

    similarity = embeddings @ embeddings.T

    claim_to_cluster, clusters = cluster_claims(
        similarity,
        claim_ids,
        threshold=threshold,
    )

    multi_claim_clusters = [ids for ids in clusters if len(ids) > 1]

    metadata = {
        "dataset": dataset_name,
        "method": model_name,
        "model_revision": model_revision,
        "threshold": threshold,
        "n_claims": len(claims),
        "n_clusters": len(clusters),
        "n_multi_claim_clusters": len(multi_claim_clusters),
        "n_claims_in_multi_claim_clusters": sum(
            len(ids) for ids in multi_claim_clusters
        ),
    }

    return {
        "metadata": metadata,
        "claim_to_cluster": claim_to_cluster,
        "clusters": {
            str(cluster_id): ids
            for cluster_id, ids in enumerate(clusters)
        },
    }


def default_index_path(dataset_name):
    return Path("data/experiments") / f"near_duplicates_{dataset_name}.json"


def save_near_duplicate_index(index, path):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    return output_path


def load_near_duplicate_index(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_or_build_near_duplicate_index(
    claims,
    dataset_name,
    path=None,
    threshold=DEFAULT_THRESHOLD,
    model_name=DEFAULT_MODEL,
    batch_size=DEFAULT_BATCH_SIZE,
    device="cpu",
    force=False,
):
    """Carga el índice si existe y coincide con el split; si no, lo construye."""
    index_path = Path(path) if path else default_index_path(dataset_name)

    if index_path.exists() and not force:
        index = load_near_duplicate_index(index_path)
        metadata = index.get("metadata", {})
        claim_ids = {claim["claim_id"] for claim in claims}

        if metadata.get("n_claims") != len(claims):
            raise ValueError(
                f"El índice {index_path} tiene "
                f"{metadata.get('n_claims')} claims y el split tiene "
                f"{len(claims)}. Regenera el índice con "
                f"--force-near-duplicates."
            )

        if set(index.get("claim_to_cluster", {})) != claim_ids:
            raise ValueError(
                f"Los claim_id de {index_path} no coinciden con el split. "
                f"Regenera el índice con --force-near-duplicates."
            )

        return index

    index = build_near_duplicate_index(
        claims,
        dataset_name=dataset_name,
        threshold=threshold,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
    )

    save_near_duplicate_index(index, index_path)

    return index
