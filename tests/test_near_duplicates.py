import pytest

from tfm_claim_detection.experiments.near_duplicates import cluster_claims


def test_cluster_claims_transitive_closure():
    similarity = [
        [1.00, 0.96, 0.90],
        [0.96, 1.00, 0.97],
        [0.90, 0.97, 1.00],
    ]

    claim_to_cluster, clusters = cluster_claims(
        similarity,
        ["a", "b", "c"],
        threshold=0.95,
    )

    assert claim_to_cluster["a"] == claim_to_cluster["b"]
    assert claim_to_cluster["b"] == claim_to_cluster["c"]
    assert len(clusters) == 1
    assert set(clusters[0]) == {"a", "b", "c"}


def test_cluster_claims_keeps_singletons():
    similarity = [
        [1.00, 0.10, 0.20],
        [0.10, 1.00, 0.30],
        [0.20, 0.30, 1.00],
    ]

    claim_to_cluster, clusters = cluster_claims(
        similarity,
        ["a", "b", "c"],
        threshold=0.95,
    )

    assert len(clusters) == 3
    assert len(set(claim_to_cluster.values())) == 3


def test_cluster_claims_rejects_non_square_matrix():
    with pytest.raises(ValueError, match="cuadrada"):
        cluster_claims(
            [[1.0, 0.9], [0.9, 1.0], [0.1, 0.2]],
            ["a", "b"],
            threshold=0.95,
        )
