from need_radar.clustering import cluster_vectors, representative_indices


def test_cluster_vectors_groups_nearby_vectors() -> None:
    vectors = [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]]
    labels = cluster_vectors(vectors, distance_threshold=0.1)
    assert labels[0] == labels[1]
    assert labels[0] != labels[2]


def test_representative_indices_prefers_cluster_center() -> None:
    vectors = [[1.0, 0.0], [0.9, 0.1], [0.7, 0.3], [0.0, 1.0]]
    representatives = representative_indices([0, 1, 2, 3], vectors, limit=1)
    assert representatives == [2]
