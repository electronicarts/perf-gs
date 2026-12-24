# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Vectorized connected-component helpers shared by the SfM stages."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def undirected_components(
    num_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Label the connected components of an undirected graph given as an edge list.

    Returns ``(num_components, labels)`` where ``labels`` has shape ``(num_nodes,)``.
    Isolated nodes receive their own label.
    """
    if num_nodes == 0:
        return 0, np.zeros(0, dtype=np.int32)
    if edge_u.size == 0:
        return num_nodes, np.arange(num_nodes, dtype=np.int32)
    graph = csr_matrix(
        (np.ones(edge_u.shape[0], dtype=np.int32), (edge_u, edge_v)),
        shape=(num_nodes, num_nodes),
    )
    count, labels = connected_components(graph, directed=False)
    return int(count), labels.astype(np.int32, copy=False)


def bipartite_components(
    num_left: int, num_right: int, left: np.ndarray, right: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Label the components of a bipartite graph (for example cameras and points).

    ``left[k]`` and ``right[k]`` give the endpoints of edge ``k`` in their own index
    spaces. Returns ``(num_components, left_labels, right_labels)``.
    """
    count, labels = undirected_components(
        num_left + num_right,
        np.asarray(left, dtype=np.int64),
        np.asarray(right, dtype=np.int64) + num_left,
    )
    return count, labels[:num_left], labels[num_left:]
