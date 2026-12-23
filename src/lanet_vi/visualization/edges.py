"""Edge sampling shared by layout and drawing backends."""

import random

import networkx as nx

from lanet_vi.models.config import VisualizationConfig


def select_visible_edges(
    graph: nx.Graph,
    config: VisualizationConfig,
    seed: int | None = None,
) -> list[tuple[int, int]]:
    """
    Select the edges to draw: an independent Bernoulli draw per edge, as the C++ did.

    Parameters
    ----------
    graph : nx.Graph
        Network graph
    config : VisualizationConfig
        ``edges_percent`` and ``min_edges``
    seed : int | None
        Seed of the draw, so the same seed gives the same picture

    Returns
    -------
    List[Tuple[int, int]]
        Edges to render, in the graph's order

    Notes
    -----
    Every edge is kept with probability ``max(edges_percent, min_edges / E)``
    (``graphics_kcores.cpp`` ``addCluster``), so about that fraction of the edges is
    drawn, spread over all shells in proportion to their edge counts.
    """
    edges = list(graph.edges())
    num_edges = len(edges)
    if num_edges == 0:
        return []

    probability = max(config.edges_percent, config.min_edges / num_edges)
    if probability >= 1.0:
        return edges
    if probability <= 0.0:
        return []

    rng = random.Random(seed)
    return [edge for edge in edges if rng.random() < probability]
