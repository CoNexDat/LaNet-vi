"""Test the layout entry points in a process without a plotting backend."""

import subprocess
import sys


def test_layout_without_matplotlib() -> None:
    """Neither package import nor the standard layout should load a plotting library."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['matplotlib'] = None
sys.modules['PIL'] = None
import networkx as nx
import lanet_vi

graph = nx.cycle_graph(6)
assert len(lanet_vi.lanetvi_layout(graph)) == 6
network = lanet_vi.Network(graph)
network.decompose()
assert len(network.compute_layout().visible_edges) == 6
""",
        ],
        check=True,
    )
