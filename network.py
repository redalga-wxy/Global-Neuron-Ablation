"""Layered ReLU network representation, single-neuron zero ablation, and interval bounds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Tuple

import networkx as nx
import numpy as np

Neuron = Tuple[int, int]
Ablation = FrozenSet[Neuron]


@dataclass
class Network:
    """Feedforward network with affine layers (W, b) and scalar output."""

    weights: List[Tuple[np.ndarray, np.ndarray]]
    activations: List[str]
    input_dim: int
    threshold: Optional[float] = 0.0
    domain: str = "boolean"

    def num_layers(self) -> int:
        return len(self.weights)

    def hidden_units(self) -> List[Neuron]:
        return [
            (layer, i)
            for layer in range(self.num_layers() - 1)
            for i in range(self.weights[layer][0].shape[0])
        ]

    def forward(self, x, ablate: Ablation = frozenset()) -> float:
        """Evaluate scalar output on x in R^d under optional hidden-unit zero ablation."""
        a = np.asarray(x, dtype=float)
        for layer, (W, b) in enumerate(self.weights):
            z = W @ a + b
            a = np.maximum(z, 0.0) if self.activations[layer] == "relu" else z
            for la, idx in ablate:
                if la == layer:
                    a[idx] = 0.0
        return float(a[0])

    def label(self, x, ablate: Ablation = frozenset()) -> int:
        if self.threshold is None:
            raise ValueError("Boolean label requires a scalar threshold")
        return int(self.forward(x, ablate) > self.threshold)

    def discrepancy(self, x, ablate: Ablation) -> float:
        """Signed output difference M(x) - (M / ablate)(x)."""
        return self.forward(x) - self.forward(x, ablate)

    def rescale_box(self, lo: np.ndarray, hi: np.ndarray) -> "Network":
        """Reparameterize an input box [lo, hi] onto the unit cube [0, 1]^d."""
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        W0, b0 = self.weights[0]
        first = (W0 * (hi - lo)[None, :], b0 + W0 @ lo)
        rest = [(W.copy(), b.copy()) for W, b in self.weights[1:]]
        return Network([first] + rest, list(self.activations), self.input_dim, self.threshold, "box")

    def to_dag(self) -> nx.DiGraph:
        """Static computation DAG over nonzero weights."""
        g = nx.DiGraph()
        prev = [f"in_{i}" for i in range(self.input_dim)]
        g.add_nodes_from(prev)
        for layer, (W, _) in enumerate(self.weights):
            cur = []
            for i in range(W.shape[0]):
                node = f"l{layer}_n{i}"
                g.add_node(node)
                for j in np.flatnonzero(W[i]):
                    g.add_edge(prev[int(j)], node)
                cur.append(node)
            prev = cur
        return g

    def interval_bounds(self, ablate: Ablation = frozenset()):
        """Pre- and post-activation interval bounds over [0, 1]^d."""
        lo = np.zeros(self.input_dim, dtype=float)
        hi = np.ones(self.input_dim, dtype=float)
        pre, post = [], []
        for layer, (W, b) in enumerate(self.weights):
            W = np.asarray(W, dtype=float)
            b = np.asarray(b, dtype=float)
            wp, wn = np.maximum(W, 0.0), np.minimum(W, 0.0)
            zlo = wp @ lo + wn @ hi + b
            zhi = wp @ hi + wn @ lo + b
            if self.activations[layer] == "relu":
                ylo, yhi = np.maximum(zlo, 0.0), np.maximum(zhi, 0.0)
            elif self.activations[layer] == "linear":
                ylo, yhi = zlo.copy(), zhi.copy()
            else:
                raise ValueError(f"Unsupported activation {self.activations[layer]!r}")
            for la, idx in ablate:
                if la == layer:
                    zlo[idx] = zhi[idx] = ylo[idx] = yhi[idx] = 0.0
            pre.append((zlo.copy(), zhi.copy()))
            post.append((ylo.copy(), yhi.copy()))
            lo, hi = ylo, yhi
        return pre, post
