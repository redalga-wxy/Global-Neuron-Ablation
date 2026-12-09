"""Paired boundary-state dynamic programming, joint interval propagation, and interface width."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from networkx.algorithms.approximation import treewidth_min_fill_in

Code = Tuple[int, ...]


@dataclass
class FiniteInterfaceModule:
    """Wide real-valued ReLU block coupled across finite-bit threshold interfaces."""

    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray

    @property
    def input_bits(self) -> int:
        return int(self.W1.shape[1])

    @property
    def output_bits(self) -> int:
        return int(self.W2.shape[0])

    def forward(self, code: Code, ablate_hidden: Optional[int] = None) -> Code:
        x = np.asarray(code, dtype=float)
        h = np.maximum(self.W1 @ x + self.b1, 0.0)
        if ablate_hidden is not None:
            h = h.copy()
            h[int(ablate_hidden)] = 0.0
        logits = self.W2 @ h + self.b2
        return tuple(int(v > 0.0) for v in logits)


@dataclass
class BoundaryDPResult:
    nonrobust: bool
    witness: Optional[Code]
    terminal_pairs: Set[Tuple[Code, Code]]
    max_states: int


def exact_chain_dp(
    modules: Sequence[FiniteInterfaceModule], target_module: int, target_hidden: int
) -> BoundaryDPResult:
    """Exact reachable-pair dynamic programming across sequential finite interfaces."""
    bits = modules[0].input_bits
    current: Dict[Tuple[Code, Code], Code] = {
        (code, code): code for code in itertools.product((0, 1), repeat=bits)
    }
    max_states = len(current)
    for j, module in enumerate(modules):
        ablate = target_hidden if j == target_module else None
        nxt: Dict[Tuple[Code, Code], Code] = {}
        for (orig_in, abl_in), source in current.items():
            pair = (module.forward(orig_in), module.forward(abl_in, ablate))
            nxt.setdefault(pair, source)
        current = nxt
        max_states = max(max_states, len(current))
    witness = next((src for (o, a), src in current.items() if o != a), None)
    return BoundaryDPResult(witness is not None, witness, set(current), max_states)


def relational_elimination_dp(
    parents: Sequence[Sequence[int]],
    local_tables: Sequence[Dict[Tuple[int, ...], Tuple[int, int]]],
    q: int,
) -> Tuple[Set[Tuple[int, int]], int]:
    """Exact paired relational join-project elimination over general DAG topologies."""
    n = len(parents)
    factors: List[Tuple[Tuple[int, ...], Set[Tuple[int, ...]]]] = []
    for i, pa in enumerate(parents):
        rows: Set[Tuple[int, ...]] = set()
        for inp in itertools.product(range(q * q), repeat=len(pa)):
            orig_in = tuple(a // q for a in inp)
            abl_in = tuple(a % q for a in inp)
            for z in (0, 1):
                o_out, a_out = local_tables[i][(*orig_in, z)][0], local_tables[i][(*abl_in, z)][1]
                rows.add((*inp, o_out * q + a_out))
        factors.append((tuple(list(pa) + [i]), rows))

    max_rows = max((len(r) for _, r in factors), default=0)
    terminal = n - 1
    remaining = set(range(terminal))
    while remaining:
        v = min(
            remaining,
            key=lambda node: len(set().union(*(set(s) for s, _ in factors if node in s))),
        )
        active = [f for f in factors if v in f[0]]
        factors = [f for f in factors if v not in f[0]]
        scope, rows = active[0]
        for s2, r2 in active[1:]:
            shared = [a for a in scope if a in s2]
            i1 = [scope.index(a) for a in shared]
            i2 = [s2.index(a) for a in shared]
            added = [a for a in s2 if a not in scope]
            ix = [s2.index(a) for a in added]
            index: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {}
            for row in r2:
                index.setdefault(tuple(row[k] for k in i2), []).append(row)
            joined = {
                row + tuple(match[k] for k in ix)
                for row in rows
                for match in index.get(tuple(row[k] for k in i1), ())
            }
            scope = scope + tuple(added)
            rows = joined
            max_rows = max(max_rows, len(rows))
        pos = scope.index(v)
        factors.append((scope[:pos] + scope[pos + 1 :], {r[:pos] + r[pos + 1 :] for r in rows}))
        remaining.remove(v)

    encoded = set(range(q * q))
    for scope, rows in factors:
        if terminal in scope:
            idx = scope.index(terminal)
            encoded &= {r[idx] for r in rows}
        elif not rows:
            encoded = set()
    return {(val // q, val % q) for val in encoded}, max_rows


def paired_interval_bound(
    A: Sequence[np.ndarray],
    B: Sequence[np.ndarray],
    bias: Sequence[np.ndarray],
    x_bounds: Sequence[Tuple[np.ndarray, np.ndarray]],
    q_cap: float,
    h: Tuple[int, int],
    head_w: np.ndarray,
) -> float:
    """Sound paired interval propagation baseline with clipped finite-state channels."""
    def affine(W, lo, hi, b=0.0):
        wp, wn = np.maximum(W, 0.0), np.minimum(W, 0.0)
        return wp @ lo + wn @ hi + b, wp @ hi + wn @ lo + b

    channels = A[0].shape[0]
    ol = ou = al = au = dl = du = np.zeros(channels, dtype=float)
    for step, (x_lo, x_hi) in enumerate(x_bounds):
        bl, bu = affine(B[step], x_lo, x_hi, bias[step])
        zl, zu = affine(A[step], ol, ou, bl)
        zu = affine(A[step], ol, ou, bu)[1]
        yl, yu = affine(A[step], al, au, bl)
        yu = affine(A[step], al, au, bu)[1]
        pl, pu = affine(A[step], dl, du)
        ol, ou = np.clip(zl, 0.0, q_cap), np.clip(zu, 0.0, q_cap)
        al, au = np.clip(yl, 0.0, q_cap), np.clip(yu, 0.0, q_cap)
        dl = np.maximum(np.minimum(pl, 0.0), ol - au)
        du = np.minimum(np.maximum(pu, 0.0), ou - al)
        if step == h[0]:
            unit = h[1]
            al[unit], au[unit] = max(yl[unit], 0.0), max(yu[unit], 0.0)
            dl[unit] = -max(zu[unit] - q_cap, 0.0)
            du[unit] = -max(zl[unit] - q_cap, 0.0)
    out_lo, out_hi = affine(head_w[None, :], dl, du)
    return float(max(abs(out_lo[0]), abs(out_hi[0])))


def relation_graph(scopes: Iterable[Sequence[str]]) -> nx.Graph:
    """Primal interface graph placing a clique on every module factor scope."""
    g = nx.Graph()
    for scope in scopes:
        g.add_nodes_from(scope)
        for i, u in enumerate(scope):
            for v in scope[i + 1 :]:
                g.add_edge(u, v)
    return g


def minfill_treewidth(graph: nx.Graph) -> int:
    if graph.number_of_nodes() == 0:
        return 0
    width, _ = treewidth_min_fill_in(graph)
    return int(width)


def weighted_information_width(n_modules: int, bits: int, target_module: int) -> int:
    """Cone-aware information width (bits) across adjacent finite interfaces."""
    best = 0
    for j in range(n_modules):
        cost = sum(2 * bits if q >= target_module + 1 else bits for q in (j, j + 1))
        best = max(best, cost)
    return best
