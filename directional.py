"""Directional sign consistency (ARSC), single-corner, and local monotone certificates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from network import Neuron, Network


def _inode(i: int) -> str:
    return f"in_{i}"


def _nnode(layer: int, index: int) -> str:
    return f"l{layer}_n{index}"


def _sign_bit(weight: float) -> int:
    if weight == 0.0:
        raise ValueError("Zero-weight edges do not enter sign constraints")
    return 0 if weight > 0.0 else 1


def _bit_sign(bit: int) -> int:
    return 1 if int(bit) == 0 else -1


@dataclass
class XorSystem:
    """Linear parity constraints over GF(2) solved via bitset Gaussian elimination."""

    var_index: Dict[str, int] = field(default_factory=dict)
    equations: List[Tuple[int, int, str]] = field(default_factory=list)

    def var(self, name: str) -> int:
        if name not in self.var_index:
            self.var_index[name] = len(self.var_index)
        return self.var_index[name]

    def add(self, names: Sequence[str], rhs: int, reason: str) -> None:
        mask = 0
        for name in names:
            mask ^= 1 << self.var(name)
        self.equations.append((mask, int(rhs) & 1, reason))

    def solve(self) -> Tuple[Optional[Dict[str, int]], Optional[str]]:
        pivots: Dict[int, Tuple[int, int, str]] = {}
        for mask0, rhs0, reason in self.equations:
            mask, rhs = mask0, rhs0
            while mask:
                p = (mask & -mask).bit_length() - 1
                if p not in pivots:
                    pivots[p] = (mask, rhs, reason)
                    break
                pm, pr, _ = pivots[p]
                mask ^= pm
                rhs ^= pr
            if mask == 0 and rhs:
                return None, reason
        x = [0] * len(self.var_index)
        for p in sorted(pivots, reverse=True):
            mask, rhs, _ = pivots[p]
            rest = mask & ~(1 << p)
            val = rhs
            while rest:
                q = (rest & -rest).bit_length() - 1
                val ^= x[q]
                rest &= rest - 1
            x[p] = val
        inv = {idx: name for name, idx in self.var_index.items()}
        return {inv[i]: x[i] for i in range(len(x))}, None


@dataclass
class ARSCCertificate:
    feasible: bool
    mode: str
    direction: Optional[List[int]]
    lower_corner: Optional[List[float]]
    upper_corner: Optional[List[float]]
    output_sign: Optional[int]
    failure_reason: Optional[str] = None


def _edge_weight(net: Network, u: str, v: str) -> float:
    ls, ns = v.split("_")
    layer, i = int(ls[1:]), int(ns[1:])
    j = int(u.split("_")[1]) if u.startswith("in_") else int(u.split("_")[1][1:])
    return float(net.weights[layer][0][i, j])


def _build_arsc_system(net: Network, h: Neuron, require_output_sign: bool):
    if net.weights[-1][0].shape[0] != 1 or net.activations[-1] != "linear":
        raise ValueError("ARSC requires a single scalar linear output")
    if any(a != "relu" for a in net.activations[:-1]):
        raise ValueError("ARSC requires ReLU hidden layers")
    dag = net.to_dag()
    out = _nnode(net.num_layers() - 1, 0)
    relevant = nx.ancestors(dag, out) | {out}
    dag = dag.subgraph(relevant).copy()
    hnode = _nnode(*h)
    if hnode not in dag or not nx.has_path(dag, hnode, out):
        return None, "no_static_path"

    affected = (nx.descendants(dag, hnode) | {hnode}) & relevant
    affected_hidden = {v for v in affected if v != out}
    baseline = set(affected_hidden)
    for v in list(affected_hidden):
        baseline |= nx.ancestors(dag, v)
    baseline.discard(out)

    sys = XorSystem()
    for v in sorted(baseline):
        sys.var(f"a:{v}")
    for v in sorted(affected_hidden):
        sys.var(f"e:{v}")
        sys.var(f"m:{v}")

    for v in sorted(baseline):
        if v.startswith("in_"):
            continue
        for u in dag.predecessors(v):
            w = _edge_weight(net, u, v)
            if w == 0.0 or (v in affected_hidden and v != hnode and u == hnode):
                continue
            sys.add([f"a:{v}", f"a:{u}"], _sign_bit(w), f"baseline {u}->{v}")

    sys.add([f"e:{hnode}"], 0, "E_h=+1")
    sys.add([f"m:{hnode}", f"a:{hnode}"], 0, "M_h=A_h")

    for v in sorted(affected_hidden - {hnode}):
        parents = [u for u in dag.predecessors(v) if u in affected_hidden]
        for u in parents:
            w = _edge_weight(net, u, v)
            sys.add([f"e:{v}", f"e:{u}"], _sign_bit(w), f"diff_sign {u}->{v}")
            sys.add([f"m:{v}", f"m:{u}"], _sign_bit(w), f"diff_polarity {u}->{v}")
        sys.add([f"a:{v}", f"e:{v}", f"m:{v}"], 0, f"compatibility {v}")

    output_parents = [u for u in dag.predecessors(out) if u in affected_hidden]
    if require_output_sign:
        sys.var("e:OUTPUT")
    for u in output_parents:
        w = _edge_weight(net, u, out)
        sys.add([f"m:{u}"], _sign_bit(w), f"out_monotonicity {u}")
        if require_output_sign:
            sys.add(["e:OUTPUT", f"e:{u}"], _sign_bit(w), f"out_sign {u}")
    return sys, None


def certify_arsc(net: Network, h: Neuron) -> ARSCCertificate:
    """Check syntactic one-corner (or two-corner) ARSC directional alignment."""
    for one_corner in (True, False):
        sys, early = _build_arsc_system(net, h, one_corner)
        if sys is None:
            return ARSCCertificate(False, "unknown", None, None, None, None, early)
        sol, reason = sys.solve()
        if sol is None:
            if one_corner:
                continue
            return ARSCCertificate(False, "unknown", None, None, None, None, reason)
        direction = [_bit_sign(sol.get(f"a:{_inode(i)}", 0)) for i in range(net.input_dim)]
        lo = [0.0 if s == 1 else 1.0 for s in direction]
        hi = [1.0 if s == 1 else 0.0 for s in direction]
        out_sign = _bit_sign(sol["e:OUTPUT"]) if one_corner else None
        mode = "one_corner" if one_corner else "two_corner"
        return ARSCCertificate(True, mode, direction, lo, hi, out_sign, None)
    raise AssertionError("Unreachable")


def certified_delta(net: Network, h: Neuron, cert: ARSCCertificate) -> float:
    """Evaluate exact global discrepancy at the certified corner(s)."""
    if not cert.feasible:
        raise ValueError("Certificate is infeasible")
    ab = frozenset({h})
    if cert.mode == "one_corner":
        corner = cert.upper_corner if cert.output_sign == 1 else cert.lower_corner
        return abs(net.discrepancy(corner, ab))
    return max(abs(net.discrepancy(cert.lower_corner, ab)), abs(net.discrepancy(cert.upper_corner, ab)))


def local_monotone_corner(net: Network, h: Neuron) -> Optional[float]:
    """Certify exact discrepancy via paired interval difference-Jacobian sign consistency."""
    ab = frozenset({h})
    pre_o, _ = net.interval_bounds()
    pre_a, _ = net.interval_bounds(ab)
    d = net.input_dim
    jo_l = jo_u = ja_l = ja_u = None
    dl = np.zeros((d, d), dtype=float)
    du = np.zeros((d, d), dtype=float)
    aff = np.zeros(d, dtype=bool)

    for layer, (W, _) in enumerate(net.weights):
        W = np.asarray(W, dtype=float)
        wp, wn = np.maximum(W, 0.0), np.minimum(W, 0.0)
        if layer == 0:
            zol = zou = zal = zau = W.copy()
        else:
            zol, zou = wp @ jo_l + wn @ jo_u, wp @ jo_u + wn @ jo_l
            zal, zau = wp @ ja_l + wn @ ja_u, wp @ ja_u + wn @ ja_l
        dzl, dzu = wp @ dl + wn @ du, wp @ du + wn @ dl
        reach = np.any((W != 0.0) & aff[None, :], axis=1)
        if layer < net.num_layers() - 1:
            oa, od = pre_o[layer][0] > 0.0, pre_o[layer][1] < 0.0
            aa, ad = pre_a[layer][0] > 0.0, pre_a[layer][1] < 0.0
            jo_l = np.where(oa[:, None], zol, np.minimum(0.0, zol))
            jo_u = np.where(oa[:, None], zou, np.maximum(0.0, zou))
            ja_l = np.where(aa[:, None], zal, np.minimum(0.0, zal))
            ja_u = np.where(aa[:, None], zau, np.maximum(0.0, zau))
            jo_l[od] = jo_u[od] = 0.0
            ja_l[ad] = ja_u[ad] = 0.0
            dl = np.where((oa & aa)[:, None], dzl, jo_l - ja_u)
            du = np.where((oa & aa)[:, None], dzu, jo_u - ja_l)
            dl[od & ad] = du[od & ad] = 0.0
        else:
            dl, du = dzl, dzu
        dl[~reach] = du[~reach] = 0.0
        aff = reach
        if layer == h[0]:
            ja_l[h[1]] = ja_u[h[1]] = 0.0
            dl[h[1]], du[h[1]] = jo_l[h[1]], jo_u[h[1]]
            aff[h[1]] = True

    grad_lo, grad_hi = dl[0], du[0]
    pos, neg = grad_lo >= 0.0, grad_hi <= 0.0
    if np.any(~(pos | neg)):
        return None
    x_lo = np.where(pos, 0.0, 1.0)
    x_hi = 1.0 - x_lo
    return float(max(abs(net.discrepancy(x_lo, ab)), abs(net.discrepancy(x_hi, ab))))


def fix_monotone_inputs(net: Network, fixed: Dict[int, float]) -> Network:
    """Fold certified partially monotone coordinates into the first-layer bias."""
    keep = [i for i in range(net.input_dim) if i not in fixed]
    W0, b0 = net.weights[0]
    b = np.asarray(b0, dtype=float).copy()
    for idx, val in fixed.items():
        b += W0[:, int(idx)] * float(val)
    rest = [(W.copy(), c.copy()) for W, c in net.weights[1:]]
    return Network([(W0[:, keep].copy(), b)] + rest, list(net.activations), len(keep), net.threshold, net.domain)
