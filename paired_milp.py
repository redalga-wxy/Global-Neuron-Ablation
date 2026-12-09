"""Two-sided shared-input MILP discrepancy verifier with forward witness replay."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from network import Ablation, Network


@dataclass
class DiscrepancyResult:
    verdict: str
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    witness: Optional[List[float]]
    n_vars: int
    n_binary: int
    n_rows: int


class _MILPBuilder:
    def __init__(self):
        self.lb: List[float] = []
        self.ub: List[float] = []
        self.integrality: List[int] = []
        self.rows: List[Tuple[Dict[int, float], float, float]] = []

    def var(self, lo: float, hi: float, integer: bool = False) -> int:
        idx = len(self.lb)
        self.lb.append(float(lo))
        self.ub.append(float(hi))
        self.integrality.append(1 if integer else 0)
        return idx

    def row(self, coeffs: Dict[int, float], lo: float, hi: float) -> None:
        self.rows.append((coeffs, float(lo), float(hi)))

    def compile(self):
        rr, cc, vv, lbs, ubs = [], [], [], [], []
        for i, (coeffs, lo, hi) in enumerate(self.rows):
            for j, val in coeffs.items():
                if val != 0.0:
                    rr.append(i)
                    cc.append(j)
                    vv.append(float(val))
            lbs.append(lo)
            ubs.append(hi)
        mat = coo_array((vv, (rr, cc)), shape=(len(self.rows), len(self.lb))).tocsc()
        bounds = Bounds(np.asarray(self.lb, dtype=float), np.asarray(self.ub, dtype=float))
        return mat, np.asarray(lbs, dtype=float), np.asarray(ubs, dtype=float), bounds, np.asarray(self.integrality, dtype=np.int8)


def _encode_branch(
    mdl: _MILPBuilder, net: Network, xvars: List[int], ablate: Ablation, pre, post
) -> int:
    prev = list(xvars)
    for layer, (W, b) in enumerate(net.weights):
        W = np.asarray(W, dtype=float)
        b = np.asarray(b, dtype=float)
        zlo, zhi = pre[layer]
        ylo, yhi = post[layer]
        ablated_here = {idx for la, idx in ablate if la == layer}
        cur: List[int] = []
        for i in range(W.shape[0]):
            if i in ablated_here:
                cur.append(mdl.var(0.0, 0.0))
                continue
            affine = {prev[j]: float(W[i, j]) for j in range(W.shape[1]) if W[i, j] != 0.0}
            if net.activations[layer] == "linear":
                y = mdl.var(float(ylo[i]), float(yhi[i]))
                row = dict(affine)
                row[y] = row.get(y, 0.0) - 1.0
                mdl.row(row, -float(b[i]), -float(b[i]))
                cur.append(y)
                continue
            L, U = float(zlo[i]), float(zhi[i])
            if U <= 0.0:
                y = mdl.var(0.0, 0.0)
            elif L >= 0.0:
                y = mdl.var(max(0.0, float(ylo[i])), max(0.0, float(yhi[i])))
                row = dict(affine)
                row[y] = row.get(y, 0.0) - 1.0
                mdl.row(row, -float(b[i]), -float(b[i]))
            else:
                y = mdl.var(0.0, U)
                gate = mdl.var(0.0, 1.0, integer=True)
                r1 = {y: 1.0}
                for j, val in affine.items():
                    r1[j] = r1.get(j, 0.0) - val
                mdl.row(r1, float(b[i]), np.inf)
                r2 = {y: 1.0, gate: -L}
                for j, val in affine.items():
                    r2[j] = r2.get(j, 0.0) - val
                mdl.row(r2, -np.inf, float(b[i]) - L)
                mdl.row({y: 1.0, gate: -U}, -np.inf, 0.0)
            cur.append(y)
        prev = cur
    if len(prev) != 1:
        raise ValueError("Shared-input MILP verifier expects a scalar output")
    return prev[0]


def verify_discrepancy(
    net: Network,
    ablate: Ablation,
    eps: float = 1e-2,
    timeout: float = 60.0,
    margin: float = 1e-6,
) -> DiscrepancyResult:
    """Bound sup_x |M(x) - (M / ablate)(x)| via two shared-input MILP solves."""
    mdl = _MILPBuilder()
    boolean_domain = net.domain == "boolean"
    xvars = [mdl.var(0.0, 1.0, integer=boolean_domain) for _ in range(net.input_dim)]
    pre_orig, post_orig = net.interval_bounds()
    pre_abl, post_abl = net.interval_bounds(ablate)
    y_orig = _encode_branch(mdl, net, xvars, frozenset(), pre_orig, post_orig)
    y_abl = _encode_branch(mdl, net, xvars, ablate, pre_abl, post_abl)
    A, lbs, ubs, bounds, integ = mdl.compile()
    constraints = LinearConstraint(A, lbs, ubs)

    best_lower = 0.0
    best_witness: Optional[List[float]] = None
    dual_uppers: List[float] = []
    all_optimal = True

    for sign in (1.0, -1.0):
        c = np.zeros(len(mdl.lb), dtype=float)
        c[y_orig] = -sign
        c[y_abl] = sign
        res = milp(
            c=c,
            integrality=integ,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": float(timeout) / 2.0, "mip_rel_gap": 0.0},
        )
        if res.x is not None and len(res.x) >= net.input_dim:
            raw_x = np.asarray(res.x[: net.input_dim], dtype=float)
            pt = np.rint(np.clip(raw_x, 0.0, 1.0)) if boolean_domain else np.clip(raw_x, 0.0, 1.0)
            replayed = abs(net.discrepancy(pt, ablate))
            if replayed >= best_lower:
                best_lower = replayed
                best_witness = pt.tolist()
        dual = getattr(res, "mip_dual_bound", None)
        if res.status == 0 and dual is not None and math.isfinite(float(dual)):
            dual_uppers.append(max(0.0, -float(dual)))
        else:
            all_optimal = False

    upper = max(dual_uppers) if (all_optimal and len(dual_uppers) == 2) else None
    if best_lower > eps + margin:
        verdict = "nonrobust"
    elif upper is not None and upper <= max(0.0, eps - margin):
        verdict = "robust"
    else:
        verdict = "unknown"

    return DiscrepancyResult(
        verdict=verdict,
        lower_bound=best_lower,
        upper_bound=upper,
        witness=best_witness,
        n_vars=len(mdl.lb),
        n_binary=int(integ.sum()),
        n_rows=len(mdl.rows),
    )
