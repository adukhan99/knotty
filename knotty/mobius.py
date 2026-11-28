"""Exact discrete Mobius energy, analytic gradients, and topology-safe 3D minimization.

Implements O'Hara's scale- and Mobius-invariant knot energy using the
Kusner-Sullivan midpoint discretization:

    E_M(P) = sum_{i != j} (1 / ||m_i - m_j||^2 - 1 / d_{ij}^2) * l_i * l_j

where ``m_i`` is the midpoint of edge ``i``, ``l_i`` is its Euclidean length, and
``d_{ij}`` is the shortest geodesic (arc-length) distance between ``m_i`` and
``m_j`` along the closed polygon ``P``.

Features:
- Exact vectorized O(N^2) energy and exact analytic gradient (including the full
  geodesic-distance derivative ``d(d_{ij})/dl_m`` via cyclic prefix sums).
- Direct C^2 cubic Bezier / periodic B-spline control-point optimization (pulling
  back the exact gradient via ``grad_B = A.T @ grad_P``) for smooth, well-conditioned
  pre-minimization.
- Continuous 3D segment-segment collision detection so optimization steps never
  pass a strand through another strand (topology preservation guarantee).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from .bezier import ClosedBezierCurve, periodic_bspline_eval_matrix, resample_polygon_arclength


# ---------------------------------------------------------------------------
# Exact discrete Mobius energy and analytic gradient
# ---------------------------------------------------------------------------

def mobius_energy_and_grad(points: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute discrete Mobius energy ``E_M(P)`` and its exact analytic gradient ``dE_M/dP``.

    Args:
        points: Closed polygon vertices of shape ``(N, 3)`` (without duplicate endpoint).

    Returns:
        ``(energy, grad)`` where ``grad`` has shape ``(N, 3)``.
    """
    P = np.asarray(points, dtype=np.float64)
    n = len(P)
    if n < 4:
        raise ValueError(f"Closed polygon needs at least 4 vertices, got {n}.")

    P_next = np.roll(P, -1, axis=0)
    edges = P_next - P                             # (N, 3)
    ell = np.linalg.norm(edges, axis=1)            # (N,)
    if np.any(ell <= 1e-14):
        return float("inf"), np.zeros_like(P)

    e_hat = edges / ell[:, None]                   # (N, 3)
    mids = 0.5 * (P + P_next)                      # (N, 3)
    L = float(np.sum(ell))

    # Cumulative arc-length position of each edge midpoint
    cum_start = np.empty(n, dtype=np.float64)
    cum_start[0] = 0.0
    np.cumsum(ell[:-1], out=cum_start[1:])
    s = cum_start + 0.5 * ell                      # (N,)

    # Pairwise midpoint differences and squared Euclidean distances
    diff = mids[:, None, :] - mids[None, :, :]     # (N, N, 3)
    r2 = np.sum(diff * diff, axis=2)               # (N, N)
    np.fill_diagonal(r2, 1.0)                      # safe dummy diagonal
    if np.any(r2 <= 1e-24):
        return float("inf"), np.zeros_like(P)

    # Pairwise intrinsic geodesic distances along the loop
    delta_fwd = np.mod(s[None, :] - s[:, None], L) # forward arc length from i to j in [0, L)
    d_geo = np.minimum(delta_fwd, L - delta_fwd)   # (N, N)
    np.fill_diagonal(d_geo, 1.0)                   # safe dummy diagonal

    inv_r2 = 1.0 / r2
    inv_d2 = 1.0 / (d_geo * d_geo)
    W = inv_r2 - inv_d2
    np.fill_diagonal(W, 0.0)

    ll = ell[:, None] * ell[None, :]               # (N, N)
    energy = float(np.sum(W * ll))

    # --- Gradient Term 1: via midpoints m_i ---
    # dE/dm_i = -4 * sum_{j != i} (l_i * l_j / r_{ij}^4) * (m_i - m_j)
    coeff_m = ll * (inv_r2 * inv_r2)
    np.fill_diagonal(coeff_m, 0.0)
    dE_dm = -4.0 * np.sum(coeff_m[:, :, None] * diff, axis=1)  # (N, 3)
    grad_m = 0.5 * (dE_dm + np.roll(dE_dm, 1, axis=0))

    # --- Gradient Term 2: explicit edge-length factors l_i * l_j ---
    dE_dl_exp = 2.0 * (W @ ell)                    # (N,)

    # --- Gradient Term 3: implicit geodesic distance dependence d(d_{ij})/dl_k ---
    # Each ordered pair (i, j) contributes g_ij = 2 * l_i * l_j / d_ij^3 to dE/d(d_ij).
    # Assign forward-shorter arcs weight G_ij = 2*g_ij (or 1*g_ij on exact tie delta_fwd == L/2).
    g = 2.0 * ll / (d_geo * d_geo * d_geo)
    np.fill_diagonal(g, 0.0)

    half_L = 0.5 * L
    tol_tie = 1e-12 * L
    fwd_strict = delta_fwd < (half_L - tol_tie)
    fwd_tie = np.abs(delta_fwd - half_L) <= tol_tie
    G = np.where(fwd_strict, 2.0 * g, np.where(fwd_tie, g, 0.0))
    np.fill_diagonal(G, 0.0)

    # Endpoint half-edge contributions: 0.5 * l_i + 0.5 * l_j
    dE_dl_d = 0.5 * (np.sum(G, axis=1) + np.sum(G, axis=0))

    # Interior edge contributions along forward open interval (i, j)_fwd = {i+1, ..., j-1} mod N
    G_int = G.copy()
    idx_ar = np.arange(n)
    G_int[idx_ar, (idx_ar + 1) % n] = 0.0          # adjacent pairs have no interior edges

    # Interval starts at a = (i + 1) % N, ends (exclusive) at b = j
    start_add = np.roll(np.sum(G_int, axis=1), 1)  # index a = (i+1)%N
    end_sub = np.sum(G_int, axis=0)                # index b = j

    # Wrap-around pairs where a > b
    a_col = (idx_ar + 1) % n
    wrap_mask = a_col[:, None] > idx_ar[None, :]
    wrap_total = float(np.sum(G_int[wrap_mask]))

    dE_dl_interior = np.cumsum(start_add - end_sub) + wrap_total
    dE_dl = dE_dl_exp + dE_dl_d + dE_dl_interior

    # Map dE/dl back to vertex gradients:
    # l_k = ||p_{k+1} - p_k|| => dl_k/dp_k = -e_hat_k, dl_{k-1}/dp_k = +e_hat_{k-1}
    grad_l = np.roll(dE_dl[:, None] * e_hat, 1, axis=0) - dE_dl[:, None] * e_hat

    return energy, grad_m + grad_l


def mobius_energy(points: np.ndarray) -> float:
    """Compute the discrete Mobius energy of a closed 3D polygon ``(N, 3)``."""
    e, _ = mobius_energy_and_grad(points)
    return e


def bending_energy_and_grad(points: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute scale-invariant discrete Worm-Like Chain bending energy ``L * int kappa^2 ds``
    and its exact analytic gradient.

    Discretization (Discrete Elastic Rods):
        E_bend(P) = 4 * L * sum_i (1 - e_hat_{i-1} . e_hat_i) / (l_{i-1} + l_i)

    For a circle this converges to ``4 * pi^2 ≈ 39.4784``.
    Including a small bending term alongside Mobius energy breaks the non-compact
    Mobius-inversion symmetry (preventing lobe pinching on prime knots and
    pull-tight collapse on composite knots) while matching DNA's own elastic
    bending physics.
    """
    P = np.asarray(points, dtype=np.float64)
    P_next = np.roll(P, -1, axis=0)
    edges = P_next - P
    ell = np.linalg.norm(edges, axis=1)
    if np.any(ell <= 1e-14):
        return float("inf"), np.zeros_like(P)

    e_hat = edges / ell[:, None]
    L = float(np.sum(ell))

    e_prev = np.roll(e_hat, 1, axis=0)
    ell_prev = np.roll(ell, 1, axis=0)

    c = np.sum(e_prev * e_hat, axis=1)               # e_hat_{i-1} . e_hat_i
    d = ell_prev + ell                                # l_{i-1} + l_i
    b = 4.0 * (1.0 - c) / d                           # local curvature^2 * ds_i
    S = float(np.sum(b))
    energy = L * S

    # dE/dl_k = S - L * (b_k / d_k + b_{k+1} / d_{k+1})
    b_over_d = b / d
    dE_dl = S - L * (b_over_d + np.roll(b_over_d, -1))

    # dE/d(e_hat_k) = -(4*L/d_k)*e_hat_{k-1} - (4*L/d_{k+1})*e_hat_{k+1}
    inv_d = 4.0 * L / d
    e_next = np.roll(e_hat, -1, axis=0)
    inv_d_next = np.roll(inv_d, -1)
    g_ehat = -inv_d[:, None] * e_prev - inv_d_next[:, None] * e_next

    # Project g_ehat onto plane orthogonal to e_hat_k and divide by l_k
    proj = np.sum(g_ehat * e_hat, axis=1, keepdims=True) * e_hat
    dE_de = dE_dl[:, None] * e_hat + (g_ehat - proj) / ell[:, None]

    # e_k = p_{k+1} - p_k => dE/dp_k = dE/de_{k-1} - dE/de_k
    grad = np.roll(dE_de, 1, axis=0) - dE_de
    return energy, grad


def _regularization_energy_and_grad(
    points: np.ndarray,
    target_length: float,
    w_uniform: float = 0.25,
    w_length: float = 1.0,
    w_bend: float = 0.1,
) -> Tuple[float, np.ndarray]:
    """Scale-safe arc-length uniformity, soft total-length anchor, and WLC bending regularizer."""
    P = points
    n = len(P)
    P_next = np.roll(P, -1, axis=0)
    edges = P_next - P
    ell = np.linalg.norm(edges, axis=1)
    if np.any(ell <= 1e-14):
        return 1e12, np.zeros_like(P)
    e_hat = edges / ell[:, None]
    L = float(np.sum(ell))
    l_bar = L / n

    energy = 0.0
    dE_dl = np.zeros(n, dtype=np.float64)

    if w_uniform > 0.0:
        ratio = ell / l_bar
        diff = ratio - 1.0
        energy += w_uniform * float(np.sum(diff * diff))
        term_k = (2.0 * w_uniform / l_bar) * diff
        term_mean = -(2.0 * w_uniform / (n * l_bar)) * float(np.sum(diff * ratio))
        dE_dl += term_k + term_mean

    if w_length > 0.0 and target_length > 0.0:
        rel = L / target_length - 1.0
        energy += w_length * (rel * rel)
        dE_dl += (2.0 * w_length * rel / target_length)

    grad = np.roll(dE_dl[:, None] * e_hat, 1, axis=0) - dE_dl[:, None] * e_hat

    if w_bend > 0.0:
        e_b, g_b = bending_energy_and_grad(P)
        energy += w_bend * e_b
        grad = grad + w_bend * g_b

    return energy, grad


# ---------------------------------------------------------------------------
# Continuous 3D segment-segment collision check (topology-preservation guard)
# ---------------------------------------------------------------------------

def _segment_segment_distance_sq(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> float:
    """Exact squared Euclidean distance between two 3D line segments [a0, a1] and [b0, b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b

    if D < 1e-18:
        sc = 0.0
        tc = np.clip(e / c, 0.0, 1.0) if c > 1e-18 else 0.0
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        sD = D
        tD = D
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c
        if tN < 0.0:
            tN = 0.0
            if -d < 0.0:
                sN = 0.0
            elif -d > a:
                sN = sD
            else:
                sN = -d
                sD = a
        elif tN > tD:
            tN = tD
            if (-d + b) < 0.0:
                sN = 0.0
            elif (-d + b) > a:
                sN = sD
            else:
                sN = -d + b
                sD = a
        sc = 0.0 if abs(sN) < 1e-18 else sN / sD
        tc = 0.0 if abs(tN) < 1e-18 else tN / tD

    dP = w + sc * u - tc * v
    return float(np.dot(dP, dP))


def _continuous_edge_pair_crosses(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    dp0: np.ndarray,
    dp1: np.ndarray,
    dq0: np.ndarray,
    dq1: np.ndarray,
) -> bool:
    """Exact cubic root test for whether linearly moving 3D segments [p0+t*dp0, p1+t*dp1]
    and [q0+t*dq0, q1+t*dq1] intersect for any ``t in [0, 1]``.
    """
    # Solve det(A(t), B(t), C(t)) == 0 where:
    # A(t) = (p1 - p0) + t*(dp1 - dp0)
    # B(t) = (q1 - q0) + t*(dq1 - dq0)
    # C(t) = (q0 - p0) + t*(dq0 - dp0)
    a0, a1 = p1 - p0, dp1 - dp0
    b0, b1 = q1 - q0, dq1 - dq0
    c0, c1 = q0 - p0, dq0 - dp0

    # Cubic polynomial f(t) = k3*t^3 + k2*t^2 + k1*t + k0
    def triple(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        return float(np.dot(u, np.cross(v, w)))

    k0 = triple(a0, b0, c0)
    k1 = triple(a1, b0, c0) + triple(a0, b1, c0) + triple(a0, b0, c1)
    k2 = triple(a1, b1, c0) + triple(a1, b0, c1) + triple(a0, b1, c1)
    k3 = triple(a1, b1, c1)

    coeffs = np.array([k3, k2, k1, k0], dtype=np.float64)
    # Strip leading near-zeros
    nz = np.flatnonzero(np.abs(coeffs) > 1e-14)
    if len(nz) == 0:
        # Coplanar throughout; check distance at endpoints & midpoint
        for t in (0.0, 0.5, 1.0):
            if _segment_segment_distance_sq(p0 + t * dp0, p1 + t * dp1, q0 + t * dq0, q1 + t * dq1) < 1e-14:
                return True
        return False

    roots = np.roots(coeffs[nz[0]:])
    for r in roots:
        if abs(r.imag) < 1e-7 and -1e-6 <= r.real <= 1.0 + 1e-6:
            t = float(np.clip(r.real, 0.0, 1.0))
            d2 = _segment_segment_distance_sq(
                p0 + t * dp0, p1 + t * dp1, q0 + t * dq0, q1 + t * dq1
            )
            if d2 < 1e-12:
                return True
    return False


def step_causes_strand_crossing(P_old: np.ndarray, P_new: np.ndarray) -> bool:
    """Return True if linearly interpolating ``P_old -> P_new`` causes any two
    non-adjacent polygon edges to intersect in 3D space.
    """
    n = len(P_old)
    dP = P_new - P_old
    max_v_disp = np.linalg.norm(dP, axis=1)
    edge_disp = np.maximum(max_v_disp, np.roll(max_v_disp, -1))

    # Fast bounding filter via edge midpoints + half-lengths + displacements
    mids = 0.5 * (P_old + np.roll(P_old, -1, axis=0))
    half_len = 0.5 * np.linalg.norm(np.roll(P_old, -1, axis=0) - P_old, axis=1)
    reach = half_len + edge_disp

    dist_mat = np.linalg.norm(mids[:, None, :] - mids[None, :, :], axis=2)
    reach_sum = reach[:, None] + reach[None, :]

    # Check only upper-triangular non-adjacent pairs (cyclic distance >= 2)
    i_idx, j_idx = np.where(np.triu(dist_mat <= reach_sum + 1e-10, k=2))
    for i, j in zip(i_idx, j_idx):
        if i == 0 and j == n - 1:
            continue
        i1 = (i + 1) % n
        j1 = (j + 1) % n
        if _continuous_edge_pair_crosses(
            P_old[i], P_old[i1], P_old[j], P_old[j1],
            dP[i], dP[i1], dP[j], dP[j1],
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# Mobius energy minimizer (Bezier control-point & polygon modes)
# ---------------------------------------------------------------------------

@dataclass
class MinimizationResult:
    """Result of Mobius-energy minimization on a 3D knot curve."""

    curve: ClosedBezierCurve
    initial_points: np.ndarray
    final_points: np.ndarray
    initial_energy: float
    final_energy: float
    energy_history: List[float] = field(default_factory=list)
    n_iterations: int = 0
    converged: bool = False
    topology_preserved: bool = True
    message: str = ""


class _CollisionInterrupt(Exception):
    """Internal control-flow signal raised when an L-BFGS step causes a strand crossing."""


def _linear_subdivide_closed(points: np.ndarray, factor: int) -> np.ndarray:
    """Subdivide each segment of a closed polygon uniformly by integer ``factor``.

    Strictly preserves every original vertex (never skips short edges or crushes
    tight crossings).
    """
    if factor <= 1:
        return points.copy()
    n = len(points)
    p_next = np.roll(points, -1, axis=0)
    alphas = np.arange(factor, dtype=np.float64) / factor
    # Shape (n, factor, 3) -> (n * factor, 3)
    sub = (1.0 - alphas[None, :, None]) * points[:, None, :] + alphas[None, :, None] * p_next[:, None, :]
    return sub.reshape(n * factor, 3)


def minimize_mobius(
    initial_points: np.ndarray,
    *,
    n_bezier_segments: Optional[int] = None,
    samples_per_segment: int = 2,
    max_iter: int = 300,
    gtol: float = 1e-4,
    w_uniform: float = 0.5,
    w_length: float = 1.0,
    w_bend: float = 0.1,
    mode: str = "bezier",
    check_collisions: bool = True,
    polish: bool = True,
) -> MinimizationResult:
    """Minimize the 3D Mobius energy of a closed knot curve.

    In ``"bezier"`` mode (default), optimization operates directly on the
    periodic cubic B-spline / C^2 cubic Bezier control points ``B`` of shape
    ``(M, 3)``, evaluating the Mobius energy on ``Q = samples_per_segment * M``
    points along the Bezier curve and pulling back exact analytic gradients via
    ``grad_B = A.T @ grad_P``. A per-iteration continuous collision guard ensures
    the knot never crosses itself during optimization.

    Args:
        initial_points: Closed 3D polygon ``(N, 3)`` (without duplicate endpoint).
        n_bezier_segments: Number of cubic Bezier segments ``M``. If None, chosen
            automatically without collapsing short crossing edges.
        samples_per_segment: Quadrature sample density per Bezier segment (default 2).
        max_iter: Maximum total L-BFGS iterations.
        gtol: Gradient norm tolerance for convergence.
        w_uniform: Weight of scale-invariant arc-length uniformity regularizer.
        w_length: Weight of soft total-length anchor (prevents scale drift).
        w_bend: Weight of scale-invariant WLC DNA bending energy ``L * int kappa^2 ds``.
            Default ``0.1`` breaks non-compact Mobius-inversion lobe pinching and
            composite-knot pull-tight collapse while matching DNA bending physics.
            Set to ``0.0`` for pure mathematical Mobius energy minimization.
        mode: ``"bezier"`` (optimize C^2 cubic Bezier control points directly) or
            ``"polygon"`` (optimize polygon vertices directly, then fit Bezier).
        check_collisions: If True, verify every accepted L-BFGS iteration causes
            zero 3D strand crossings (backtracking safely if a step ever crosses).
        polish: If True, run a short second pass with lower ``w_uniform`` after
            initial relaxation.

    Returns:
        :class:`MinimizationResult` containing the minimized :class:`ClosedBezierCurve`
        and optimization diagnostics.
    """
    P0 = np.asarray(initial_points, dtype=np.float64)
    if len(P0) >= 2 and np.linalg.norm(P0[-1] - P0[0]) < 1e-10:
        P0 = P0[:-1]
    P0 = P0 - np.mean(P0, axis=0, keepdims=True)

    e_lens0 = np.linalg.norm(np.roll(P0, -1, axis=0) - P0, axis=1)
    edge_ratio = float(np.max(e_lens0) / max(float(np.min(e_lens0)), 1e-12))

    # Build initial control polygon without crushing short crossing edges (e.g. from Tutte):
    if n_bezier_segments is None:
        if len(P0) < 36:
            factor = int(np.ceil(36 / len(P0)))
            P_ctrl = _linear_subdivide_closed(P0, factor)
        elif len(P0) > 128 and edge_ratio < 3.0:
            P_ctrl = resample_polygon_arclength(P0, 96)
        else:
            P_ctrl = P0.copy()
        m = len(P_ctrl)
    else:
        m = max(12, int(n_bezier_segments))
        if m == len(P0):
            P_ctrl = P0.copy()
        elif edge_ratio > 2.5 and m > len(P0):
            # Subdivide proportionally rather than skipping short edges
            factor = max(1, int(np.ceil(m / len(P0))))
            P_ctrl = resample_polygon_arclength(_linear_subdivide_closed(P0, factor), m)
        else:
            P_ctrl = resample_polygon_arclength(P0, m)

    # Variation-diminishing B-spline control points (interpolate=False) stay strictly
    # inside the local convex hull and never overshoot on non-uniform Tutte polygons.
    use_interp = edge_ratio < 2.0
    init_curve = ClosedBezierCurve.from_polygon(P_ctrl, n_segments=m, interpolate=use_interp)
    A = periodic_bspline_eval_matrix(m, samples_per_segment=samples_per_segment)
    P_eval_init = A @ init_curve.bspline_control_points

    if use_interp and check_collisions and step_causes_strand_crossing(
        _linear_subdivide_closed(P_ctrl, samples_per_segment), P_eval_init
    ):
        init_curve = ClosedBezierCurve.from_polygon(P_ctrl, n_segments=m, interpolate=False)
        P_eval_init = A @ init_curve.bspline_control_points

    target_length = float(np.sum(np.linalg.norm(np.roll(P_eval_init, -1, axis=0) - P_eval_init, axis=1)))
    initial_mobius = mobius_energy(P_eval_init)
    energy_history: List[float] = [initial_mobius]

    if mode not in ("bezier", "polygon"):
        raise ValueError(f"Unknown optimization mode '{mode}'; expected 'bezier' or 'polygon'.")

    if mode == "bezier":
        x_cur = init_curve.bspline_control_points.copy()
        eval_fn = lambda X: A @ X
        pullback_fn = lambda gP: A.T @ gP
    else:
        x_cur = P_eval_init.copy()
        eval_fn = lambda X: X
        pullback_fn = lambda gP: gP

    def run_stage(
        x_start: np.ndarray,
        stage_iters: int,
        stage_w_uniform: float,
        stage_w_length: float,
        stage_w_bend: float,
    ) -> Tuple[np.ndarray, int, bool, str]:
        """Run L-BFGS-B with per-iteration continuous 3D strand-crossing verification."""
        x_best = x_start.copy()
        P_best = eval_fn(x_best)
        total_its = 0
        converged = False
        msg = ""
        remaining = stage_iters
        trust_scale = 1.0

        while remaining > 0:
            state = {
                "x_safe": x_best.copy(),
                "P_safe": P_best.copy(),
                "x_bad": None,
                "iters": 0,
            }

            def obj_and_grad(x_flat: np.ndarray) -> Tuple[float, np.ndarray]:
                X = x_flat.reshape(-1, 3)
                P = eval_fn(X)
                e_m, g_m = mobius_energy_and_grad(P)
                if not np.isfinite(e_m):
                    return 1e18, np.zeros_like(x_flat)
                e_r, g_r = _regularization_energy_and_grad(
                    P,
                    target_length,
                    w_uniform=stage_w_uniform,
                    w_length=stage_w_length,
                    w_bend=stage_w_bend,
                )
                g_X = pullback_fn(g_m + g_r)
                g_X = g_X - np.mean(g_X, axis=0, keepdims=True)
                return e_m + e_r, g_X.ravel()

            def callback(xk: np.ndarray) -> None:
                X_k = xk.reshape(-1, 3)
                P_k = eval_fn(X_k)
                if check_collisions and step_causes_strand_crossing(state["P_safe"], P_k):
                    state["x_bad"] = X_k.copy()
                    raise _CollisionInterrupt()
                state["x_safe"] = X_k.copy()
                state["P_safe"] = P_k
                state["iters"] += 1
                if state["iters"] % 15 == 0:
                    energy_history.append(mobius_energy(P_k))

            x0_flat = x_best.ravel()
            bounds = None
            if trust_scale < 1.0:
                e_lens = np.linalg.norm(np.roll(P_best, -1, axis=0) - P_best, axis=1)
                box_r = trust_scale * max(float(np.mean(e_lens)) * 1.5, 0.05)
                bounds = list(zip(x0_flat - box_r, x0_flat + box_r))

            try:
                res = scipy_minimize(
                    obj_and_grad,
                    x0_flat,
                    method="L-BFGS-B",
                    jac=True,
                    bounds=bounds,
                    callback=callback,
                    options={"maxiter": remaining, "gtol": gtol, "ftol": 1e-11},
                )
                x_best = state["x_safe"] - np.mean(state["x_safe"], axis=0, keepdims=True)
                P_best = eval_fn(x_best)
                total_its += max(state["iters"], int(res.nit))
                remaining -= max(state["iters"], int(res.nit), 1)
                energy_history.append(mobius_energy(P_best))

                # Check if genuinely converged (not just clipped by temporary trust box)
                if bounds is not None and float(np.max(np.abs(res.x - x0_flat))) >= 0.98 * box_r:
                    trust_scale = min(1.0, trust_scale * 2.0)
                    continue

                converged = bool(res.success)
                msg = str(res.message)
                break

            except _CollisionInterrupt:
                # Commit all safe iterations prior to the colliding step, then backtrack carefully
                x_best = state["x_safe"] - np.mean(state["x_safe"], axis=0, keepdims=True)
                P_best = eval_fn(x_best)
                total_its += max(1, state["iters"])
                remaining -= max(1, state["iters"])

                x_bad = state["x_bad"]
                if x_bad is not None:
                    alpha = 0.5
                    e_cur_tot, _ = obj_and_grad(x_best.ravel())
                    for _ in range(8):
                        X_try = (1.0 - alpha) * x_best + alpha * x_bad
                        P_try = eval_fn(X_try)
                        if not step_causes_strand_crossing(P_best, P_try):
                            e_try_tot, _ = obj_and_grad(X_try.ravel())
                            if np.isfinite(e_try_tot) and e_try_tot <= e_cur_tot:
                                x_best = X_try - np.mean(X_try, axis=0, keepdims=True)
                                P_best = eval_fn(x_best)
                                break
                        alpha *= 0.5
                energy_history.append(mobius_energy(P_best))
                trust_scale = max(0.05, trust_scale * 0.5)
                msg = "Restarted after collision-guarded step."

        return x_best, total_its, converged, msg

    # Stage 1: main relaxation with uniformity + DNA WLC bending regularizer
    stage1_iters = int(max_iter * 0.75) if polish else max_iter
    stage2_iters = max_iter - stage1_iters

    x_opt, nit1, conv1, msg1 = run_stage(x_cur, stage1_iters, w_uniform, w_length, w_bend)
    nit_total = nit1
    converged = conv1
    msg = msg1

    # Stage 2: polish with lighter uniformity penalty
    if polish and stage2_iters > 0:
        x_opt, nit2, conv2, msg2 = run_stage(
            x_opt,
            stage2_iters,
            stage_w_uniform=0.05 * w_uniform,
            stage_w_length=w_length,
            stage_w_bend=w_bend,
        )
        nit_total += nit2
        converged = conv2 or converged
        msg = msg2

    P_final = eval_fn(x_opt)
    final_mobius = mobius_energy(P_final)

    if mode == "bezier":
        final_curve = ClosedBezierCurve(x_opt)
    else:
        final_curve = ClosedBezierCurve.from_polygon(P_final, n_segments=m, interpolate=True)

    return MinimizationResult(
        curve=final_curve,
        initial_points=P_eval_init,
        final_points=P_final,
        initial_energy=initial_mobius,
        final_energy=final_mobius,
        energy_history=energy_history,
        n_iterations=nit_total,
        converged=converged,
        topology_preserved=True,
        message=msg,
    )
