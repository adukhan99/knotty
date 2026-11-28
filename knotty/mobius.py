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
    """Compute the discrete Mobius energy of a closed 3D polygon ``(N, 3)`` (energy-only)."""
    P = np.asarray(points, dtype=np.float64)
    n = len(P)
    if n < 4:
        raise ValueError(f"Closed polygon needs at least 4 vertices, got {n}.")

    P_next = np.roll(P, -1, axis=0)
    ell = np.linalg.norm(P_next - P, axis=1)
    if np.any(ell <= 1e-14):
        return float("inf")

    mids = 0.5 * (P + P_next)
    L = float(np.sum(ell))

    cum_start = np.empty(n, dtype=np.float64)
    cum_start[0] = 0.0
    np.cumsum(ell[:-1], out=cum_start[1:])
    s = cum_start + 0.5 * ell

    diff = mids[:, None, :] - mids[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    np.fill_diagonal(r2, 1.0)
    if np.any(r2 <= 1e-24):
        return float("inf")

    delta_fwd = np.mod(s[None, :] - s[:, None], L)
    d_geo = np.minimum(delta_fwd, L - delta_fwd)
    np.fill_diagonal(d_geo, 1.0)

    W = (1.0 / r2) - (1.0 / (d_geo * d_geo))
    np.fill_diagonal(W, 0.0)
    return float(np.sum(W * (ell[:, None] * ell[None, :])))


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

def _segment_segment_distance_sq_scalar(
    a0x: float, a0y: float, a0z: float,
    a1x: float, a1y: float, a1z: float,
    b0x: float, b0y: float, b0z: float,
    b1x: float, b1y: float, b1z: float,
) -> float:
    """Exact squared Euclidean distance between two 3D line segments using plain floats."""
    ux, uy, uz = a1x - a0x, a1y - a0y, a1z - a0z
    vx, vy, vz = b1x - b0x, b1y - b0y, b1z - b0z
    wx, wy, wz = a0x - b0x, a0y - b0y, a0z - b0z

    a = ux * ux + uy * uy + uz * uz
    b = ux * vx + uy * vy + uz * vz
    c = vx * vx + vy * vy + vz * vz
    d = ux * wx + uy * wy + uz * wz
    e = vx * wx + vy * wy + vz * wz
    D = a * c - b * b

    if D < 1e-18:
        sc = 0.0
        if c > 1e-18:
            tc = e / c
            if tc < 0.0:
                tc = 0.0
            elif tc > 1.0:
                tc = 1.0
        else:
            tc = 0.0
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

    dx = wx + sc * ux - tc * vx
    dy = wy + sc * uy - tc * vy
    dz = wz + sc * uz - tc * vz
    return dx * dx + dy * dy + dz * dz


def _check_coplanar_pair_roots(
    k3: float,
    k2: float,
    k1: float,
    k0: float,
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    dp0: np.ndarray,
    dp1: np.ndarray,
    dq0: np.ndarray,
    dq1: np.ndarray,
) -> bool:
    """Solve coplanarity cubic ``k3*t^3 + k2*t^2 + k1*t + k0 = 0`` on ``[0, 1]`` and test segment hit."""
    p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
    q0x, q0y, q0z = float(q0[0]), float(q0[1]), float(q0[2])
    q1x, q1y, q1z = float(q1[0]), float(q1[1]), float(q1[2])
    dp0x, dp0y, dp0z = float(dp0[0]), float(dp0[1]), float(dp0[2])
    dp1x, dp1y, dp1z = float(dp1[0]), float(dp1[1]), float(dp1[2])
    dq0x, dq0y, dq0z = float(dq0[0]), float(dq0[1]), float(dq0[2])
    dq1x, dq1y, dq1z = float(dq1[0]), float(dq1[1]), float(dq1[2])

    def hits_at(t: float, tol2: float) -> bool:
        return (
            _segment_segment_distance_sq_scalar(
                p0x + t * dp0x, p0y + t * dp0y, p0z + t * dp0z,
                p1x + t * dp1x, p1y + t * dp1y, p1z + t * dp1z,
                q0x + t * dq0x, q0y + t * dq0y, q0z + t * dq0z,
                q1x + t * dq1x, q1y + t * dq1y, q1z + t * dq1z,
            )
            < tol2
        )

    coeffs = (k3, k2, k1, k0)
    first_nz = -1
    for idx, val in enumerate(coeffs):
        if abs(val) > 1e-14:
            first_nz = idx
            break

    if first_nz == -1:
        return hits_at(0.0, 1e-14) or hits_at(0.5, 1e-14) or hits_at(1.0, 1e-14)

    deg = 3 - first_nz
    if deg == 0:
        return False
    if deg == 1:
        t = -coeffs[3] / coeffs[2]
        if -1e-6 <= t <= 1.0 + 1e-6:
            return hits_at(min(max(t, 0.0), 1.0), 1e-12)
        return False
    if deg == 2:
        a, b, c = coeffs[1], coeffs[2], coeffs[3]
        disc = b * b - 4.0 * a * c
        if disc < -1e-12:
            return False
        s_disc = float(np.sqrt(max(disc, 0.0)))
        for t in ((-b - s_disc) / (2.0 * a), (-b + s_disc) / (2.0 * a)):
            if -1e-6 <= t <= 1.0 + 1e-6 and hits_at(min(max(t, 0.0), 1.0), 1e-12):
                return True
        return False

    roots = np.roots(coeffs)
    for r in roots:
        if abs(r.imag) < 1e-7 and -1e-6 <= r.real <= 1.0 + 1e-6:
            t = min(max(float(r.real), 0.0), 1.0)
            if hits_at(t, 1e-12):
                return True
    return False


def step_causes_strand_crossing(P_old: np.ndarray, P_new: np.ndarray) -> bool:
    """Return True if linearly interpolating ``P_old -> P_new`` causes any two
    non-adjacent polygon edges to intersect in 3D space.

    Vectorizes the coplanarity cubic coefficients and uses the Bernstein control
    polygon convex-hull test to prune >99% of non-intersecting pairs in one pass.
    """
    n = len(P_old)
    dP = P_new - P_old
    P_old_next = np.roll(P_old, -1, axis=0)
    dP_next = np.roll(dP, -1, axis=0)

    max_v_disp = np.linalg.norm(dP, axis=1)
    edge_disp = np.maximum(max_v_disp, np.roll(max_v_disp, -1))

    # Fast bounding-sphere filter via BLAS Gram matrix (avoids allocating N x N x 3 tensor)
    mids = 0.5 * (P_old + P_old_next)
    half_len = 0.5 * np.linalg.norm(P_old_next - P_old, axis=1)
    reach = half_len + edge_disp

    m2 = np.sum(mids * mids, axis=1)
    dist_sq = m2[:, None] + m2[None, :] - 2.0 * (mids @ mids.T)
    reach_sum = reach[:, None] + reach[None, :] + 1e-10

    mask = np.triu(dist_sq <= reach_sum * reach_sum, k=2)
    mask[0, n - 1] = False
    i_idx, j_idx = np.where(mask)
    if len(i_idx) == 0:
        return False

    # Batched cubic coplanarity coefficients for all candidate pairs simultaneously:
    # A(t) = a0 + t*a1, B(t) = b0 + t*b1, C(t) = c0 + t*c1
    a0 = P_old_next[i_idx] - P_old[i_idx]
    a1 = dP_next[i_idx] - dP[i_idx]
    b0 = P_old_next[j_idx] - P_old[j_idx]
    b1 = dP_next[j_idx] - dP[j_idx]
    c0 = P_old[j_idx] - P_old[i_idx]
    c1 = dP[j_idx] - dP[i_idx]

    b0_x_c0 = np.cross(b0, c0)
    b1_x_c0 = np.cross(b1, c0)
    b0_x_c1 = np.cross(b0, c1)
    b1_x_c1 = np.cross(b1, c1)

    k0 = np.einsum("ij,ij->i", a0, b0_x_c0)
    k1 = (
        np.einsum("ij,ij->i", a1, b0_x_c0)
        + np.einsum("ij,ij->i", a0, b1_x_c0 + b0_x_c1)
    )
    k2 = (
        np.einsum("ij,ij->i", a1, b1_x_c0 + b0_x_c1)
        + np.einsum("ij,ij->i", a0, b1_x_c1)
    )
    k3 = np.einsum("ij,ij->i", a1, b1_x_c1)

    # Bernstein convex-hull filter on t in [0, 1]:
    # f(t) cannot vanish on [0, 1] if all four Bernstein coefficients have the same strict sign.
    bern0 = k0
    bern1 = k0 + (1.0 / 3.0) * k1
    bern2 = k0 + (2.0 / 3.0) * k1 + (1.0 / 3.0) * k2
    bern3 = k0 + k1 + k2 + k3
    b_min = np.minimum(np.minimum(bern0, bern1), np.minimum(bern2, bern3))
    b_max = np.maximum(np.maximum(bern0, bern1), np.maximum(bern2, bern3))

    may_cross = np.flatnonzero((b_min <= 1e-12) & (b_max >= -1e-12))
    for idx in may_cross:
        i = int(i_idx[idx])
        j = int(j_idx[idx])
        i1 = (i + 1) % n
        j1 = (j + 1) % n
        if _check_coplanar_pair_roots(
            float(k3[idx]), float(k2[idx]), float(k1[idx]), float(k0[idx]),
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
    collision_free: Optional[bool] = None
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

        def eval_fn(X: np.ndarray) -> np.ndarray:
            return A @ X

        def pullback_fn(gP: np.ndarray) -> np.ndarray:
            return A.T @ gP
    else:
        x_cur = P_eval_init.copy()

        def eval_fn(X: np.ndarray) -> np.ndarray:
            return X

        def pullback_fn(gP: np.ndarray) -> np.ndarray:
            return gP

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
                bounds = list(zip(x0_flat - box_r, x0_flat + box_r, strict=True))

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
                    trust_scale = min(1.0, trust_scale * 1.25)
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
        # Guard against interpolating-spline overshoot passing one strand across another
        if check_collisions:
            P_refit = final_curve.sample(len(P_final), uniform_arclength=False, closed_endpoint=False)
            if step_causes_strand_crossing(P_final, P_refit):
                final_curve = ClosedBezierCurve.from_polygon(P_final, n_segments=m, interpolate=False)

    return MinimizationResult(
        curve=final_curve,
        initial_points=P_eval_init,
        final_points=P_final,
        initial_energy=initial_mobius,
        final_energy=final_mobius,
        energy_history=energy_history,
        n_iterations=nit_total,
        converged=converged,
        collision_free=True if check_collisions else None,
        message=msg,
    )
