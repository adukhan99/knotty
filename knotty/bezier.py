"""Closed C^2 piecewise cubic Bezier curve representation for 3D knots.

A closed uniform periodic cubic B-spline with ``M`` control points ``B`` of shape
``(M, 3)`` defines an exact C^2-continuous closed piecewise cubic Bezier curve
consisting of ``M`` cubic Bezier segments ``(M, 4, 3)``.

This representation is ideal for knot energy optimization and MDNA export:
- Every optimization iterate is strictly C^2-smooth with zero continuity constraints.
- Evaluation at ``Q = s * M`` quadrature points is a constant linear map ``P = A @ B``,
  so gradients pull back via ``grad_B = A.T @ grad_P``.
- Export to MDNA is simply arc-length-uniform sampling with exact endpoint closure
  ``pts[-1] == pts[0]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import solve_circulant


def periodic_bspline_eval_matrix(n_ctrl: int, samples_per_segment: int = 2) -> np.ndarray:
    """Build the ``(Q, M)`` evaluation matrix mapping periodic cubic B-spline control points
    to ``Q = n_ctrl * samples_per_segment`` uniformly spaced parameter points along the loop.
    """
    m = int(n_ctrl)
    s = int(samples_per_segment)
    if m < 4:
        raise ValueError(f"Periodic cubic Bezier/B-spline requires at least 4 control points, got {m}.")
    if s < 1:
        raise ValueError("samples_per_segment must be >= 1.")

    u = np.arange(s, dtype=np.float64) / s
    # Uniform cubic B-spline basis functions on [0, 1] for control points (k-1, k, k+1, k+2)
    b0 = ((1.0 - u) ** 3) / 6.0
    b1 = (3.0 * u**3 - 6.0 * u**2 + 4.0) / 6.0
    b2 = (-3.0 * u**3 + 3.0 * u**2 + 3.0 * u + 1.0) / 6.0
    b3 = (u**3) / 6.0

    q = m * s
    A = np.zeros((q, m), dtype=np.float64)
    for seg in range(m):
        idx0 = (seg - 1) % m
        idx1 = seg
        idx2 = (seg + 1) % m
        idx3 = (seg + 2) % m
        rows = slice(seg * s, (seg + 1) * s)
        A[rows, idx0] += b0
        A[rows, idx1] += b1
        A[rows, idx2] += b2
        A[rows, idx3] += b3
    return A


def bspline_to_bezier_segments(bspline_ctrl: np.ndarray) -> np.ndarray:
    """Convert periodic cubic B-spline control points ``(M, 3)`` into explicit
    C^2 cubic Bezier segments of shape ``(M, 4, 3)``.

    Segment ``k`` has control points ``(P0, P1, P2, P3)`` with ``P3 == next P0``.
    """
    B = np.asarray(bspline_ctrl, dtype=np.float64)
    if B.ndim != 2 or B.shape[1] != 3 or len(B) < 4:
        raise ValueError(f"Expected control points of shape (M>=4, 3), got {B.shape}.")

    Bm1 = np.roll(B, 1, axis=0)
    Bp1 = np.roll(B, -1, axis=0)
    Bp2 = np.roll(B, -2, axis=0)

    P0 = (Bm1 + 4.0 * B + Bp1) / 6.0
    P1 = (4.0 * B + 2.0 * Bp1) / 6.0
    P2 = (2.0 * B + 4.0 * Bp1) / 6.0
    P3 = (B + 4.0 * Bp1 + Bp2) / 6.0
    return np.stack([P0, P1, P2, P3], axis=1)


def interpolate_periodic_bspline(points: np.ndarray) -> np.ndarray:
    """Solve for periodic cubic B-spline control points ``B`` that interpolate closed polygon ``points``.

    Solves the circulant tridiagonal system ``(1/6) B_{k-1} + (2/3) B_k + (1/6) B_{k+1} = X_k``.
    """
    X = np.asarray(points, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 4:
        raise ValueError(f"Expected closed polygon of shape (M>=4, 3), got {X.shape}.")
    m = len(X)
    c = np.zeros(m, dtype=np.float64)
    c[0] = 4.0 / 6.0
    c[1] = 1.0 / 6.0
    c[-1] = 1.0 / 6.0
    B = np.column_stack([solve_circulant(c, X[:, dim]) for dim in range(3)])
    return B


def resample_polygon_arclength(points: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a closed 3D polygon ``(N, 3)`` (without duplicate endpoint) at ``n_points``
    uniform arc-length intervals.
    """
    P = np.asarray(points, dtype=np.float64)
    closed = np.vstack([P, P[0:1]])
    seg_lens = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total <= 1e-12:
        raise ValueError("Cannot resample degenerate zero-length curve.")
    target_s = np.linspace(0.0, total, n_points, endpoint=False)
    out = np.column_stack([np.interp(target_s, cum, closed[:, d]) for d in range(3)])
    return out


@dataclass
class ClosedBezierCurve:
    """Closed C^2 piecewise cubic Bezier curve in 3D space.

    Stores periodic cubic B-spline control points ``bspline_control_points`` of
    shape ``(M, 3)`` and exposes explicit cubic Bezier segments ``(M, 4, 3)``.
    """

    bspline_control_points: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.bspline_control_points, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 4:
            raise ValueError(f"bspline_control_points must have shape (M>=4, 3), got {arr.shape}.")
        self.bspline_control_points = arr.copy()

    @classmethod
    def from_polygon(
        cls,
        points: np.ndarray,
        n_segments: Optional[int] = None,
        interpolate: bool = False,
    ) -> "ClosedBezierCurve":
        """Construct a ClosedBezierCurve from a closed 3D polygon ``(N, 3)``.

        Args:
            points: Closed 3D polygon vertices (without duplicate closing endpoint;
                if ``points[-1] == points[0]``, the duplicate is stripped automatically).
            n_segments: Number of cubic Bezier segments. If None, uses ``len(points)``.
            interpolate: If True, solve the circulant interpolation system so the
                Bezier anchors pass exactly through the resampled polygon vertices.
                If False (default for noisy/piecewise-linear input), use the resampled
                points directly as B-spline control points (variation-diminishing
                smoothing — never overshoots!).
        """
        P = np.asarray(points, dtype=np.float64)
        if len(P) >= 2 and np.linalg.norm(P[-1] - P[0]) < 1e-10:
            P = P[:-1]
        if n_segments is not None and n_segments != len(P):
            P = resample_polygon_arclength(P, n_segments)
        if interpolate:
            ctrl = interpolate_periodic_bspline(P)
        else:
            ctrl = P
        return cls(ctrl)

    @property
    def n_segments(self) -> int:
        return int(len(self.bspline_control_points))

    @property
    def segments(self) -> np.ndarray:
        """Explicit cubic Bezier control points of shape ``(M, 4, 3)``."""
        return bspline_to_bezier_segments(self.bspline_control_points)

    def evaluate(self, u: np.ndarray) -> np.ndarray:
        """Evaluate the curve at parameter values ``u in [0, 1)`` (periodic modulo 1)."""
        u_arr = np.mod(np.asarray(u, dtype=np.float64), 1.0)
        m = self.n_segments
        scaled = u_arr * m
        seg_idx = np.floor(scaled).astype(int) % m
        t = scaled - np.floor(scaled)

        segs = self.segments
        P0 = segs[seg_idx, 0]
        P1 = segs[seg_idx, 1]
        P2 = segs[seg_idx, 2]
        P3 = segs[seg_idx, 3]

        om = 1.0 - t
        b0 = (om**3)[:, None]
        b1 = (3.0 * om**2 * t)[:, None]
        b2 = (3.0 * om * t**2)[:, None]
        b3 = (t**3)[:, None]
        return b0 * P0 + b1 * P1 + b2 * P2 + b3 * P3

    def derivative(self, u: np.ndarray, order: int = 1) -> np.ndarray:
        """Evaluate first or second derivative with respect to ``u in [0, 1)``."""
        if order not in (1, 2):
            raise ValueError("Only derivative orders 1 and 2 are supported.")
        u_arr = np.mod(np.asarray(u, dtype=np.float64), 1.0)
        m = self.n_segments
        scaled = u_arr * m
        seg_idx = np.floor(scaled).astype(int) % m
        t = scaled - np.floor(scaled)

        segs = self.segments
        P0 = segs[seg_idx, 0]
        P1 = segs[seg_idx, 1]
        P2 = segs[seg_idx, 2]
        P3 = segs[seg_idx, 3]

        om = 1.0 - t
        if order == 1:
            d1 = (
                3.0 * (om**2)[:, None] * (P1 - P0)
                + 6.0 * (om * t)[:, None] * (P2 - P1)
                + 3.0 * (t**2)[:, None] * (P3 - P2)
            )
            return d1 * m
        else:
            d2 = (
                6.0 * om[:, None] * (P2 - 2.0 * P1 + P0)
                + 6.0 * t[:, None] * (P3 - 2.0 * P2 + P1)
            )
            return d2 * (m**2)

    def curvature(self, u: np.ndarray) -> np.ndarray:
        """Compute pointwise curvature ``kappa(u) = ||r' x r''|| / ||r'||^3``."""
        d1 = self.derivative(u, order=1)
        d2 = self.derivative(u, order=2)
        cross_norm = np.linalg.norm(np.cross(d1, d2), axis=1)
        speed = np.linalg.norm(d1, axis=1)
        return cross_norm / np.maximum(speed**3, 1e-18)

    def arc_length(self, n_samples: int = 2048) -> float:
        """Estimate total arc length of the closed curve."""
        u = np.linspace(0.0, 1.0, n_samples, endpoint=False)
        pts = self.evaluate(u)
        diffs = np.roll(pts, -1, axis=0) - pts
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    def sample(
        self,
        n_points: int = 200,
        uniform_arclength: bool = True,
        closed_endpoint: bool = False,
    ) -> np.ndarray:
        """Sample ``n_points`` points along the closed curve.

        Args:
            n_points: Number of sample points. When ``closed_endpoint=True``,
                the returned array has shape ``(n_points, 3)`` with
                ``pts[-1] == pts[0]`` (matching ``mdna.Shapes.circle`` / ``trefoil``).
            uniform_arclength: If True, distribute points at uniform arc-length spacing.
            closed_endpoint: If True, append the start point at the end so
                ``pts[-1] == pts[0]`` (required by ``mdna.SplineFrames`` for smooth closure).
        """
        n_unique = n_points - 1 if closed_endpoint else n_points
        if n_unique < 4:
            raise ValueError(f"Need at least 4 unique sample points, got {n_unique}.")

        if not uniform_arclength:
            u = np.linspace(0.0, 1.0, n_unique, endpoint=False)
            pts = self.evaluate(u)
        else:
            n_fine = max(2048, 16 * n_unique)
            u_fine = np.linspace(0.0, 1.0, n_fine + 1)
            pts_fine = self.evaluate(u_fine[:-1])
            pts_fine_closed = np.vstack([pts_fine, pts_fine[0:1]])
            seg_lens = np.linalg.norm(np.diff(pts_fine_closed, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
            total = float(cum[-1])
            target_s = np.linspace(0.0, total, n_unique, endpoint=False)
            u_uniform = np.interp(target_s, cum, u_fine)
            pts = self.evaluate(u_uniform)

        if closed_endpoint:
            pts = np.vstack([pts, pts[0:1]])
        return pts

    def scaled(self, factor: float) -> "ClosedBezierCurve":
        """Return a uniformly scaled copy of this curve (centered around its centroid)."""
        center = np.mean(self.bspline_control_points, axis=0, keepdims=True)
        return ClosedBezierCurve((self.bspline_control_points - center) * float(factor))

    def scaled_to_length(self, target_length: float) -> "ClosedBezierCurve":
        """Return a centered copy scaled to exact total arc length ``target_length``."""
        cur_len = self.arc_length()
        if cur_len <= 1e-12:
            raise ValueError("Cannot scale degenerate zero-length curve.")
        return self.scaled(target_length / cur_len)

    def to_mdna_control_points(
        self,
        n_points: int = 200,
        target_length_nm: Optional[float] = None,
        n_bp: Optional[int] = None,
        rise_nm: float = 0.34,
    ) -> np.ndarray:
        """Export closed, arc-length-uniform control points ``(n_points, 3)`` for ``mdna.make``.

        Sets ``pts[-1] == pts[0]`` so ``mdna.SplineFrames`` forms a smooth closed loop
        with uniform base-pair spacing.
        """
        curve = self
        if target_length_nm is not None:
            curve = self.scaled_to_length(target_length_nm)
        elif n_bp is not None:
            curve = self.scaled_to_length(float(n_bp) * rise_nm)
        return curve.sample(n_points=n_points, uniform_arclength=True, closed_endpoint=True)
