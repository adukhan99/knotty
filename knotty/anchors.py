"""Positional anchors: force a knotted DNA axis through fixed 3D points.

Möbius pre-minimization is scale- and position-free, so by default knotty
returns a centred curve. When the DNA has to meet something at a known place
(e.g. a protein binding site at ``(3, 14, 3)`` nm), pass one or more
:class:`Anchor` objects. The curve is then placed in **absolute nanometre
coordinates** at its physical length ``n_bp * rise_nm`` so that:

- a *free* anchor ``Anchor((x, y, z))`` lies on the DNA helical axis at
  whichever base pair fits best, and
- an *indexed* anchor ``Anchor((x, y, z), bp=k)`` puts base pair ``k``
  (0-based, the ``k``-th letter of ``sequence``) exactly on that point.

Fitting runs in two stages:

1. **Rigid placement.** Closed-form Kabsch/ICP over proper rotations,
   translations, and the cyclic choice of which base pair is bp 0. Mirror
   images are never used, so chirality is preserved. If this already
   meets every anchor within ``tol_nm``, the knot shape is unchanged.
2. **Constrained deformation** (only if needed). L-BFGS on Möbius energy +
   WLC bending + arc-length uniformity, plus a quadratic anchor penalty and
   the total length held exactly (so base-pair spacing stays at the rise).
   The anchor weight is ramped up across passes. Every accepted step goes through the continuous strand-crossing
   guard, so the knot type cannot change.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from .bezier import ClosedBezierCurve, periodic_bspline_eval_matrix
from .invariants import min_nonlocal_distance
from .mobius import (
    _regularization_energy_and_grad,
    mobius_energy_and_grad,
    step_causes_strand_crossing,
)

DNA_RISE_NM = 0.34


@dataclass(frozen=True)
class Anchor:
    """A fixed 3D point (in nm) that the DNA helical axis must pass through.

    Args:
        position: ``(x, y, z)`` in nanometres, in the same frame as the
            ``mdna`` structure (note that PDB files written by mdna/mdtraj are
            in Ångström, so divide PDB coordinates by 10).
        bp: Optional 0-based base-pair index that must sit on ``position``.
            If ``None``, the fitter picks whichever base pair fits best and
            reports it in :attr:`AnchorFit.bp_indices`.
    """

    position: Tuple[float, float, float]
    bp: Optional[int] = None

    def __post_init__(self) -> None:
        pos = np.asarray(self.position, dtype=np.float64).reshape(-1)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError(f"Anchor position must be a finite (x, y, z) triple, got {self.position!r}.")
        object.__setattr__(self, "position", tuple(float(v) for v in pos))
        if self.bp is not None:
            if int(self.bp) != self.bp or self.bp < 0:
                raise ValueError(f"Anchor bp must be a non-negative integer, got {self.bp!r}.")
            object.__setattr__(self, "bp", int(self.bp))


AnchorLike = Union[Anchor, Sequence[float]]


def as_anchors(anchors: Union[AnchorLike, Iterable[AnchorLike]]) -> List[Anchor]:
    """Normalise a single anchor, a bare ``(x, y, z)``, or a list of either into ``List[Anchor]``."""
    if isinstance(anchors, Anchor):
        return [anchors]
    arr = None
    try:
        arr = np.asarray(anchors, dtype=np.float64)
    except (TypeError, ValueError):
        pass
    if arr is not None and arr.shape == (3,):
        return [Anchor(tuple(arr))]
    out = [a if isinstance(a, Anchor) else Anchor(tuple(a)) for a in anchors]
    if not out:
        raise ValueError("At least one anchor is required.")
    return out


@dataclass
class AnchorFit:
    """Result of fitting a knot curve through fixed anchors.

    Attributes:
        curve: Fitted curve in absolute nm coordinates, length ``n_bp * rise_nm``,
            parametrised so base pair 0 sits at ``u = 0``.
        n_bp: Base-pair count the fit was made for.
        anchors: The anchors, in input order.
        bp_indices: Base pair on each anchor (assigned by the fitter for free anchors).
        residuals_nm: Distance from each anchor to its base pair's axis position.
        clearance_nm: Gonzalez–Maddocks tube diameter of the fitted curve (nm).
        deformed: False if a rigid placement alone met every anchor.
    """

    curve: ClosedBezierCurve
    n_bp: int
    anchors: List[Anchor]
    bp_indices: np.ndarray
    residuals_nm: np.ndarray
    clearance_nm: float
    deformed: bool
    rise_nm: float = DNA_RISE_NM

    @property
    def max_residual_nm(self) -> float:
        return float(np.max(self.residuals_nm)) if len(self.residuals_nm) else 0.0

    @property
    def positions(self) -> np.ndarray:
        return np.array([a.position for a in self.anchors], dtype=np.float64)


# ---------------------------------------------------------------------------
# Curve helpers
# ---------------------------------------------------------------------------

def bspline_basis_rows(n_ctrl: int, u: np.ndarray) -> np.ndarray:
    """Rows ``W`` of shape ``(K, M)`` with ``curve.evaluate(u) == W @ bspline_control_points``."""
    m = int(n_ctrl)
    u_arr = np.mod(np.asarray(u, dtype=np.float64).reshape(-1), 1.0)
    scaled = u_arr * m
    seg = np.floor(scaled).astype(int) % m
    t = scaled - np.floor(scaled)
    basis = np.stack(
        [
            ((1.0 - t) ** 3) / 6.0,
            (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0,
            (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0,
            (t**3) / 6.0,
        ],
        axis=1,
    )
    W = np.zeros((len(u_arr), m), dtype=np.float64)
    rows = np.arange(len(u_arr))
    for off in range(4):
        np.add.at(W, (rows, (seg - 1 + off) % m), basis[:, off])
    return W


def _arclength_table(curve: ClosedBezierCurve, n_fine: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
    u_fine = np.linspace(0.0, 1.0, n_fine + 1)
    pts = curve.evaluate(u_fine[:-1])
    closed = np.vstack([pts, pts[0:1]])
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    return u_fine, cum


def u_at_arc_fraction(curve: ClosedBezierCurve, fractions: np.ndarray) -> np.ndarray:
    """Curve parameters ``u`` at the given arc-length fractions (measured from ``u = 0``)."""
    u_fine, cum = _arclength_table(curve)
    f = np.mod(np.asarray(fractions, dtype=np.float64), 1.0)
    return np.interp(f * cum[-1], cum, u_fine)


def base_pair_positions(curve: ClosedBezierCurve, n_bp: int, bp: Optional[np.ndarray] = None) -> np.ndarray:
    """Axis positions of base pairs ``bp`` (default: all) on a curve where bp 0 is at ``u = 0``."""
    idx = np.arange(n_bp) if bp is None else np.asarray(bp)
    return curve.evaluate(u_at_arc_fraction(curve, idx / float(n_bp)))


# ---------------------------------------------------------------------------
# Stage 1: rigid placement (Kabsch / ICP over rotations, translations, phase)
# ---------------------------------------------------------------------------

def _kabsch(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Best proper rotation ``R`` and translation ``t`` with ``R @ src_i + t ≈ dst_i``.

    ``src`` and ``dst`` may carry a leading batch axis: shapes ``(..., K, 3)``.
    """
    cs = src.mean(axis=-2, keepdims=True)
    cd = dst.mean(axis=-2, keepdims=True)
    H = np.swapaxes(src - cs, -1, -2) @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))
    d = np.where(d == 0, 1.0, d)
    D = np.zeros(H.shape, dtype=np.float64)
    D[..., 0, 0] = 1.0
    D[..., 1, 1] = 1.0
    D[..., 2, 2] = d
    R = np.swapaxes(Vt, -1, -2) @ D @ np.swapaxes(U, -1, -2)
    t = cd[..., 0, :] - np.einsum("...ij,...j->...i", R, cs[..., 0, :])
    return R, t


def _random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    """Identity plus ``n - 1`` uniformly random proper rotations (via unit quaternions)."""
    q = rng.normal(size=(max(n - 1, 0), 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=1,
    )
    return np.concatenate([np.eye(3)[None], R], axis=0)


def _cyclic_bp_distance(i: np.ndarray, j: int, n_bp: int) -> np.ndarray:
    d = np.abs(np.asarray(i) - j) % n_bp
    return np.minimum(d, n_bp - d)


def _assign_free(
    Q_world: np.ndarray,
    targets: np.ndarray,
    free_idx: List[int],
    fixed: dict,
    n_bp: int,
    rise_nm: float,
) -> dict:
    """Greedily pick a base pair for each free anchor, keeping assignments arc-feasible."""
    assigned = dict(fixed)
    d2 = {k: np.sum((Q_world - targets[k]) ** 2, axis=1) for k in free_idx}
    for k in sorted(free_idx, key=lambda k: float(np.min(d2[k]))):
        cost = d2[k].copy()
        for k2, b2 in assigned.items():
            need = int(math.ceil(np.linalg.norm(targets[k] - targets[k2]) / rise_nm)) + 1
            cost[_cyclic_bp_distance(np.arange(n_bp), b2, n_bp) < need] = np.inf
        if not np.isfinite(cost).any():
            cost = d2[k]
        assigned[k] = int(np.argmin(cost))
    return assigned


def _rigid_fit(
    Q: np.ndarray,
    anchors: List[Anchor],
    n_bp: int,
    rise_nm: float,
    n_rotations: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray, float]:
    """Return ``(R, t, phase, bp_indices, rms)`` for the best rigid placement.

    ``Q`` holds the ``n_bp`` base-pair positions of the centred curve. Base pair
    ``b`` of the placed curve is ``R @ Q[(b + phase) % n_bp] + t``.
    """
    targets = np.array([a.position for a in anchors], dtype=np.float64)
    K = len(anchors)
    idx_bp = [k for k, a in enumerate(anchors) if a.bp is not None]
    idx_free = [k for k, a in enumerate(anchors) if a.bp is None]
    bp_arr = np.array([anchors[k].bp for k in idx_bp], dtype=int)
    rng = np.random.default_rng(seed)

    # Indexed anchors only: Kabsch over every phase at once is exact and global.
    if not idx_free:
        phases = np.arange(n_bp)
        src = Q[(bp_arr[None, :] + phases[:, None]) % n_bp]           # (n_bp, Kb, 3)
        dst = np.broadcast_to(targets[idx_bp], src.shape)
        if len(idx_bp) == 1:
            R = np.broadcast_to(np.eye(3), (n_bp, 3, 3)).copy()
            t = dst[:, 0, :] - src[:, 0, :]
        else:
            R, t = _kabsch(src, dst)
        fitted = np.einsum("pij,pkj->pki", R, src) + t[:, None, :]
        err = np.sum((fitted - dst) ** 2, axis=(1, 2))
        p = int(np.argmin(err))
        return R[p], t[p], p, bp_arr.copy(), float(np.sqrt(err[p] / K))

    # Free anchors present: multi-start ICP over rotations (and phases if indexed anchors exist).
    rotations = _random_rotations(n_rotations, rng)
    if len(idx_bp) >= 2:
        src = Q[(bp_arr[None, :] + np.arange(n_bp)[:, None]) % n_bp]
        Rk, tk = _kabsch(src, np.broadcast_to(targets[idx_bp], src.shape))
        fitted = np.einsum("pij,pkj->pki", Rk, src) + tk[:, None, :]
        err = np.sum((fitted - targets[idx_bp]) ** 2, axis=(1, 2))
        best_ph = np.argsort(err)[: min(12, n_bp)]
        starts = [(Rk[p], int(p)) for p in best_ph]
    elif len(idx_bp) == 1:
        phases = np.linspace(0, n_bp, 16, endpoint=False).astype(int)
        starts = [(R, int(p)) for R in rotations for p in phases]
    else:
        starts = [(R, 0) for R in rotations]

    best = None
    for R, phase in starts:
        Qp = np.roll(Q, -phase, axis=0)                                  # Qp[b] = Q[(b + phase) % n]
        if idx_bp:
            t = np.mean(targets[idx_bp] - Qp[bp_arr] @ R.T, axis=0)
        else:
            t = targets[idx_free[0]] - np.mean(Q @ R.T, axis=0)
        assign = {}
        for _ in range(30):
            Qw = Qp @ R.T + t
            assign = _assign_free(Qw, targets, idx_free, {k: anchors[k].bp for k in idx_bp}, n_bp, rise_nm)
            order = sorted(assign)
            src = Qp[[assign[k] for k in order]]
            dst = targets[order]
            if K == 1:
                R_new, t_new = R, dst[0] - R @ src[0]
            else:
                R_new, t_new = _kabsch(src, dst)
            moved = float(np.max(np.abs(R_new - R))) + float(np.max(np.abs(t_new - t)))
            R, t = R_new, t_new
            if moved < 1e-9:
                break
        order = sorted(assign)
        res = (Qp[[assign[k] for k in order]] @ R.T + t) - targets[order]
        rms = float(np.sqrt(np.sum(res * res) / K))
        if best is None or rms < best[4]:
            best = (R, t, phase, np.array([assign[k] for k in range(K)], dtype=int), rms)
    return best


# ---------------------------------------------------------------------------
# Stage 2: collision-guarded constrained deformation
# ---------------------------------------------------------------------------

class _Collision(Exception):
    pass


def _arc_points(P: np.ndarray, fractions: np.ndarray):
    """Points at arc-length ``fractions`` along closed polygon ``P`` (from ``P[0]``) plus a VJP.

    ``point_k = P_i + tau_k * e_hat_i`` with ``tau_k = f_k * L - cum_i``. The returned
    ``vjp(V)`` maps ``dE/dpoint`` of shape ``(K, 3)`` to ``dE/dP`` of shape ``(N, 3)``,
    including how the arc-length position itself moves as ``P`` deforms.
    """
    n = len(P)
    e = np.roll(P, -1, axis=0) - P
    ell = np.linalg.norm(e, axis=1)
    e_hat = e / np.maximum(ell, 1e-15)[:, None]
    cum = np.concatenate([[0.0], np.cumsum(ell)])
    L = float(cum[-1])
    s = np.mod(fractions, 1.0) * L
    seg = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, n - 1)
    tau = s - cum[seg]
    pts = P[seg] + tau[:, None] * e_hat[seg]

    def vjp(V: np.ndarray) -> np.ndarray:
        g_e = np.zeros_like(P)
        g_P = np.zeros_like(P)
        idx = np.arange(n)
        for k in range(len(seg)):
            i = int(seg[k])
            v = V[k]
            ve = float(v @ e_hat[i])
            # d tau / d ell_j = f - [j < i]
            coef = np.full(n, float(np.mod(fractions[k], 1.0))) - (idx < i)
            g_e += (ve * coef)[:, None] * e_hat
            g_e[i] += (tau[k] / max(ell[i], 1e-15)) * (v - ve * e_hat[i])
            g_P[i] += v
        return g_P + np.roll(g_e, 1, axis=0) - g_e

    return pts, vjp


def _deform(
    X0: np.ndarray,
    targets: np.ndarray,
    fractions: np.ndarray,
    length_nm: float,
    *,
    max_iter: int,
    tol_nm: float,
    w_bend: float,
    w_uniform: float,
    samples_per_segment: int,
    check_collisions: bool,
) -> np.ndarray:
    """Pull the curve onto ``targets`` at arc fractions ``fractions`` without crossing strands.

    Total length is held *exactly* by construction rather than by a stiff penalty:
    the optimiser moves free control points ``Y`` and the curve is
    ``X = c + (L0 / L(Y)) * (Y - c)`` with ``c`` the anchors' centroid. The
    Möbius/bending/uniformity terms are scale-invariant, so this costs nothing in
    shape freedom while keeping the problem well-conditioned.
    """
    m = len(X0)
    A = periodic_bspline_eval_matrix(m, samples_per_segment=samples_per_segment)
    A_len = periodic_bspline_eval_matrix(m, samples_per_segment=8)
    c = targets.mean(axis=0)
    L0 = float(length_nm)

    def length_and_grad(Y: np.ndarray) -> Tuple[float, np.ndarray]:
        P = A_len @ Y
        e = np.roll(P, -1, axis=0) - P
        ell = np.linalg.norm(e, axis=1)
        e_hat = e / np.maximum(ell, 1e-15)[:, None]
        return float(ell.sum()), A_len.T @ (np.roll(e_hat, 1, axis=0) - e_hat)

    def to_X(Y: np.ndarray) -> np.ndarray:
        L, _ = length_and_grad(Y)
        return c + (L0 / L) * (Y - c)

    Y = to_X(X0)  # already length L0 under the fine length estimate
    weights = [10.0, 1e2, 1e3, 1e4, 1e5, 1e6]
    budget = int(max_iter)
    inv_L2 = 1.0 / (L0 * L0)

    for stage, w_anchor in enumerate(weights):
        if budget <= 0:
            break

        def obj(y_flat: np.ndarray) -> Tuple[float, np.ndarray]:
            Yc = y_flat.reshape(m, 3)
            L, dL = length_and_grad(Yc)
            k = L0 / L
            X = c + k * (Yc - c)
            P = A @ X
            e_m, g_m = mobius_energy_and_grad(P)
            if not np.isfinite(e_m):
                return 1e18, np.zeros_like(y_flat)
            e_r, g_r = _regularization_energy_and_grad(P, L0, w_uniform=w_uniform, w_length=0.0, w_bend=w_bend)
            # Anchors act on the base pair's true arc-length position, not a fixed spline parameter.
            pts, vjp = _arc_points(A_len @ X, fractions)
            r = pts - targets
            e_a = w_anchor * inv_L2 * float(np.sum(r * r))
            G = A.T @ (g_m + g_r) + A_len.T @ vjp(2.0 * w_anchor * inv_L2 * r)   # dE/dX
            gY = k * G - (k / L) * float(np.sum(G * (Yc - c))) * dL             # chain rule through k(Y)
            return e_m + e_r + e_a, gY.ravel()

        stage_budget = max(budget // (len(weights) - stage), 50)
        trust = 1.0
        while stage_budget > 0 and budget > 0:
            state = {"y": Y.copy(), "P": A @ to_X(Y), "its": 0}

            def cb(yk: np.ndarray) -> None:
                Yk = yk.reshape(m, 3)
                Pk = A @ to_X(Yk)
                if check_collisions and step_causes_strand_crossing(state["P"], Pk):
                    raise _Collision()
                state["y"], state["P"] = Yk.copy(), Pk
                state["its"] += 1

            y0 = Y.ravel()
            bounds = None
            if trust < 1.0:
                seg = float(np.mean(np.linalg.norm(np.diff(state["P"], axis=0), axis=1)))
                box = trust * seg * 1.5
                bounds = list(zip(y0 - box, y0 + box, strict=True))
            try:
                res = scipy_minimize(
                    obj, y0, method="L-BFGS-B", jac=True, bounds=bounds, callback=cb,
                    options={"maxiter": stage_budget, "gtol": 1e-9, "ftol": 1e-14},
                )
                Y = state["y"]
                used = max(state["its"], int(res.nit), 1)
                stage_budget -= used
                budget -= used
                if bounds is not None and np.max(np.abs(res.x - y0)) >= 0.98 * box:
                    trust = min(1.0, trust * 2.0)
                    continue
                break
            except _Collision:
                Y = state["y"]
                used = max(state["its"], 1)
                stage_budget -= used
                budget -= used
                trust = max(0.02, trust * 0.5)

        pts, _ = _arc_points(A_len @ to_X(Y), fractions)
        if np.max(np.linalg.norm(pts - targets, axis=1)) < 0.5 * tol_nm:
            break
    return to_X(Y)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def _check_feasible(anchors: List[Anchor], n_bp: int, rise_nm: float) -> None:
    length = n_bp * rise_nm
    pos = np.array([a.position for a in anchors])
    for i in range(len(anchors)):
        if anchors[i].bp is not None and anchors[i].bp >= n_bp:
            raise ValueError(f"Anchor bp={anchors[i].bp} is out of range for n_bp={n_bp}.")
        for j in range(i + 1, len(anchors)):
            dist = float(np.linalg.norm(pos[i] - pos[j]))
            bi, bj = anchors[i].bp, anchors[j].bp
            if bi is not None and bj is not None:
                if bi == bj:
                    raise ValueError(f"Two anchors share base pair {bi}.")
                arc = int(_cyclic_bp_distance(np.array(bi), bj, n_bp)) * rise_nm
                if dist > arc:
                    raise ValueError(
                        f"Anchors at bp {bi} and bp {bj} are {dist:.2f} nm apart, but only "
                        f"{arc:.2f} nm of DNA separates them; no curve can reach both."
                    )
            elif dist > 0.5 * length:
                raise ValueError(
                    f"Anchors {i} and {j} are {dist:.2f} nm apart, more than half the "
                    f"{length:.1f} nm loop; increase n_bp."
                )


def recommend_n_bp_for_anchors(
    curve: ClosedBezierCurve,
    anchors: Union[AnchorLike, Iterable[AnchorLike]],
    *,
    rise_nm: float = DNA_RISE_NM,
    margin: float = 1.15,
) -> int:
    """Smallest ``n_bp`` whose knot (at its current shape) spans the anchors' extent.

    Below this size the anchors cannot be met rigidly and the knot must be
    stretched. Combine with :func:`knotty.recommend_n_bp` for clash-free sizing.
    """
    anchors = as_anchors(anchors)
    pos = np.array([a.position for a in anchors])
    need = max((float(np.linalg.norm(p - q)) for p in pos for q in pos), default=0.0)
    if need <= 0.0:
        return 0
    pts = curve.sample(256, uniform_arclength=True)
    diam = float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)))
    rel_diam = diam / curve.arc_length()
    out = int(math.ceil(margin * need / (rel_diam * rise_nm)))
    max_bp = max((a.bp for a in anchors if a.bp is not None), default=-1)
    return max(out, max_bp + 1)


def anchor_curve(
    curve: ClosedBezierCurve,
    anchors: Union[AnchorLike, Iterable[AnchorLike]],
    n_bp: int,
    *,
    rise_nm: float = DNA_RISE_NM,
    tol_nm: float = 0.05,
    max_iter: int = 1500,
    w_bend: float = 0.1,
    w_uniform: float = 0.5,
    n_rotations: int = 64,
    samples_per_segment: int = 2,
    check_collisions: bool = True,
    seed: int = 0,
    warn: bool = True,
) -> AnchorFit:
    """Place (and if necessary gently deform) ``curve`` so the DNA axis passes through ``anchors``.

    Args:
        curve: Knot curve at any scale and position (e.g. ``KnotResult.bezier_curve``).
        anchors: :class:`Anchor` objects or bare ``(x, y, z)`` triples in nm.
        n_bp: Number of base pairs. Sets the physical length ``n_bp * rise_nm``.
        rise_nm: Helical rise per base pair (default 0.34 nm, matching mdna).
        tol_nm: Target maximum anchor residual. Deformation is skipped when the
            rigid placement already meets it.
        max_iter: L-BFGS iteration budget for the deformation stage.
        w_bend, w_uniform: Bending and arc-length uniformity weights during deformation.
        n_rotations: Random rotation starts for the rigid ICP when free anchors are present.
        check_collisions: Keep the continuous strand-crossing guard on (strongly recommended).
        seed: RNG seed for the rotation starts (fits are deterministic for a fixed seed).
        warn: Emit a ``UserWarning`` if the final residual exceeds ``tol_nm``.

    Returns:
        :class:`AnchorFit` with the positioned curve and per-anchor diagnostics.
    """
    anchors = as_anchors(anchors)
    n_bp = int(n_bp)
    if n_bp < 4:
        raise ValueError(f"n_bp must be >= 4, got {n_bp}.")
    _check_feasible(anchors, n_bp, rise_nm)

    length_nm = n_bp * rise_nm
    base = curve.scaled_to_length(length_nm)
    Q = base_pair_positions(base, n_bp)
    R, t, phase, bp_idx, rms = _rigid_fit(Q, anchors, n_bp, rise_nm, n_rotations, seed)

    # Apply the rigid motion (B-splines are affine-invariant) and re-start the loop at `phase`.
    X = base.bspline_control_points @ R.T + t
    placed = ClosedBezierCurve(X)
    if phase:
        placed = _restart_at(placed, phase / n_bp, check_collisions)

    targets = np.array([a.position for a in anchors], dtype=np.float64)
    fractions = bp_idx / float(n_bp)
    resid = np.linalg.norm(base_pair_positions(placed, n_bp, bp_idx) - targets, axis=1)
    deformed = False

    if np.max(resid) > tol_nm:
        X = _deform(
            placed.bspline_control_points, targets, fractions, length_nm,
            max_iter=max_iter, tol_nm=tol_nm, w_bend=w_bend, w_uniform=w_uniform,
            samples_per_segment=samples_per_segment,
            check_collisions=check_collisions,
        )
        placed = ClosedBezierCurve(X)
        resid = np.linalg.norm(base_pair_positions(placed, n_bp, bp_idx) - targets, axis=1)
        deformed = True

    clearance = min_nonlocal_distance(placed.sample(max(256, 4 * placed.n_segments), uniform_arclength=True))
    fit = AnchorFit(
        curve=placed, n_bp=n_bp, anchors=anchors, bp_indices=bp_idx,
        residuals_nm=resid, clearance_nm=clearance, deformed=deformed, rise_nm=rise_nm,
    )
    if warn and fit.max_residual_nm > tol_nm:
        warnings.warn(
            f"Anchors met only to within {fit.max_residual_nm:.3f} nm (tol {tol_nm} nm). "
            "Try a larger n_bp, fewer/closer anchors, or a larger max_iter.",
            UserWarning,
            stacklevel=2,
        )
    if warn and clearance < 2.0:
        warnings.warn(
            f"Anchored curve has only {clearance:.2f} nm strand-strand clearance (< 2.0 nm "
            "B-DNA diameter); the anchors are squeezing the knot. Increase n_bp.",
            UserWarning,
            stacklevel=2,
        )
    return fit


def _restart_at(curve: ClosedBezierCurve, frac: float, check_collisions: bool) -> ClosedBezierCurve:
    """Re-parametrise ``curve`` so arc fraction ``frac`` becomes ``u = 0`` (same geometry)."""
    m = curve.n_segments
    for mult in (2, 4, 8):
        n = mult * m
        u = u_at_arc_fraction(curve, frac + np.arange(n) / n)
        pts = curve.evaluate(u)
        new = ClosedBezierCurve.from_polygon(pts, interpolate=True)
        if not check_collisions:
            return new
        # Compare on matched arc-length samples: the interpolant must not cross a strand.
        k = 4 * n
        old_s = curve.evaluate(u_at_arc_fraction(curve, frac + np.arange(k) / k))
        new_s = new.evaluate(u_at_arc_fraction(new, np.arange(k) / k))
        if not step_causes_strand_crossing(old_s, new_s):
            return new
    raise RuntimeError("Could not re-parametrise the anchored curve without a strand crossing.")
