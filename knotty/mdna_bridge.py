"""Drop-in integration bridge between ``knotty`` and Jocelyn Vreede's ``mdna``.

``mdna`` is kept as an optional runtime dependency so ``knotty`` can run its
full knot-generation, Bezier, Mobius minimization, and topological verification
pipeline without requiring ``mdna`` to be installed, while providing seamless
one-line DNA generation when ``mdna`` is present.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Optional

import numpy as np

from .bezier import ClosedBezierCurve
from .invariants import min_nonlocal_distance

DNA_RISE_NM = 0.34
DNA_DIAMETER_NM = 2.0


def recommend_n_bp(
    curve: ClosedBezierCurve,
    *,
    exvol_rad: float = 2.0,
    min_clearance_nm: Optional[float] = None,
    rise_nm: float = DNA_RISE_NM,
    min_n_bp: int = 60,
    n_eval: int = 256,
) -> int:
    """Estimate a clash-free minimum base-pair count for building B-DNA along ``curve``.

    Scales the curve so that the Gonzalez-Maddocks tube diameter (both minimum
    non-local strand-strand separation and twice the minimum radius of curvature)
    is at least ``min_clearance_nm``.

    When ``min_clearance_nm`` is omitted, it defaults to ``2 * exvol_rad + 0.5`` nm
    (matching ``mdna.Nucleic.minimize(exvol_rad=...)``, where PMCpy's ``EVBeads``
    enforces a center-to-center exclusion distance of ``2 * exvol_rad``; default
    ``exvol_rad=2.0`` -> ``4.5 nm`` clearance). Pass ``exvol_rad=1.0`` (or
    ``min_clearance_nm=2.5``) for tighter bare-DNA 2.0 nm steric clearance.
    """
    target_clearance = float(min_clearance_nm) if min_clearance_nm is not None else (2.0 * float(exvol_rad) + 0.5)
    pts = curve.sample(n_points=n_eval, uniform_arclength=True, closed_endpoint=False)
    L = curve.arc_length()
    d_min = min_nonlocal_distance(pts)
    if d_min <= 1e-12:
        return max(min_n_bp, 200)
    needed_length_nm = (L / d_min) * target_clearance
    n_bp = int(math.ceil(needed_length_nm / float(rise_nm)))
    return max(int(min_n_bp), n_bp)


def physical_clearance_nm(
    curve: ClosedBezierCurve,
    n_bp: int,
    *,
    rise_nm: float = DNA_RISE_NM,
    n_eval: int = 256,
) -> float:
    """Compute the minimum non-local strand-strand clearance (in nm) when scaled to ``n_bp``."""
    scaled = curve.scaled_to_length(float(n_bp) * float(rise_nm))
    pts = scaled.sample(n_points=n_eval, uniform_arclength=True, closed_endpoint=False)
    return min_nonlocal_distance(pts)


def build_mdna_nucleic(
    curve: ClosedBezierCurve,
    *,
    sequence: Optional[str] = None,
    n_bp: Optional[int] = None,
    dLk: Optional[int] = 0,
    bp_per_turn: float = 10.5,
    n_control_points: int = 200,
    exvol_rad: float = 2.0,
    min_clearance_nm: Optional[float] = None,
    warn_on_clash: bool = True,
    preserve_position: bool = False,
) -> Any:
    """Construct an ``mdna.Nucleic`` circular DNA knot directly from a ``ClosedBezierCurve``.

    Args:
        curve: Minimized (or unminimized) :class:`ClosedBezierCurve`.
        sequence: Optional DNA sense-strand sequence. If provided, ``n_bp`` is
            inferred from ``len(sequence)``.
        n_bp: Number of base pairs. If both ``sequence`` and ``n_bp`` are None,
            a clash-free base-pair count is selected automatically using
            :func:`recommend_n_bp` for the given ``exvol_rad``.
        dLk: Linking number difference passed to ``mdna.make(..., dLk=dLk)``.
            Defaults to ``0`` (writhe-compensated relaxed circular DNA).
            Pass ``None`` for mdna's legacy circular twist adjustment.
        bp_per_turn: Helical repeat (default ``10.5`` bp/turn).
        n_control_points: Number of closed control points sampled along the
            Bezier curve for ``mdna.SplineFrames`` (default ``200``).
        exvol_rad: Excluded-volume bead radius in nm (default ``2.0``, matching
            ``mdna.Nucleic.minimize`` where ``EV_dist = 2 * exvol_rad``).
        min_clearance_nm: Optional explicit target clearance in nm overriding
            ``2 * exvol_rad + 0.5``.
        warn_on_clash: If True, emit a ``UserWarning`` when the chosen ``n_bp``
            results in strand-strand clearance below ``2.0 nm``.
        preserve_position: If True, ``curve`` is already at its physical length in
            absolute nm coordinates (e.g. an anchored curve) and is sampled as-is
            instead of being re-centred and rescaled.

    Returns:
        ``mdna.Nucleic`` instance representing the circular knotted DNA.
    """
    try:
        import mdna
    except ImportError as exc:
        raise ImportError(
            "mdna is required to build a Nucleic DNA structure. "
            "Install it from https://github.com/Heezch/mdna or `pip install mdna`."
        ) from exc

    if sequence is not None and n_bp is None:
        target_n_bp = len(sequence)
    elif n_bp is not None:
        target_n_bp = int(n_bp)
    else:
        target_n_bp = recommend_n_bp(
            curve, exvol_rad=exvol_rad, min_clearance_nm=min_clearance_nm
        )

    if warn_on_clash:
        clearance = physical_clearance_nm(curve, target_n_bp)
        if clearance < DNA_DIAMETER_NM:
            rec = recommend_n_bp(curve, exvol_rad=exvol_rad, min_clearance_nm=min_clearance_nm)
            warnings.warn(
                f"Requested n_bp={target_n_bp} gives minimum strand-strand clearance of "
                f"{clearance:.2f} nm (< {DNA_DIAMETER_NM:.1f} nm B-DNA diameter), which may "
                f"cause steric clashes in mdna. Recommended clash-free n_bp >= {rec}.",
                UserWarning,
                stacklevel=2,
            )

    n_pts = max(int(n_control_points), 64)
    if preserve_position:
        ctrl = curve.sample(n_points=n_pts, uniform_arclength=True, closed_endpoint=True)
    else:
        ctrl = curve.to_mdna_control_points(n_points=n_pts, n_bp=target_n_bp)

    return mdna.make(
        sequence=sequence,
        control_points=ctrl,
        circular=True,
        n_bp=target_n_bp if sequence is None else None,
        dLk=dLk,
        bp_per_turn=bp_per_turn,
    )


def register_with_mdna() -> None:
    """Attach ``knotty.control_points`` as ``mdna.Shapes.knot`` for drop-in usage.

    After calling ``knotty.register_with_mdna()``, you can do::

        pts = mdna.Shapes.knot("5_2", n_bp=200)
        dna = mdna.make(n_bp=200, control_points=pts, circular=True, dLk=0)
    """
    try:
        import mdna
    except ImportError as exc:
        raise ImportError("mdna must be installed to register Shapes.knot.") from exc

    from .api import control_points

    def _shapes_knot(
        cls: Any,
        descriptor: Any,
        *,
        n_points: int = 200,
        n_bp: Optional[int] = None,
        minimize: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        return control_points(
            descriptor,
            n_points=n_points,
            n_bp=n_bp,
            minimize=minimize,
            **kwargs,
        )

    mdna.Shapes.knot = classmethod(_shapes_knot)
