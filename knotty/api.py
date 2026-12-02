"""High-level public API for generating, Mobius-minimizing, verifying, and exporting DNA knots."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Tuple, Union

import numpy as np

from .anchors import AnchorFit, AnchorLike, anchor_curve, as_anchors, recommend_n_bp_for_anchors
from .bezier import ClosedBezierCurve
from .descriptors import DescriptorLike, KnotDescriptor, parse_descriptor
from .embed import embed_descriptor
from .invariants import (
    Poly,
    alexander_polynomial_from_polygon,
    format_alexander_polynomial,
    gauss_writhe,
    ropelength_estimate,
)
from .mdna_bridge import build_mdna_nucleic, physical_clearance_nm, recommend_n_bp
from .mobius import MinimizationResult, minimize_mobius, mobius_energy


@dataclass
class KnotResult:
    """Container holding a generated & optionally Mobius-minimized 3D knot curve.

    Attributes:
        descriptor: Parsed :class:`KnotDescriptor`.
        bezier_curve: Smooth C^2 :class:`ClosedBezierCurve` representing the knot.
        initial_points: Initial 3D embedding polygon before Mobius minimization.
        final_points: 3D polygon evaluated from the final Bezier curve.
        initial_energy: Discrete Mobius energy before minimization.
        final_energy: Discrete Mobius energy after minimization.
        energy_history: Trace of Mobius energies across optimization chunks.
        initial_alexander: Exact normalized Alexander polynomial before minimization.
        final_alexander: Exact normalized Alexander polynomial after minimization.
        topology_verified: True if initial and final Alexander polynomials match.
        writhe: Exact 3D Gauss writhe of the final curve.
        ropelength_proxy: Dimensionless ropelength ``2 * L / d_min`` of the final curve.
        minimization: Underlying :class:`MinimizationResult` (if ``minimize=True``).
        anchor_fit: Set by :meth:`anchored`. The curve is then in absolute nm
            coordinates for exactly ``anchor_fit.n_bp`` base pairs, and exports
            keep that position instead of re-centring.
    """

    descriptor: KnotDescriptor
    bezier_curve: ClosedBezierCurve
    initial_points: np.ndarray
    final_points: np.ndarray
    initial_energy: float
    final_energy: float
    energy_history: List[float] = field(default_factory=list)
    initial_alexander: Optional[Poly] = None
    final_alexander: Optional[Poly] = None
    topology_verified: Optional[bool] = None
    writhe: float = 0.0
    ropelength_proxy: float = 0.0
    minimization: Optional[MinimizationResult] = None
    anchor_fit: Optional[AnchorFit] = None

    @property
    def bezier_segments(self) -> np.ndarray:
        """Explicit C^2 cubic Bezier segments of shape ``(M, 4, 3)``."""
        return self.bezier_curve.segments

    @property
    def alexander_str(self) -> str:
        """Human-readable Alexander polynomial string (e.g. ``'1 - 3*t + t^2'``)."""
        poly = self.final_alexander if self.final_alexander is not None else self.initial_alexander
        if poly is None:
            return "uncomputed"
        return format_alexander_polynomial(poly)

    def recommended_n_bp(
        self,
        exvol_rad: float = 2.0,
        min_clearance_nm: Optional[float] = None,
        rise_nm: float = 0.34,
    ) -> int:
        """Recommended minimum clash-free base-pair count for B-DNA on this knot."""
        return recommend_n_bp(
            self.bezier_curve,
            exvol_rad=exvol_rad,
            min_clearance_nm=min_clearance_nm,
            rise_nm=rise_nm,
        )

    def clearance_nm(self, n_bp: int, rise_nm: float = 0.34) -> float:
        """Minimum non-local strand-strand clearance (nm) when scaled to ``n_bp`` base pairs."""
        return physical_clearance_nm(self.bezier_curve, n_bp=n_bp, rise_nm=rise_nm)

    def to_mdna_points(
        self,
        n_points: int = 200,
        n_bp: Optional[int] = None,
        target_length_nm: Optional[float] = None,
    ) -> np.ndarray:
        """Return closed ``(n_points, 3)`` control points ready for ``mdna.make(..., circular=True)``.

        For an anchored result, the points stay in the anchors' frame and ``pts[0]``
        is base pair 0; ``n_bp`` must be omitted or equal ``anchor_fit.n_bp``.
        """
        if self.anchor_fit is not None:
            self._check_anchored_n_bp(n_bp)
            if target_length_nm is not None:
                raise ValueError("target_length_nm cannot be used with an anchored curve (its length is fixed by n_bp).")
            return self.bezier_curve.sample(n_points=n_points, uniform_arclength=True, closed_endpoint=True)
        return self.bezier_curve.to_mdna_control_points(
            n_points=n_points,
            n_bp=n_bp,
            target_length_nm=target_length_nm,
        )

    def to_mdna(
        self,
        *,
        sequence: Optional[str] = None,
        n_bp: Optional[int] = None,
        dLk: Optional[int] = 0,
        bp_per_turn: float = 10.5,
        n_control_points: int = 200,
        exvol_rad: float = 2.0,
        min_clearance_nm: Optional[float] = None,
        warn_on_clash: bool = True,
    ) -> Any:
        """Build an ``mdna.Nucleic`` circular DNA structure along this minimized knot."""
        preserve = self.anchor_fit is not None
        if preserve:
            self._check_anchored_n_bp(len(sequence) if sequence is not None else n_bp)
            n_bp = self.anchor_fit.n_bp if sequence is None else None
        return build_mdna_nucleic(
            self.bezier_curve,
            sequence=sequence,
            n_bp=n_bp,
            preserve_position=preserve,
            dLk=dLk,
            bp_per_turn=bp_per_turn,
            n_control_points=n_control_points,
            exvol_rad=exvol_rad,
            min_clearance_nm=min_clearance_nm,
            warn_on_clash=warn_on_clash,
        )

    def _check_anchored_n_bp(self, n_bp: Optional[int]) -> None:
        fit_n = self.anchor_fit.n_bp
        if n_bp is not None and int(n_bp) != fit_n:
            raise ValueError(
                f"This curve was anchored for n_bp={fit_n}; got n_bp={n_bp}. "
                "Re-run .anchored(...) with the new length or sequence."
            )

    def anchored(
        self,
        anchors: Union[AnchorLike, Iterable[AnchorLike]],
        *,
        n_bp: Optional[int] = None,
        sequence: Optional[str] = None,
        exvol_rad: float = 2.0,
        min_clearance_nm: Optional[float] = None,
        verify_topology: bool = True,
        **fit_kwargs: Any,
    ) -> "KnotResult":
        """Return a copy whose DNA axis passes through fixed points (nm).

        Args:
            anchors: :class:`knotty.Anchor` objects or bare ``(x, y, z)`` triples.
                ``Anchor(pos, bp=k)`` pins base pair ``k`` (0-based index into
                ``sequence``) to ``pos``; without ``bp`` any base pair may pass there.
            n_bp: DNA length. Inferred from ``sequence`` if given; otherwise chosen
                automatically as the larger of the clash-free size and the size
                needed for the knot to span the anchors.
            sequence: Optional sequence, used only to fix ``n_bp = len(sequence)``.
            exvol_rad, min_clearance_nm: Clash-free auto-sizing (see :func:`recommend_n_bp`).
            verify_topology: Re-check the Alexander polynomial on the anchored curve.
            **fit_kwargs: Passed to :func:`knotty.anchor_curve` (``tol_nm``, ``max_iter``, ...).
        """
        if sequence is not None:
            if n_bp is not None and int(n_bp) != len(sequence):
                raise ValueError(f"n_bp={n_bp} does not match len(sequence)={len(sequence)}.")
            n_bp = len(sequence)
        anchor_list = as_anchors(anchors)
        if n_bp is None:
            n_bp = max(
                self.recommended_n_bp(exvol_rad=exvol_rad, min_clearance_nm=min_clearance_nm),
                recommend_n_bp_for_anchors(self.bezier_curve, anchor_list),
            )
        fit = anchor_curve(self.bezier_curve, anchor_list, int(n_bp), **fit_kwargs)

        curve = fit.curve
        pts = curve.sample(
            n_points=max(len(self.final_points), 4 * curve.n_segments),
            uniform_arclength=True,
            closed_endpoint=False,
        )
        final_alex = alexander_polynomial_from_polygon(pts) if verify_topology else None
        ref = self.initial_alexander if self.initial_alexander is not None else self.final_alexander
        topo_ok = (final_alex == ref) if (verify_topology and ref is not None) else None
        return dataclasses.replace(
            self,
            bezier_curve=curve,
            final_points=pts,
            final_energy=mobius_energy(pts),
            final_alexander=final_alex if verify_topology else self.final_alexander,
            topology_verified=topo_ok if verify_topology else self.topology_verified,
            writhe=gauss_writhe(pts),
            ropelength_proxy=ropelength_estimate(pts),
            anchor_fit=fit,
        )

    def summary(self) -> str:
        """Return a concise multi-line diagnostic summary of the knot."""
        rec_bp_ev2 = self.recommended_n_bp(exvol_rad=2.0)
        rec_bp_bare = self.recommended_n_bp(exvol_rad=1.0)
        lines = [
            f"Knot: {self.descriptor}",
            f"  Bezier segments:      {self.bezier_curve.n_segments}",
            f"  Mobius energy:        {self.initial_energy:.2f} -> {self.final_energy:.2f}",
            f"  Alexander polynomial: {self.alexander_str}",
            f"  Topology verified:    {self.topology_verified}",
            f"  3D Gauss writhe:      {self.writhe:+.3f}",
            f"  Ropelength proxy:     {self.ropelength_proxy:.2f}",
            f"  Recommended n_bp:     >= {rec_bp_bare} bp (bare DNA) | >= {rec_bp_ev2} bp (mdna exvol_rad=2.0 nm)",
        ]
        fit = self.anchor_fit
        if fit is not None:
            lines.append(
                f"  Anchored:             n_bp={fit.n_bp}, max residual {fit.max_residual_nm:.3f} nm, "
                f"clearance {fit.clearance_nm:.2f} nm, {'deformed' if fit.deformed else 'rigid placement'}"
            )
            for a, b, r in zip(fit.anchors, fit.bp_indices, fit.residuals_nm, strict=True):
                pos = ", ".join(f"{v:g}" for v in a.position)
                lines.append(f"    bp {int(b):>5d} -> ({pos}) nm  [{'fixed bp' if a.bp is not None else 'free'}]  |r| = {r:.3f} nm")
        return "\n".join(lines)

    def plot(self, show_initial: bool = False, ax: Any = None) -> Tuple[Any, Any]:
        """Plot the 3D minimized knot curve using matplotlib."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig = plt.figure(figsize=(6, 6))
            ax = fig.add_subplot(111, projection="3d")
        else:
            fig = ax.figure

        pts = self.bezier_curve.sample(300, uniform_arclength=True, closed_endpoint=True)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], lw=2.5, label=f"{self.descriptor} (E={self.final_energy:.1f})")

        if self.anchor_fit is not None:
            a = self.anchor_fit.positions
            ax.scatter(a[:, 0], a[:, 1], a[:, 2], s=60, c="red", marker="o", depthshade=False, label="Anchors")

        if show_initial and self.anchor_fit is None:
            p0 = np.vstack([self.initial_points, self.initial_points[0:1]])
            ax.plot(p0[:, 0], p0[:, 1], p0[:, 2], "--", alpha=0.45, lw=1.2, label=f"Initial (E={self.initial_energy:.1f})")

        # Equal aspect bounding box
        max_range = float(np.max(np.ptp(pts, axis=0))) * 0.55
        mid = np.mean(pts, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
        ax.set_title(f"{self.descriptor}  |  Δ(t) = {self.alexander_str}")
        ax.legend()
        return fig, ax


def generate(
    descriptor: DescriptorLike,
    *,
    minimize: bool = True,
    n_bezier_segments: Optional[int] = None,
    samples_per_segment: int = 2,
    max_iter: int = 300,
    gtol: float = 1e-4,
    w_uniform: float = 0.5,
    w_bend: float = 0.1,
    mode: str = "bezier",
    embed_method: str = "auto",
    verify_topology: bool = True,
    check_collisions: bool = True,
) -> KnotResult:
    """Generate a 3D knot curve from any descriptor and optionally minimize its Mobius energy.

    Args:
        descriptor: Knot descriptor string or :class:`KnotDescriptor` object.
            Examples: ``"3_1"``, ``"4_1"``, ``"8_19"``, ``"3_1 # -3_1"``,
            ``"T(3, 5)"``, ``"DT: [4, 8, 10, 2, 6]"``, ``"PD: [[1,5,2,4],...]"``,
            ``"braid: s1 s2^-1 s1 s2^-1"``, ``"Gauss: O1+ U2+ O3+ U1+ O2+ U3+"``,
            ``"rational: [2, 2, 1]"``.
        minimize: If True (default), run 3D Mobius-energy pre-minimization.
        n_bezier_segments: Number of C^2 cubic Bezier segments. Chosen automatically if None.
        samples_per_segment: Quadrature density per Bezier segment during minimization.
        max_iter: Maximum optimization iterations.
        gtol: Gradient tolerance for L-BFGS-B convergence.
        w_uniform: Arc-length uniformity regularization weight.
        w_bend: Scale-invariant WLC DNA bending weight (default ``0.1``; set ``0.0``
            for pure mathematical Mobius energy).
        mode: ``"bezier"`` (default, direct Bezier control-point optimization) or ``"polygon"``.
        embed_method: ``"auto"`` or ``"pd"`` (force universal PD Tutte+lift pipeline).
        verify_topology: If True, verify the exact Alexander polynomial before and after
            minimization to confirm no strand crossing occurred.
        check_collisions: If True, enforce continuous 3D collision checking during optimization.

    Returns:
        :class:`KnotResult` containing the Bezier curve, energies, invariants, and mdna exporters.
    """
    desc = parse_descriptor(descriptor)
    init_poly = embed_descriptor(desc, method=embed_method)

    init_alex = alexander_polynomial_from_polygon(init_poly) if verify_topology else None

    if minimize:
        min_res = minimize_mobius(
            init_poly,
            n_bezier_segments=n_bezier_segments,
            samples_per_segment=samples_per_segment,
            max_iter=max_iter,
            gtol=gtol,
            w_uniform=w_uniform,
            w_bend=w_bend,
            mode=mode,
            check_collisions=check_collisions,
        )
        curve = min_res.curve
        final_pts = min_res.final_points
        e0 = min_res.initial_energy
        e1 = min_res.final_energy
        hist = min_res.energy_history
    else:
        m = n_bezier_segments or int(np.clip(len(init_poly), 28, 128))
        curve = ClosedBezierCurve.from_polygon(init_poly, n_segments=m, interpolate=False)
        final_pts = curve.sample(n_points=m * samples_per_segment, uniform_arclength=True, closed_endpoint=False)
        e0 = mobius_energy(final_pts)
        e1 = e0
        hist = [e0]
        min_res = None

    # Verify topology on a faithful dense sample of the exported Bezier curve
    curve_eval = curve.sample(
        n_points=max(len(final_pts), 4 * curve.n_segments),
        uniform_arclength=True,
        closed_endpoint=False,
    )
    final_alex = alexander_polynomial_from_polygon(curve_eval) if verify_topology else None
    topo_ok = (init_alex == final_alex) if verify_topology else None

    wr = gauss_writhe(curve_eval)
    rl = ropelength_estimate(curve_eval)

    return KnotResult(
        descriptor=desc,
        bezier_curve=curve,
        initial_points=init_poly,
        final_points=final_pts,
        initial_energy=e0,
        final_energy=e1,
        energy_history=hist,
        initial_alexander=init_alex,
        final_alexander=final_alex,
        topology_verified=topo_ok,
        writhe=wr,
        ropelength_proxy=rl,
        minimization=min_res,
    )


def control_points(
    descriptor: DescriptorLike,
    *,
    n_points: int = 200,
    n_bp: Optional[int] = None,
    target_length_nm: Optional[float] = None,
    minimize: bool = True,
    max_iter: int = 300,
    anchors: Optional[Union[AnchorLike, Iterable[AnchorLike]]] = None,
    **kwargs: Any,
) -> np.ndarray:
    """Drop-in control-point factory compatible with ``mdna.make(control_points=..., circular=True)``.

    Returns a closed ``(n_points, 3)`` NumPy array (with ``pts[-1] == pts[0]``)
    sampled uniformly by arc length along the Mobius-minimized cubic Bezier knot.

    With ``anchors`` the points are in absolute nm coordinates passing through
    the anchors, and ``pts[0]`` is base pair 0. Pass the same ``n_bp`` (or the
    sequence) to ``mdna.make``. If ``n_bp`` is omitted it is chosen
    automatically; read it back as ``round(arc length / 0.34)``, or use
    :func:`make_dna` / :meth:`KnotResult.anchored` to avoid that step.
    """
    res = generate(descriptor, minimize=minimize, max_iter=max_iter, **kwargs)
    if anchors is not None:
        if target_length_nm is not None:
            raise ValueError("Use n_bp (not target_length_nm) together with anchors.")
        res = res.anchored(anchors, n_bp=n_bp)
    return res.to_mdna_points(n_points=n_points, n_bp=n_bp, target_length_nm=target_length_nm)


def make_dna(
    descriptor: DescriptorLike,
    *,
    sequence: Optional[str] = None,
    n_bp: Optional[int] = None,
    dLk: Optional[int] = 0,
    bp_per_turn: float = 10.5,
    minimize_mobius_curve: bool = True,
    n_control_points: int = 200,
    exvol_rad: float = 2.0,
    min_clearance_nm: Optional[float] = None,
    max_iter: int = 300,
    anchors: Optional[Union[AnchorLike, Iterable[AnchorLike]]] = None,
    anchor_kwargs: Optional[dict] = None,
    **kwargs: Any,
) -> Any:
    """One-line drop-in generator that returns a circular ``mdna.Nucleic`` DNA knot.

    ``anchors`` (``knotty.Anchor`` or ``(x, y, z)`` in nm) forces the DNA axis
    through fixed points, e.g. a protein binding site. ``Anchor(pos, bp=k)`` pins
    base pair ``k`` of ``sequence``. ``anchor_kwargs`` go to :func:`knotty.anchor_curve`.
    """
    res = generate(descriptor, minimize=minimize_mobius_curve, max_iter=max_iter, **kwargs)
    if anchors is not None:
        res = res.anchored(
            anchors, n_bp=n_bp, sequence=sequence, exvol_rad=exvol_rad,
            min_clearance_nm=min_clearance_nm, **(anchor_kwargs or {}),
        )
    return res.to_mdna(
        sequence=sequence,
        n_bp=n_bp,
        dLk=dLk,
        bp_per_turn=bp_per_turn,
        n_control_points=n_control_points,
        exvol_rad=exvol_rad,
        min_clearance_nm=min_clearance_nm,
    )
