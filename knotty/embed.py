"""Initial 3D space-curve embeddings for arbitrary knot descriptors.

Provides three complementary, self-intersection-free 3D embedding engines:
1. Analytic smooth Torus knot embedding ``T(p, q)``
2. Smooth 3D closed Artin braid embedding (for any single-component braid word)
3. Universal PD Tutte planar embedding + 3D over/under crossing lift (works for
   ANY PD code, DT code, Gauss code, Rational knot, or Connected Sum)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .descriptors import (
    BraidWord,
    ConnectedSum,
    DTCode,
    GaussCode,
    KnotDescriptor,
    KnotDescriptorError,
    NamedKnot,
    PDCode,
    RationalKnot,
    TorusKnot,
    Unknot,
)
from .planar import canonicalize_pd, descriptor_to_pd, tutte_planar_embedding


def embed_unknot(n_points: int = 64) -> np.ndarray:
    """Return a unit circle in the xy-plane (shape ``(n_points, 3)``, open loop without duplicate endpoint)."""
    t = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    return np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])


def embed_torus_knot(knot: TorusKnot, n_points: Optional[int] = None) -> np.ndarray:
    """Analytic 3D embedding of torus knot T(p, q).

    Uses ``R = 2.0, r = 0.85`` with chirality matched to standard right-handed
    convention: ``T(2, 3)`` has positive writhe (right-handed trefoil) and
    ``T(2, -3)`` has negative writhe (left-handed trefoil).
    """
    p, q = knot.p, knot.q
    if n_points is None:
        n_points = max(64, 16 * (abs(p) + abs(q)))
    t = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    R = 2.0
    r = 0.85
    # With (R + r*cos(q*t))*cos(p*t), (R + r*cos(q*t))*sin(p*t), -r*sin(q*t):
    # Wait: let's check handedness!
    # For p=2, q=3: at t=0 -> (R+r, 0, 0), velocity is (0, p*(R+r), -r*q).
    # At outer equator (cos(qt)=+1), strand goes CCW (+y) and DOWN (-z) -> as it wraps
    # around the torus tube from outside to inside:
    # Actually let's check writhe explicitly:
    # Standard right-handed torus knot T(p, q) (p>0, q>0) wraps p times longitudinally (CCW around z)
    # and q times meridionally with right-hand rule around the core circle -> z = +r*sin(q*t) gives
    # positive writhe? Let's verify: core tangent is (-sin(pt), cos(pt), 0).
    # Radial outward is (cos(pt), sin(pt), 0), upward is (0, 0, 1).
    # (outward) x (upward) = (sin(pt), -cos(pt), 0) = -tangent!
    # So right-handed twist around tangent rotates outward -> -upward -> -outward -> +upward,
    # i.e. cos(qt)*outward - sin(qt)*upward!
    # Wait: let's double-check with the well-known trefoil formula:
    # x = (2 + cos(3t))*cos(2t), y = (2 + cos(3t))*sin(2t), z = -sin(3t) -> right-handed (+3.5 writhe)!
    x = (R + r * np.cos(q * t)) * np.cos(p * t)
    y = (R + r * np.cos(q * t)) * np.sin(p * t)
    z = -r * np.sin(q * t)
    return np.column_stack([x, y, z])


def embed_braid(braid: BraidWord, points_per_crossing: int = 8) -> np.ndarray:
    """Smooth, self-intersection-free 3D embedding of a closed single-component Artin braid.

    Strands wind around the z-axis at distinct radii ``r_j``. In each angular
    sector corresponding to generator ``sigma_i^{+/-1}``, strands ``i`` and ``i+1``
    smoothly exchange radii using a C^2 cosine transition while rising/dipping
    in ``z`` with exact Artin crossing handedness.
    """
    gens = braid.generators
    m = braid.n_strands
    k = len(gens)
    if k == 0:
        return embed_unknot()

    # Radii for strands 0..m-1 (inner to outer)
    dr = 0.45
    R0 = max(1.8, 0.55 * m * dr + 0.9)
    radii = [R0 + (j - 0.5 * (m - 1)) * dr for j in range(m)]
    z_amp = 0.42 * dr

    # Precompute strand trajectory (r, z, theta) for every strand position across all k sectors
    # Each sector s covers theta in [2*pi*s/k, 2*pi*(s+1)/k) with `ppc` sample points.
    ppc = max(4, int(points_per_crossing))
    tau = np.linspace(0.0, 1.0, ppc, endpoint=False)
    # C^2 smoothstep for radial swap & bump for vertical separation
    blend = 0.5 * (1.0 - np.cos(np.pi * tau))
    bump = np.sin(np.pi * tau)

    # Check Artin handedness in polar (r, theta, z) where strands run CCW (+theta):
    # At theta = 0: tangent is +y, outward (+r) is +x, upward is +z.
    # Strand i is at smaller radius (inner, -x relative to i+1), strand i+1 is at larger radius (outer, +x).
    # In planar projection looking down from +z onto the xy-plane (with tangent +y):
    #   strand i (inner) is to the LEFT (-x) of strand i+1 (outer, +x).
    #   Wait: in our planar braid_to_pd convention (strands left-to-right +x, strand 0 at bottom -y,
    #   strand m-1 at top +y): rotating +90 deg CCW sends (+x -> +y, -y -> +x)!
    #   So bottom (-y) maps to +x (OUTER radius!), and top (+y) maps to -x (INNER radius!)!
    #   Let's verify cross product directly at theta=0 (tangent +y):
    #     - Inner strand moving outward (+x, +y) vs outer strand moving inward (-x, +y):
    #     - v_in_to_out = (+1, +1), v_out_to_in = (-1, +1)
    #     - v_in_to_out x v_out_to_in = (+1)(+1) - (+1)(-1) = +2 > 0 (POSITIVE crossing if in->out is OVER!)
    #     - v_out_to_in x v_in_to_out = -2 < 0 (NEGATIVE crossing if out->in is OVER!)
    #   Therefore:
    #     - Positive generator (+i): inner strand i -> outer i+1 goes OVER (+z), outer i+1 -> inner i goes UNDER (-z)!
    #     - Negative generator (-i): outer strand i+1 -> inner i goes OVER (+z), inner i -> outer i+1 goes UNDER (-z)!
    #   Check on 3_1 = [1, 1, 1] (m=2): all 3 crossings have inner->outer OVER => writhe > 0 (right-handed trefoil)!

    # Build sector lookup: for each sector s and entering strand slot j, record:
    #   (exit_slot, r_samples, z_samples)
    sector_data: List[List[Tuple[int, np.ndarray, np.ndarray]]] = []
    for s, g in enumerate(gens):
        i = abs(g) - 1
        sgn = 1 if g > 0 else -1
        row: List[Tuple[int, np.ndarray, np.ndarray]] = []
        for j in range(m):
            if j == i:
                r_vals = radii[i] + (radii[i + 1] - radii[i]) * blend
                z_vals = (sgn * z_amp) * bump
                row.append((i + 1, r_vals, z_vals))
            elif j == i + 1:
                r_vals = radii[i + 1] + (radii[i] - radii[i + 1]) * blend
                z_vals = (-sgn * z_amp) * bump
                row.append((i, r_vals, z_vals))
            else:
                r_vals = np.full(ppc, radii[j], dtype=np.float64)
                z_vals = np.zeros(ppc, dtype=np.float64)
                row.append((j, r_vals, z_vals))
        sector_data.append(row)

    # Trace the single closed cycle starting from slot 0 at sector 0
    pts_list: List[np.ndarray] = []
    cur_slot = 0
    for lap in range(m):
        for s in range(k):
            next_slot, r_vals, z_vals = sector_data[s][cur_slot]
            th_start = 2.0 * np.pi * s / k
            th_end = 2.0 * np.pi * (s + 1) / k
            th_vals = th_start + (th_end - th_start) * tau
            pts_list.append(
                np.column_stack([r_vals * np.cos(th_vals), r_vals * np.sin(th_vals), z_vals])
            )
            cur_slot = next_slot
    assert cur_slot == 0, "Braid did not close into a single component."

    pts = np.vstack(pts_list)
    return _center_and_normalize(pts)


def embed_pd(crossings: Tuple[Tuple[int, int, int, int], ...], subdiv_per_arc: int = 1) -> np.ndarray:
    """Universal provably-valid 3D embedding from any planar diagram (PD) code.

    1. Computes a strictly crossing-free 2D Tutte embedding of the subdivided PD graph.
    2. Lifts each crossing ``c`` to ``+h_c`` on the over-strand and ``-h_c`` on the
       under-strand while keeping arc subdivision vertices at ``z = 0``.
    3. Traces the single closed knot loop in 3D, guaranteeing exact isotopy to the PD code!
    """
    canon = canonicalize_pd(crossings)
    n = len(canon)
    if n == 0:
        return embed_unknot()
    m = 2 * n

    coords_2d, crossing_vid, edge_subdiv_vids = tutte_planar_embedding(canon)

    # Compute local safe elevation height h_c at each crossing based on its shortest incident edge
    # so the over/under ramps are smooth and well-proportioned.
    # For each edge e in 1..m, find its start crossing and end crossing.
    edge_start_c: dict[int, Tuple[int, bool]] = {}  # e -> (crossing_idx, is_over_at_start)
    edge_end_c: dict[int, Tuple[int, bool]] = {}    # e -> (crossing_idx, is_over_at_end)
    for ci, cr in enumerate(canon):
        a, b, c, d = cr
        over_in_port = 3 if (d % m) + 1 == b else 1
        over_out_port = 1 if over_in_port == 3 else 3
        edge_end_c[cr[0]] = (ci, False)
        edge_start_c[cr[2]] = (ci, False)
        edge_end_c[cr[over_in_port]] = (ci, True)
        edge_start_c[cr[over_out_port]] = (ci, True)

    # Determine local edge lengths incident to each crossing
    inc_lens: List[List[float]] = [[] for _ in range(n)]
    for e in range(1, m + 1):
        u_e, w_e = edge_subdiv_vids[e]
        cs, _ = edge_start_c[e]
        ce, _ = edge_end_c[e]
        d_start = float(np.linalg.norm(coords_2d[u_e] - coords_2d[cs]))
        d_end = float(np.linalg.norm(coords_2d[w_e] - coords_2d[ce]))
        inc_lens[cs].append(d_start)
        inc_lens[ce].append(d_end)

    all_lens = [d for sub in inc_lens for d in sub]
    median_len = float(np.median(all_lens)) if all_lens else 0.1
    heights = np.array(
        [max(0.25 * min(ls), 0.15 * median_len) for ls in inc_lens],
        dtype=np.float64,
    )

    # Walk edges e = 1, 2, ..., 2n in traversal order:
    # For each edge e (starting at crossing cs with over/under flag, going through u_e, w_e, to ce):
    # Emit: crossing point at cs (with z = +h if over else -h), then u_e (z=0), then w_e (z=0).
    # (Optional extra linear subdivision along each segment for smoother initial sampling.)
    raw_verts: List[np.ndarray] = []
    for e in range(1, m + 1):
        cs, is_over = edge_start_c[e]
        u_e, w_e = edge_subdiv_vids[e]
        z_c = heights[cs] if is_over else -heights[cs]
        p_c = np.array([coords_2d[cs, 0], coords_2d[cs, 1], z_c], dtype=np.float64)
        p_u = np.array([coords_2d[u_e, 0], coords_2d[u_e, 1], 0.0], dtype=np.float64)
        p_w = np.array([coords_2d[w_e, 0], coords_2d[w_e, 1], 0.0], dtype=np.float64)
        raw_verts.extend([p_c, p_u, p_w])

    pts = np.asarray(raw_verts, dtype=np.float64)
    if subdiv_per_arc > 1:
        # Subdivide each straight segment linearly (strictly preserves 2D projection & topology!)
        sub_pts = []
        N = len(pts)
        for i in range(N):
            p0 = pts[i]
            p1 = pts[(i + 1) % N]
            for s in range(subdiv_per_arc):
                alpha = s / subdiv_per_arc
                sub_pts.append((1.0 - alpha) * p0 + alpha * p1)
        pts = np.asarray(sub_pts, dtype=np.float64)

    return _center_and_normalize(pts)


def embed_descriptor(
    desc: KnotDescriptor,
    method: str = "auto",
    n_points: Optional[int] = None,
) -> np.ndarray:
    """Embed any KnotDescriptor into a self-intersection-free closed 3D polygon.

    Args:
        desc: Any :class:`KnotDescriptor`.
        method: ``"auto"`` (uses analytic torus for TorusKnot, smooth braid for
            BraidWord / NamedKnot, Tutte+lift for PD/DT/Gauss/Rational/ConnectedSum),
            or ``"pd"`` to force the universal PD Tutte+lift pipeline.
        n_points: Optional target number of points (used for Unknot/Torus;
            other embeddings choose an appropriate point count automatically
            and can be resampled by :class:`ClosedBezierCurve`).

    Returns:
        Array of shape ``(N, 3)`` representing a closed 3D polygon (without
        duplicate closing vertex).
    """
    if isinstance(desc, Unknot):
        return embed_unknot(n_points or 64)

    if method == "pd":
        pd = descriptor_to_pd(desc)
        return embed_pd(pd)

    if isinstance(desc, TorusKnot):
        return embed_torus_knot(desc, n_points=n_points)

    if isinstance(desc, BraidWord):
        return embed_braid(desc)

    if isinstance(desc, NamedKnot):
        from .tables import lookup_named_knot
        resolved = lookup_named_knot(desc.name)
        if desc.mirrored:
            resolved = resolved.mirror()
        return embed_descriptor(resolved, method=method, n_points=n_points)

    if isinstance(desc, (PDCode, DTCode, GaussCode, RationalKnot, ConnectedSum)):
        pd = descriptor_to_pd(desc)
        return embed_pd(pd)

    raise KnotDescriptorError(f"Unsupported descriptor type for embedding: {type(desc).__name__}")


def _center_and_normalize(pts: np.ndarray, target_length: float = 2.0 * np.pi) -> np.ndarray:
    """Center polygon at origin and normalize total arc length to ``target_length``."""
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    diffs = np.roll(centered, -1, axis=0) - centered
    length = float(np.sum(np.linalg.norm(diffs, axis=1)))
    if length > 1e-12:
        centered = centered * (target_length / length)
    return centered
