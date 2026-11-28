"""Topological invariants & biophysical geometry diagnostics for 3D knots.

Provides:
- 3D closed polygon -> generic 2D projection -> Planar Diagram (PD) code extraction
- Combinatorial Reidemeister I & II diagram simplification
- Exact integer Alexander polynomial via Fox free calculus & Bareiss fraction-free
  polynomial determinant (zero floating-point rounding error!)
- Exact analytical 3D Gauss writhe (Klenin-Langowski 2000 solid-angle formula)
- Minimum non-local strand-strand clearance (tube diameter) & ropelength proxy
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .planar import Crossing, canonicalize_pd, pd_crossing_signs


# ---------------------------------------------------------------------------
# Exact integer Laurent/ordinary polynomial arithmetic (pure Python ints)
# ---------------------------------------------------------------------------

Poly = Tuple[int, ...]  # (c_0, c_1, ..., c_d) representing sum c_k * t^k


def _poly_trim(p: Sequence[int]) -> Poly:
    arr = list(p)
    while len(arr) > 1 and arr[-1] == 0:
        arr.pop()
    return tuple(arr) if arr else (0,)


def _poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = max(la, lb)
    res = [0] * n
    for i in range(la):
        res[i] += a[i]
    for i in range(lb):
        res[i] += b[i]
    return _poly_trim(res)


def _poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = max(la, lb)
    res = [0] * n
    for i in range(la):
        res[i] += a[i]
    for i in range(lb):
        res[i] -= b[i]
    return _poly_trim(res)


def _poly_mul(a: Poly, b: Poly) -> Poly:
    if a == (0,) or b == (0,):
        return (0,)
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            res[i + j] += ca * cb
    return _poly_trim(res)


def _poly_exact_div(num: Poly, den: Poly) -> Poly:
    """Exact division of integer polynomials ``num / den`` (asserts zero remainder)."""
    num = _poly_trim(num)
    den = _poly_trim(den)
    if num == (0,):
        return (0,)
    dn = len(num) - 1
    dd = len(den) - 1
    if dd == 0:
        c = den[0]
        return _poly_trim([x // c for x in num])
    rem = list(num)
    quot = [0] * (dn - dd + 1)
    lc = den[-1]
    for i in range(dn - dd, -1, -1):
        coeff = rem[i + dd]
        if coeff == 0:
            continue
        if coeff % lc != 0:
            raise ArithmeticError(f"Non-exact polynomial division in Bareiss step: {coeff} % {lc}")
        q = coeff // lc
        quot[i] = q
        for j in range(dd + 1):
            rem[i + j] -= q * den[j]
    return _poly_trim(quot)


def _poly_normalize_alexander(p: Poly) -> Poly:
    """Normalize an Alexander polynomial up to ``+/- t^k`` so ``c_0 > 0`` and ``c_0 != 0``."""
    p = _poly_trim(p)
    if p == (0,):
        return (0,)
    # Strip leading powers of t (trailing zeros at low degree)
    i = 0
    while i < len(p) and p[i] == 0:
        i += 1
    q = list(p[i:])
    if q[0] < 0:
        q = [-x for x in q]
    return tuple(q)


def format_alexander_polynomial(coeffs: Sequence[int]) -> str:
    """Format normalized Alexander polynomial coefficients as a readable string."""
    p = _poly_normalize_alexander(tuple(int(c) for c in coeffs))
    if p == (0,):
        return "0"
    terms: List[str] = []
    for deg, c in enumerate(p):
        if c == 0:
            continue
        sign = "-" if c < 0 else ("+" if terms else "")
        ac = abs(c)
        if deg == 0:
            body = str(ac)
        elif deg == 1:
            body = "t" if ac == 1 else f"{ac}*t"
        else:
            body = f"t^{deg}" if ac == 1 else f"{ac}*t^{deg}"
        if sign == "+":
            terms.append(f" + {body}")
        elif sign == "-":
            terms.append(f" - {body}" if terms else f"-{body}")
        else:
            terms.append(body)
    return "".join(terms) if terms else "0"


def _poly_matrix_det_bareiss(mat: List[List[Poly]]) -> Poly:
    """Exact fraction-free Bareiss determinant of a square matrix of integer polynomials."""
    n = len(mat)
    if n == 0:
        return (1,)
    if n == 1:
        return mat[0][0]

    M = [[row[j] for j in range(n)] for row in mat]
    sign = 1
    prev_pivot: Poly = (1,)

    for k in range(n - 1):
        # Find non-zero pivot in column k (prefer lowest degree for speed)
        piv_row = None
        best_deg = 10**9
        for r in range(k, n):
            if M[r][k] != (0,):
                deg = len(M[r][k])
                if deg < best_deg:
                    best_deg = deg
                    piv_row = r
        if piv_row is None:
            return (0,)
        if piv_row != k:
            M[k], M[piv_row] = M[piv_row], M[k]
            sign = -sign

        pivot = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = _poly_sub(_poly_mul(pivot, M[i][j]), _poly_mul(M[i][k], M[k][j]))
                M[i][j] = _poly_exact_div(num, prev_pivot)
            M[i][k] = (0,)
        prev_pivot = pivot

    det = M[n - 1][n - 1]
    if sign < 0:
        det = tuple(-c for c in det)
    return _poly_trim(det)


def alexander_polynomial_from_pd(crossings: Sequence[Crossing]) -> Poly:
    """Compute the exact normalized Alexander polynomial ``Delta_K(t)`` from a PD code.

    Uses the Wirtinger / Fox free calculus matrix over ``Z[t]``:
    For each crossing with over-arc ``x_o``, incoming under-arc ``x_in``, and
    outgoing under-arc ``x_out``:
      - Positive crossing (+1): ``(1 - t) x_o + t x_in - x_out = 0``
      - Negative crossing (-1): ``(1 - t) x_o - x_in + t x_out = 0``
    """
    if not crossings:
        return (1,)
    canon = canonicalize_pd(crossings)
    n = len(canon)
    if n == 0:
        return (1,)
    m = 2 * n
    signs = pd_crossing_signs(canon)

    # Identify the n over-arcs (maximal sequences of edges passing OVER crossings,
    # broken only at UNDER-crossings).
    # Each crossing ci receives incoming under-edge canon[ci][0] and emits outgoing under-edge canon[ci][2].
    # Thus edge e = canon[ci][2] starts a new arc!
    # Map edge e -> arc_id in 0..n-1.
    under_start_edges = {canon[ci][2] for ci in range(n)}
    edge_to_arc: Dict[int, int] = {}
    cur_arc = -1
    # Find an edge that starts an arc
    start_e = min(under_start_edges)
    for step in range(m):
        e = ((start_e - 1 + step) % m) + 1
        if e in under_start_edges:
            cur_arc += 1
        edge_to_arc[e] = cur_arc
    if cur_arc + 1 != n:
        raise ValueError(f"Expected {n} over-arcs in canonical PD code, found {cur_arc + 1}.")

    if n <= 1:
        return (1,)

    # Build (n-1) x (n-1) Alexander minor (drop last row and last column)
    mat: List[List[Poly]] = [[(0,) for _ in range(n - 1)] for _ in range(n - 1)]
    for ci in range(n - 1):
        a, b, c, d = canon[ci]
        arc_in = edge_to_arc[a]
        arc_out = edge_to_arc[c]
        arc_over = edge_to_arc[b]  # b and d belong to the same over-arc!
        sgn = signs[ci]

        # Add (1 - t) to arc_over, +t or -1 to arc_in, -1 or +t to arc_out
        if arc_over < n - 1:
            mat[ci][arc_over] = _poly_add(mat[ci][arc_over], (1, -1))
        if sgn > 0:
            if arc_in < n - 1:
                mat[ci][arc_in] = _poly_add(mat[ci][arc_in], (0, 1))
            if arc_out < n - 1:
                mat[ci][arc_out] = _poly_add(mat[ci][arc_out], (-1,))
        else:
            if arc_in < n - 1:
                mat[ci][arc_in] = _poly_add(mat[ci][arc_in], (-1,))
            if arc_out < n - 1:
                mat[ci][arc_out] = _poly_add(mat[ci][arc_out], (0, 1))

    det = _poly_matrix_det_bareiss(mat)
    return _poly_normalize_alexander(det)


# ---------------------------------------------------------------------------
# Combinatorial Reidemeister I & II simplification on PD codes
# ---------------------------------------------------------------------------

def simplify_pd(crossings: Sequence[Crossing]) -> Tuple[Crossing, ...]:
    """Apply Reidemeister I (kink removal) and Reidemeister II (bigon removal) moves
    to reduce a projected PD code before computing invariants.
    """
    cur = list(canonicalize_pd(crossings)) if crossings else []
    changed = True
    while changed and cur:
        changed = False
        # --- Reidemeister I: any crossing with two equal adjacent labels (self-loop edge) ---
        for ci, (a, b, c, d) in enumerate(cur):
            labels = (a, b, c, d)
            if len(set(labels)) < 4:
                # Self-loop edge connects two adjacent ports; the other two ports connect directly
                counts: Dict[int, int] = {}
                for x in labels:
                    counts[x] = counts.get(x, 0) + 1
                remaining = [x for x in labels if counts[x] == 1]
                cur.pop(ci)
                if len(remaining) == 2:
                    e_keep, e_drop = remaining
                    cur = [
                        tuple(e_keep if x == e_drop else x for x in cr)  # type: ignore[misc]
                        for cr in cur
                    ]
                cur = list(canonicalize_pd(cur)) if cur else []
                changed = True
                break
        if changed:
            continue

        # --- Reidemeister II: two crossings sharing an over-arc edge and an under-arc edge ---
        n = len(cur)
        if n < 2:
            break
        signs = pd_crossing_signs(cur)
        # Map edge -> list of (crossing_idx, is_over)
        e_info: Dict[int, List[Tuple[int, bool]]] = {}
        for ci, (a, b, c, d) in enumerate(cur):
            e_info.setdefault(a, []).append((ci, False))
            e_info.setdefault(c, []).append((ci, False))
            e_info.setdefault(b, []).append((ci, True))
            e_info.setdefault(d, []).append((ci, True))

        # Look for a pair of distinct crossings (i, j) with opposite signs connected by
        # BOTH an over-edge (over at i AND over at j) and an under-edge (under at i AND under at j)
        pair_over: Dict[Tuple[int, int], List[int]] = {}
        pair_under: Dict[Tuple[int, int], List[int]] = {}
        for e, infos in e_info.items():
            (c1, o1), (c2, o2) = infos
            if c1 == c2:
                continue
            key = (min(c1, c2), max(c1, c2))
            if o1 and o2:
                pair_over.setdefault(key, []).append(e)
            elif (not o1) and (not o2):
                pair_under.setdefault(key, []).append(e)

        r2_pair = None
        for key in pair_over:
            if key in pair_under:
                ci, cj = key
                if signs[ci] == -signs[cj]:
                    e_ov = pair_over[key][0]
                    e_un = pair_under[key][0]
                    # Verify they bound a 2-gon (adjacent ports on the same side at both ci and cj!)
                    cr_i = cur[ci]
                    cr_j = cur[cj]
                    p_ov_i, p_un_i = cr_i.index(e_ov), cr_i.index(e_un)
                    p_ov_j, p_un_j = cr_j.index(e_ov), cr_j.index(e_un)
                    # In a bigon, going CCW from p_un to p_ov at one crossing corresponds to CW at the other
                    d_i = (p_ov_i - p_un_i) % 4
                    d_j = (p_ov_j - p_un_j) % 4
                    if (d_i == 1 and d_j == 3) or (d_i == 3 and d_j == 1):
                        r2_pair = (ci, cj, e_ov, e_un)
                        break

        if r2_pair is not None:
            ci, cj, e_ov, e_un = r2_pair
            cr_i = cur[ci]
            cr_j = cur[cj]
            # The other ends of the over-strand at ci and cj get merged;
            # the other ends of the under-strand at ci and cj get merged!
            ov_other_i = cr_i[(cr_i.index(e_ov) + 2) % 4]
            ov_other_j = cr_j[(cr_j.index(e_ov) + 2) % 4]
            un_other_i = cr_i[(cr_i.index(e_un) + 2) % 4]
            un_other_j = cr_j[(cr_j.index(e_un) + 2) % 4]

            # Remove ci and cj (higher index first)
            for idx_rem in sorted((ci, cj), reverse=True):
                cur.pop(idx_rem)
            if not cur:
                break

            # Union-find merge (ov_other_i <-> ov_other_j) and (un_other_i <-> un_other_j)
            rep: Dict[int, int] = {}

            def find(x: int) -> int:
                while rep.get(x, x) != x:
                    x = rep[x]
                return x

            def merge(x: int, y: int) -> None:
                rx, ry = find(x), find(y)
                if rx != ry:
                    rep[ry] = rx

            merge(ov_other_i, ov_other_j)
            merge(un_other_i, un_other_j)
            cur = [tuple(find(x) for x in cr) for cr in cur]  # type: ignore[misc]
            cur = list(canonicalize_pd(cur))
            changed = True

    return tuple(cur)


# ---------------------------------------------------------------------------
# 3D closed polygon -> generic 2D projection -> PD code
# ---------------------------------------------------------------------------

def _orthonormal_basis_from_dir(view_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_axis = view_dir / np.linalg.norm(view_dir)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return x_axis, y_axis, z_axis


def polygon_to_pd(
    points: np.ndarray,
    view_dir: Optional[np.ndarray] = None,
    simplify: bool = True,
) -> Tuple[Crossing, ...]:
    """Project a closed 3D polygon onto a generic plane and extract its canonical PD code.

    Automatically perturbs the projection direction if any degeneracy (vertex on edge,
    triple intersection, or nearly grazing crossing) is detected.
    """
    P = np.asarray(points, dtype=np.float64)
    if len(P) >= 2 and np.linalg.norm(P[-1] - P[0]) < 1e-10:
        P = P[:-1]

    # Candidate viewing directions: user-specified first, then z-axis, then deterministic generic directions
    candidates: List[np.ndarray] = []
    if view_dir is not None:
        candidates.append(np.asarray(view_dir, dtype=np.float64))
    candidates.extend([
        np.array([0.0, 0.0, 1.0]),
        np.array([0.137, 0.281, 0.950]),
        np.array([0.412, -0.573, 0.708]),
        np.array([-0.631, 0.319, 0.707]),
        np.array([0.789, 0.432, -0.437]),
        np.array([-0.219, -0.841, 0.495]),
        np.array([0.923, -0.171, 0.345]),
    ])

    for vdir in candidates:
        res = _try_project_to_pd(P, vdir)
        if res is not None:
            return simplify_pd(res) if simplify else res

    # Fallback: deterministic pseudo-random viewing directions
    rng = np.random.default_rng(42)
    for _ in range(25):
        vdir = rng.normal(size=3)
        if np.linalg.norm(vdir) < 1e-6:
            continue
        res = _try_project_to_pd(P, vdir)
        if res is not None:
            return simplify_pd(res) if simplify else res

    raise RuntimeError("Could not find a non-degenerate planar projection for 3D polygon.")


def _try_project_to_pd(P: np.ndarray, view_dir: np.ndarray) -> Optional[Tuple[Crossing, ...]]:
    """Attempt to extract a PD code from projection along ``view_dir``; return None if degenerate."""
    n = len(P)
    ex, ey, ez = _orthonormal_basis_from_dir(view_dir)
    # Right-handed frame (ex, ey, ez): looking down from +ez onto (ex, ey) plane
    xy = np.column_stack([P @ ex, P @ ey])
    z = P @ ez

    xy_next = np.roll(xy, -1, axis=0)
    dxy = xy_next - xy
    z_next = np.roll(z, -1)
    dz = z_next - z

    # Bounding boxes for fast pair filtering
    xmin = np.minimum(xy[:, 0], xy_next[:, 0])
    xmax = np.maximum(xy[:, 0], xy_next[:, 0])
    ymin = np.minimum(xy[:, 1], xy_next[:, 1])
    ymax = np.maximum(xy[:, 1], xy_next[:, 1])

    # Collect crossings: list of dicts
    # Each crossing occurs between segment i at parameter s in (0, 1) and segment j at parameter t in (0, 1)
    eps_end = 1e-7
    crossings_raw: List[Tuple[int, float, int, float, float, float]] = []
    # (i, s, j, t, z_i - z_j, cross_2d(dxy_i, dxy_j))

    for i in range(n):
        dix, diy = dxy[i, 0], dxy[i, 1]
        xi, yi = xy[i, 0], xy[i, 1]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if xmax[i] < xmin[j] or xmax[j] < xmin[i] or ymax[i] < ymin[j] or ymax[j] < ymin[i]:
                continue
            djx, djy = dxy[j, 0], dxy[j, 1]
            rx = xy[j, 0] - xi
            ry = xy[j, 1] - yi
            denom = dix * djy - diy * djx
            if abs(denom) < 1e-12:
                # Reject degenerate collinear overlapping projections so another view is tried
                seg_i_len2 = dix * dix + diy * diy
                if seg_i_len2 > 1e-24 and abs(rx * diy - ry * dix) < 1e-9 * np.sqrt(seg_i_len2):
                    # Project endpoints of segment j onto segment i's parameter line
                    t0 = (rx * dix + ry * diy) / seg_i_len2
                    t1 = ((rx + djx) * dix + (ry + djy) * diy) / seg_i_len2
                    if max(t0, t1) >= -eps_end and min(t0, t1) <= 1.0 + eps_end:
                        return None
                continue
            s = (rx * djy - ry * djx) / denom
            t = (rx * diy - ry * dix) / denom
            if -eps_end <= s <= 1.0 + eps_end and -eps_end <= t <= 1.0 + eps_end:
                # Reject grazing/vertex intersections
                if s <= eps_end or s >= 1.0 - eps_end or t <= eps_end or t >= 1.0 - eps_end:
                    return None
                zi = z[i] + s * dz[i]
                zj = z[j] + t * dz[j]
                if abs(zi - zj) < 1e-10:
                    return None
                crossings_raw.append((i, s, j, t, zi - zj, denom))

    nc = len(crossings_raw)
    if nc == 0:
        return ()

    # Order all 2*nc crossing visits around the knot by (seg_idx, param)
    # Each crossing k has two visits: one on segment i at param s, one on segment j at param t
    visits: List[Tuple[int, float, int, bool]] = []  # (seg, param, crossing_idx, is_over)
    for k, (i, s, j, t, dz_ij, _denom) in enumerate(crossings_raw):
        i_over = dz_ij > 0.0
        visits.append((i, s, k, i_over))
        visits.append((j, t, k, not i_over))

    visits.sort(key=lambda v: (v[0], v[1]))
    # Check for triple intersections (coincident params on same segment)
    for idx in range(len(visits) - 1):
        if visits[idx][0] == visits[idx + 1][0] and abs(visits[idx][1] - visits[idx + 1][1]) < 1e-7:
            return None

    m = 2 * nc
    # Edge label e = (idx + 1) enters visit `idx` and edge ((idx + 1) % m) + 1 leaves visit `idx`!
    # Record incoming and outgoing edges for over-strand and under-strand at each crossing k
    under_edges: List[Optional[Tuple[int, int]]] = [None] * nc
    over_edges: List[Optional[Tuple[int, int]]] = [None] * nc
    for idx, (_, _, k, is_over) in enumerate(visits):
        e_in = idx + 1
        e_out = ((idx + 1) % m) + 1
        if is_over:
            over_edges[k] = (e_in, e_out)
        else:
            under_edges[k] = (e_in, e_out)

    pd_list: List[Crossing] = []
    for k, (_i, _s, _j, _t, dz_ij, denom) in enumerate(crossings_raw):
        u_in, u_out = under_edges[k]  # type: ignore[misc]
        o_in, o_out = over_edges[k]   # type: ignore[misc]
        # Compute right-handedness of (over_dir x under_dir) in 2D:
        # denom = cross(dxy_i, dxy_j).
        # If i is over (dz_ij > 0): cross(over, under) = denom.
        # If j is over (dz_ij < 0): cross(over, under) = -denom.
        over_cross_under = denom if dz_ij > 0.0 else -denom
        # CCW order around crossing starting at incoming under-strand (u_in):
        # Positive crossing (over x under > 0): (u_in, o_out, u_out, o_in).
        # Negative crossing (over x under < 0): (u_in, o_in, u_out, o_out).
        if over_cross_under > 0.0:
            pd_list.append((u_in, o_out, u_out, o_in))
        else:
            pd_list.append((u_in, o_in, u_out, o_out))

    try:
        return canonicalize_pd(pd_list)
    except Exception:
        return None


def alexander_polynomial_from_polygon(points: np.ndarray) -> Poly:
    """Compute the exact normalized Alexander polynomial directly from a 3D closed polygon."""
    pd = polygon_to_pd(points, simplify=True)
    return alexander_polynomial_from_pd(pd)


# ---------------------------------------------------------------------------
# Exact analytical 3D Gauss writhe (Klenin & Langowski 2000, Method 1a)
# ---------------------------------------------------------------------------

def gauss_writhe(points: np.ndarray) -> float:
    """Compute exact 3D Gauss writhe of a closed polygon using Klenin-Langowski solid angles."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) >= 2 and np.linalg.norm(P[-1] - P[0]) < 1e-10:
        P = P[:-1]
    n = len(P)
    P_next = np.roll(P, -1, axis=0)

    # Vectorized over all non-adjacent pairs i < j
    r1 = P[:, None, :]          # (N, 1, 3)
    r2 = P_next[:, None, :]     # (N, 1, 3)
    r3 = P[None, :, :]          # (1, N, 3)
    r4 = P_next[None, :, :]     # (1, N, 3)

    r13 = r3 - r1
    r14 = r4 - r1
    r24 = r4 - r2
    r23 = r3 - r2
    r12 = r2 - r1
    r34 = r4 - r3

    n1 = np.cross(r13, r14)
    n2 = np.cross(r14, r24)
    n3 = np.cross(r24, r23)
    n4 = np.cross(r23, r13)

    def safe_norm(v: np.ndarray) -> np.ndarray:
        nm = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.where(nm > 1e-15, v / np.where(nm > 1e-15, nm, 1.0), 0.0)

    u1, u2, u3, u4 = safe_norm(n1), safe_norm(n2), safe_norm(n3), safe_norm(n4)

    def safe_asin(x: np.ndarray) -> np.ndarray:
        return np.arcsin(np.clip(x, -1.0, 1.0))

    omega_star = (
        safe_asin(np.sum(u1 * u2, axis=-1))
        + safe_asin(np.sum(u2 * u3, axis=-1))
        + safe_asin(np.sum(u3 * u4, axis=-1))
        + safe_asin(np.sum(u4 * u1, axis=-1))
    )
    triple = np.sum(np.cross(r34, r12) * r13, axis=-1)
    omega = omega_star * np.sign(triple)

    # Mask to non-adjacent upper-triangular pairs (cyclic distance >= 2)
    mask = np.triu(np.ones((n, n), dtype=bool), k=2)
    mask[0, n - 1] = False
    return float(np.sum(omega[mask]) / (2.0 * np.pi))


# ---------------------------------------------------------------------------
# Biophysical clearance / Gonzalez-Maddocks tube thickness & ropelength
# ---------------------------------------------------------------------------

def min_nonlocal_distance(
    points: np.ndarray,
    exclude_arclength: Optional[float] = None,
    exclude_fraction: float = 0.0,
) -> float:
    """Compute the Gonzalez-Maddocks global tube diameter ``2 * R_tube`` of a closed 3D curve.

    Uses the exact tangent-point diameter formula (Gonzalez & Maddocks 1999):

        D_tp(x_i, x_j) = ||x_j - x_i||^2 / ||(x_j - x_i) x t_hat_i||

    Properties:
    - Equals ``2 * R`` identically for every pair on a circle of radius ``R``.
    - Approaches ``2 / kappa(x_i)`` (twice the local radius of curvature) as ``x_j -> x_i``.
    - Equals the exact Euclidean strand-strand separation ``d`` wherever two non-local
      strands pass closest to one another.

    Thus ``min_{i != j} D_tp(x_i, x_j)`` is the exact largest diameter of a
    non-self-overlapping circular tube (such as B-DNA of diameter 2.0 nm) that
    fits along the curve without local kinking or non-local steric overlap.

    If ``exclude_arclength`` or ``exclude_fraction > 0`` is specified, pairs within
    that intrinsic arc-length cutoff are additionally excluded (measuring purely
    non-local strand-strand separation).
    """
    P = np.asarray(points, dtype=np.float64)
    if len(P) >= 2 and np.linalg.norm(P[-1] - P[0]) < 1e-10:
        P = P[:-1]
    n = len(P)
    if n < 4:
        return 0.0

    # Centered unit tangents at each vertex
    tang = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    t_norm = np.linalg.norm(tang, axis=1, keepdims=True)
    t_hat = tang / np.maximum(t_norm, 1e-15)

    diff = P[None, :, :] - P[:, None, :]              # v_ij = x_j - x_i, shape (N, N, 3)
    r2 = np.sum(diff * diff, axis=2)                  # (N, N)
    cross_norm = np.linalg.norm(np.cross(diff, t_hat[:, None, :]), axis=2)

    # Tangent-point diameter D_tp(i, j) = r^2 / ||v x t_hat_i||
    valid = cross_norm > 1e-12 * np.sqrt(np.maximum(r2, 1e-24))
    np.fill_diagonal(valid, False)

    if exclude_arclength is not None or exclude_fraction > 0.0:
        ell = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
        L = float(np.sum(ell))
        cum = np.concatenate([[0.0], np.cumsum(ell[:-1])])
        s_diff = np.abs(cum[:, None] - cum[None, :])
        d_geo = np.minimum(s_diff, L - s_diff)
        cutoff = float(exclude_arclength) if exclude_arclength is not None else float(exclude_fraction) * L
        valid &= d_geo > cutoff

    if not np.any(valid):
        return float(np.max(np.sqrt(r2)))

    d_tp = np.where(valid, r2 / np.where(valid, cross_norm, 1.0), np.inf)
    return float(np.min(d_tp))


def ropelength_estimate(points: np.ndarray) -> float:
    """Compute dimensionless ropelength ``L / R_tube = 2 * L / D_tube`` of a closed 3D curve.

    For a round circle this equals ``2*pi ≈ 6.283``; for an ideal trefoil ``~32.7-36``.
    """
    P = np.asarray(points, dtype=np.float64)
    if len(P) >= 2 and np.linalg.norm(P[-1] - P[0]) < 1e-10:
        P = P[:-1]
    L = float(np.sum(np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)))
    d_tube = min_nonlocal_distance(P)
    if d_tube <= 1e-12:
        return float("inf")
    return 2.0 * L / d_tube
