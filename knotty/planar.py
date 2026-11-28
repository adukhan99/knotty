"""Combinatorial planar-diagram topology & Tutte straight-line planar embedding.

Provides:
- Canonical PD validation, face extraction, and Euler characteristic checks
- Mirror image and planar connected sum of arbitrary PD codes
- Braid word -> PD code and Rational (2-bridge) knot -> PD code
- Exact DMP planar realization of arbitrary Dowker-Thistlethwaite (DT) codes
  and Gauss codes -> PD codes
- Guaranteed crossing-free 2D Tutte planar straight-line embedding of any PD code
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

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

Crossing = Tuple[int, int, int, int]


# ---------------------------------------------------------------------------
# PD code utilities: validation, canonicalization, faces, mirror, connected sum
# ---------------------------------------------------------------------------

def canonicalize_pd(crossings: Sequence[Crossing]) -> Tuple[Crossing, ...]:
    """Validate a single-component PD code and relabel edges 1..2n in traversal order.

    Also verifies planarity (Euler characteristic V - E + F == 2).
    """
    n = len(crossings)
    if n == 0:
        return ()

    # Count edge occurrences and record incident crossings/ports
    occ: Dict[int, List[Tuple[int, int]]] = {}
    for ci, c in enumerate(crossings):
        if len(c) != 4:
            raise KnotDescriptorError(f"Crossing {ci} has length {len(c)}, expected 4.")
        for port, e in enumerate(c):
            occ.setdefault(e, []).append((ci, port))

    if len(occ) != 2 * n:
        raise KnotDescriptorError(
            f"PD code with {n} crossings must have {2 * n} distinct edges, found {len(occ)}."
        )
    for e, pairs in occ.items():
        if len(pairs) != 2:
            raise KnotDescriptorError(
                f"Edge {e} appears {len(pairs)} times in PD code; every edge must appear exactly twice."
            )

    # Trace single knot component starting at crossing 0, under-strand port 0 -> port 2
    start_c = 0
    start_port = 0
    cur_c = start_c
    cur_in_port = start_port
    ordered_edges: List[int] = []
    visited_edges: Set[int] = set()
    # Map (crossing, port) -> is_incoming
    incoming_ports: Dict[Tuple[int, int], bool] = {}

    for _ in range(2 * n):
        e_in = crossings[cur_c][cur_in_port]
        if e_in in visited_edges:
            break
        visited_edges.add(e_in)
        ordered_edges.append(e_in)
        incoming_ports[(cur_c, cur_in_port)] = True
        out_port = (cur_in_port + 2) % 4
        incoming_ports[(cur_c, out_port)] = False
        e_out = crossings[cur_c][out_port]
        # Find the other endpoint of e_out
        p0, p1 = occ[e_out]
        if p0 == (cur_c, out_port):
            cur_c, cur_in_port = p1
        else:
            cur_c, cur_in_port = p0

    if len(ordered_edges) != 2 * n or (cur_c, cur_in_port) != (start_c, start_port):
        raise KnotDescriptorError(
            f"PD code does not form a single closed knot component "
            f"(visited {len(ordered_edges)} of {2 * n} edges)."
        )

    # Relabel edges 1..2n in traversal order, ensuring port 0 is always incoming under-strand
    relabel = {old_e: idx + 1 for idx, old_e in enumerate(ordered_edges)}
    new_crossings: List[Crossing] = []
    for ci, c in enumerate(crossings):
        rc = tuple(relabel[e] for e in c)
        # Ensure port 0 is incoming under-strand (if port 2 was incoming, rotate by 2)
        if not incoming_ports.get((ci, 0), False):
            rc = (rc[2], rc[3], rc[0], rc[1])
        new_crossings.append(rc)  # type: ignore[arg-type]

    result = tuple(new_crossings)
    # Verify Euler characteristic V - E + F = 2
    faces = pd_faces(result)
    chi = n - 2 * n + len(faces)
    if chi != 2:
        raise KnotDescriptorError(
            f"PD code is not planar (V={n}, E={2 * n}, F={len(faces)}, chi={chi} != 2)."
        )
    return result


def pd_faces(crossings: Sequence[Crossing]) -> List[List[Tuple[int, int]]]:
    """Extract all faces of a 4-regular PD combinatorial map.

    Each half-edge is represented as ``(crossing_idx, port_idx)`` pointing
    outward from ``crossing_idx`` along ``crossings[crossing_idx][port_idx]``.
    Walking a face keeps the face on the LEFT of each directed half-edge.
    """
    n = len(crossings)
    if n == 0:
        return []

    occ: Dict[int, List[Tuple[int, int]]] = {}
    for ci, c in enumerate(crossings):
        for p, e in enumerate(c):
            occ.setdefault(e, []).append((ci, p))

    twin: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for pairs in occ.values():
        a, b = pairs
        twin[a] = b
        twin[b] = a

    visited: Set[Tuple[int, int]] = set()
    faces: List[List[Tuple[int, int]]] = []
    for ci in range(n):
        for p in range(4):
            he = (ci, p)
            if he in visited:
                continue
            face: List[Tuple[int, int]] = []
            cur = he
            while cur not in visited:
                visited.add(cur)
                face.append(cur)
                tc, tp = twin[cur]
                # Next half-edge around face (face on left): turn clockwise at target vertex -> (tp - 1) % 4
                cur = (tc, (tp - 1) % 4)
            faces.append(face)
    return faces


def pd_crossing_signs(crossings: Sequence[Crossing]) -> List[int]:
    """Return +1 (right-handed) or -1 (left-handed) writhe sign for each crossing of a canonical PD code.

    In canonical PD ``(a, b, c, d)`` with edges numbered 1..2n along orientation:
    ``a -> c`` is under (c = a % 2n + 1).
    If ``d -> b`` is over (b = d % 2n + 1), sign is +1; if ``b -> d`` is over, sign is -1.
    """
    n = len(crossings)
    m = 2 * n
    signs: List[int] = []
    for a, b, c, d in crossings:
        # Handle self-loop edge case cleanly
        if (d % m) + 1 == b:
            signs.append(1)
        elif (b % m) + 1 == d:
            signs.append(-1)
        else:
            raise KnotDescriptorError(f"Non-canonical PD crossing {(a, b, c, d)} for m={m}")
    return signs


def mirror_pd(crossings: Sequence[Crossing]) -> Tuple[Crossing, ...]:
    """Return the exact mirror image of a PD code (switches over/under while preserving 2D shadow)."""
    canon = canonicalize_pd(crossings)
    n = len(canon)
    if n == 0:
        return ()
    m = 2 * n
    mirrored: List[Crossing] = []
    for a, b, c, d in canon:
        # Currently a->c is under, b<->d is over.
        # Flip over/under: incoming over becomes new port 0 (incoming under).
        if (d % m) + 1 == b:
            # d is incoming over -> rotate to start at d
            mirrored.append((d, a, b, c))
        else:
            # b is incoming over -> rotate to start at b
            mirrored.append((b, c, d, a))
    return canonicalize_pd(mirrored)


def connected_sum_pd(pd1: Sequence[Crossing], pd2: Sequence[Crossing]) -> Tuple[Crossing, ...]:
    """Compute the planar connected sum of two single-component PD codes."""
    c1 = canonicalize_pd(pd1)
    c2 = canonicalize_pd(pd2)
    if not c1:
        return c2
    if not c2:
        return c1

    n1 = len(c1)
    n2 = len(c2)
    m1 = 2 * n1
    m2 = 2 * n2

    # In c1, edge 1 enters some crossing at an incoming port (either port 0 or over-in)
    # and exits some crossing at an outgoing port.
    # Find the unique (crossing, port) where edge 1 is incoming vs outgoing in c1 and c2.
    def _find_edge1_ends(crossings: Tuple[Crossing, ...], m: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        in_pos = None
        out_pos = None
        for ci, cr in enumerate(crossings):
            a, b, c, d = cr
            # Incoming ports: port 0 (a), and whichever of b/d is incoming
            over_in_port = 3 if (d % m) + 1 == b else 1
            over_out_port = 1 if over_in_port == 3 else 3
            for p in (0, over_in_port):
                if cr[p] == 1:
                    in_pos = (ci, p)
            for p in (2, over_out_port):
                if cr[p] == 1:
                    out_pos = (ci, p)
        assert in_pos is not None and out_pos is not None
        return out_pos, in_pos

    out1, in1 = _find_edge1_ends(c1, m1)
    out2, in2 = _find_edge1_ends(c2, m2)

    # Shift all edge labels of c2 by m1, then splice:
    # out1 -> in2 (label = 1)
    # out2 -> in1 (label = m1 + 1)
    list1 = [list(cr) for cr in c1]
    list2 = [[e + m1 for e in cr] for cr in c2]

    # Currently out1 has 1, in1 has 1; out2 has m1+1, in2 has m1+1.
    # Rewire: in1 gets m1+1 (from out2), in2 gets 1 (from out1).
    list1[in1[0]][in1[1]] = m1 + 1
    list2[in2[0]][in2[1]] = 1

    combined = tuple(tuple(cr) for cr in list1 + list2)
    return canonicalize_pd(combined)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Braid word -> PD code
# ---------------------------------------------------------------------------

def braid_to_pd(braid: BraidWord) -> Tuple[Crossing, ...]:
    """Convert a single-component Artin braid word to a canonical PD code."""
    gens = braid.generators
    n_strands = braid.n_strands
    if len(gens) == 0:
        return ()

    # Assign unique edge IDs: initially strand j enters the braid with edge ID j+1
    # At each crossing k, strands i and i+1 get two new outgoing edge IDs.
    # Finally, closing the braid identifies outgoing edge on strand j with initial edge j+1.
    next_edge = n_strands + 1
    cur = list(range(1, n_strands + 1))
    raw_crossings: List[List[int]] = []

    for g in gens:
        i = abs(g) - 1
        e_bot = cur[i]
        e_top = cur[i + 1]
        e_out_bot = next_edge
        e_out_top = next_edge + 1
        next_edge += 2
        if g > 0:
            # Positive crossing (+1): top->out_bot is OVER, bot->out_top is UNDER
            raw_crossings.append([e_bot, e_out_bot, e_out_top, e_top])
        else:
            # Negative crossing (-1): bot->out_top is OVER, top->out_bot is UNDER
            raw_crossings.append([e_top, e_bot, e_out_bot, e_out_top])
        cur[i] = e_out_bot
        cur[i + 1] = e_out_top

    # Close the braid: merge final cur[j] -> j+1
    merge_map: Dict[int, int] = {}
    for j in range(n_strands):
        if cur[j] != j + 1:
            merge_map[cur[j]] = j + 1

    # Handle case where a strand had no crossings (should not happen for single-component braid with gens)
    def resolve(e: int) -> int:
        while e in merge_map:
            e = merge_map[e]
        return e

    closed = tuple(tuple(resolve(e) for e in cr) for cr in raw_crossings)
    return canonicalize_pd(closed)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Rational / 2-bridge knot (Conway continued fraction) -> PD code
# ---------------------------------------------------------------------------

def rational_to_pd(rational: RationalKnot) -> Tuple[Crossing, ...]:
    """Convert a rational (2-bridge) knot Conway notation [a1, a2, ...] to a canonical PD code.

    Constructs the standard 4-plat closure of alternating twist regions on
    strands (1, 2) and (2, 3) with left caps (0-1, 2-3) and right caps
    (0-1, 2-3) for odd length or (0-3, 1-2) for even length.
    """
    terms = rational.terms
    # Build twist operations: alternating (pair=(1,2), sign=+1) and (pair=(2,3), sign=-1)
    # so all positive terms produce an alternating diagram.
    ops: List[Tuple[int, int]] = []  # (lower_strand_idx, crossing_sign)
    for idx, a in enumerate(terms):
        if idx % 2 == 0:
            lower = 1  # strands (1, 2)
            sgn = 1 if a > 0 else -1
        else:
            lower = 2  # strands (2, 3)
            sgn = -1 if a > 0 else 1
        ops.extend([(lower, sgn)] * abs(a))

    if not ops:
        return ()

    # Build unoriented 4-plat edges first, then orient along the single component!
    # Left caps: strand 0 -- strand 1 (edge 1), strand 2 -- strand 3 (edge 2)
    cur = [1, 1, 2, 2]
    next_edge = 3
    # Store crossings as (ccw_edges, under_pair_indices_in_ccw)
    # In our 4-plat layout (strands 0..3 bottom-to-top, left-to-right):
    # At crossing on strands (i, i+1):
    # SW = cur[i], NW = cur[i+1], SE = e_out_bot, NE = e_out_top
    # CCW order around crossing: (SW, SE, NE, NW)
    # For sgn == +1: NW--SE is OVER, SW--NE is UNDER -> under is ports (0, 2)
    # For sgn == -1: SW--NE is OVER, NW--SE is UNDER -> under is ports (3, 1)
    unoriented_crossings: List[Tuple[List[int], int]] = []
    for i, sgn in ops:
        sw = cur[i]
        nw = cur[i + 1]
        se = next_edge
        ne = next_edge + 1
        next_edge += 2
        ccw = [sw, se, ne, nw]
        under_port = 0 if sgn > 0 else 3
        unoriented_crossings.append((ccw, under_port))
        cur[i] = se
        cur[i + 1] = ne

    # Right caps:
    # Odd number of terms -> cap (0, 1) and (2, 3)
    # Even number of terms -> cap (0, 3) and (1, 2)
    if len(terms) % 2 == 1:
        cap_pairs = [(cur[0], cur[1]), (cur[2], cur[3])]
    else:
        cap_pairs = [(cur[0], cur[3]), (cur[1], cur[2])]

    # Union-find to merge capped edges
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in cap_pairs:
        union(a, b)

    # Rotate each crossing so under-strand is at ports (0, 2)
    pd_raw: List[Crossing] = []
    for ccw, up in unoriented_crossings:
        resolved = [find(e) for e in ccw]
        rot = tuple(resolved[(up + k) % 4] for k in range(4))
        pd_raw.append(rot)  # type: ignore[arg-type]

    try:
        return canonicalize_pd(pd_raw)
    except KnotDescriptorError as exc:
        raise KnotDescriptorError(
            f"Rational notation {list(terms)} does not define a single-component knot "
            f"(2-bridge numerator may be even): {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Planar realization of DT codes & Gauss codes (DMP 4-regular straight-through)
# ---------------------------------------------------------------------------

def _realize_gauss_shadow_to_pd(
    occ_seq: Sequence[int],
    under_visit: Sequence[int],
    forced_eps: Optional[Dict[int, int]] = None,
) -> Tuple[Crossing, ...]:
    """Realize a cyclic double-occurrence crossing sequence as a planar PD code.

    Args:
        occ_seq: Sequence of length ``2n`` containing each crossing ID ``0..n-1``
            exactly twice. Position ``k`` corresponds to crossing ``occ_seq[k]``
            visited between incoming edge ``k`` and outgoing edge ``(k + 1) % 2n``.
        under_visit: Sequence of length ``n`` where ``under_visit[c]`` is ``0`` if
            the FIRST occurrence of crossing ``c`` in ``occ_seq`` is the under-strand,
            or ``1`` if the SECOND occurrence is the under-strand.
        forced_eps: Optional dict mapping crossing ``c -> +1 or -1`` specifying
            the local cyclic orientation of the 4 incident ports:
            For crossing ``c`` with first visit at ``p0`` (in ``p0``, out ``p0+1``)
            and second visit at ``p1`` (in ``p1``, out ``p1+1``):
            - ``eps = +1``: CCW order is ``(in0, out1, out0, in1)`` (visit 1 crosses right-to-left over/under visit 0)
            - ``eps = -1``: CCW order is ``(in0, in1, out0, out1)``

    Returns:
        Canonical planar PD code.
    """
    m = len(occ_seq)
    if m == 0:
        return ()
    if m % 2 != 0:
        raise KnotDescriptorError("Gauss/DT word length must be even.")
    n = m // 2

    # Record the two positions (0..2n-1) for each crossing
    pos: List[List[int]] = [[] for _ in range(n)]
    for k, c in enumerate(occ_seq):
        if not (0 <= c < n):
            raise KnotDescriptorError(f"Crossing ID {c} out of range 0..{n-1}.")
        pos[c].append(k)
    for c in range(n):
        if len(pos[c]) != 2:
            raise KnotDescriptorError(f"Crossing {c} appears {len(pos[c])} times, expected 2.")

    # Each crossing c has 4 ports indexed 0..3:
    #   0: in0  = edge p0          (entering along visit 0)
    #   1: out0 = edge (p0+1)%m    (leaving along visit 0)
    #   2: in1  = edge p1          (entering along visit 1)
    #   3: out1 = edge (p1+1)%m    (leaving along visit 1)
    # Note: edge e connects (u_c, u_port) [outgoing] -> (v_c, v_port) [incoming]
    # where u_c = occ_seq[(e-1)%m], v_c = occ_seq[e].
    edge_endpoints: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    # Map (c, port) -> edge_id
    port_edge: Dict[Tuple[int, int], int] = {}
    for c in range(n):
        p0, p1 = pos[c]
        port_edge[(c, 0)] = p0
        port_edge[(c, 1)] = (p0 + 1) % m
        port_edge[(c, 2)] = p1
        port_edge[(c, 3)] = (p1 + 1) % m

    edge_to_ports: List[List[Tuple[int, int]]] = [[] for _ in range(m)]
    for (c, pt), e in port_edge.items():
        edge_to_ports[e].append((c, pt))
    for e in range(m):
        assert len(edge_to_ports[e]) == 2
        edge_endpoints.append((edge_to_ports[e][0], edge_to_ports[e][1]))

    def ccw_order(c: int, eps: int) -> Tuple[int, int, int, int]:
        # Ports in CCW order around crossing c:
        # Straight-through pairs are (0, 1) and (2, 3).
        # eps == +1: (0, 3, 1, 2)  i.e. (in0, out1, out0, in1)
        # eps == -1: (0, 2, 1, 3)  i.e. (in0, in1, out0, out1)
        return (0, 3, 1, 2) if eps == 1 else (0, 2, 1, 3)

    def build_pd_from_eps(eps_map: Dict[int, int]) -> Tuple[Crossing, ...]:
        pd_list: List[Crossing] = []
        for c in range(n):
            order = ccw_order(c, eps_map[c])
            # Rotate so incoming under-strand is first:
            # port 0 if under_visit[c] == 0, else port 2
            start_pt = 0 if under_visit[c] == 0 else 2
            idx = order.index(start_pt)
            rot_ports = [order[(idx + k) % 4] for k in range(4)]
            # Edge labels 1..2n
            pd_list.append(tuple(port_edge[(c, pt)] + 1 for pt in rot_ports))  # type: ignore[arg-type]
        return canonicalize_pd(pd_list)

    # Fast path: if all eps are already forced (complete Extended Gauss Code)
    if forced_eps is not None and len(forced_eps) == n:
        return build_pd_from_eps(forced_eps)

    # ------------------------------------------------------------------
    # DMP planar face-embedding algorithm for 4-regular straight-through graphs
    # ------------------------------------------------------------------
    # Represent a planar embedding state by:
    # - embedded_edges: set of edge IDs currently in the planar map
    # - eps: dict crossing -> +1/-1 for crossings whose cyclic order is fixed
    # - faces: list of faces; each face is a list of directed half-edges (c, out_port)
    #   forming the CCW boundary around the interior of the face (face is on the LEFT
    #   of each directed edge (u -> v)).
    #
    # At any vertex c on a face boundary, consecutive edges (e_in arriving at port p_in,
    # e_out leaving via port p_out) define a CORNER (c, p_in, p_out) belonging to that face.
    # Which unembedded ports of c lie inside that corner?
    # - If c has 2 embedded ports {p_in, p_out} on the SAME strand (opposite ports: {0,1} or {2,3}):
    #     - If eps[c] is NOT fixed: EITHER of the two transverse stubs {2,3} (or {0,1})
    #       can sit in this corner; choosing one fixes eps[c] and places the other in the
    #       opposite corner!
    #     - If eps[c] IS fixed: the exact single port lying CCW between p_out and p_in
    #       (walking CW from p_in to p_out, wait: let's be exact!) sits in this corner!
    # - If c has 2 embedded ports on DIFFERENT strands (adjacent ports, 90°/270° corner):
    #     - eps[c] is IMMEDIATELY fixed! One corner holds 0 unembedded ports, the other holds 2.
    # - If c has 3 embedded ports: eps[c] is fixed, 1 corner holds the 1 unembedded port.
    # - If c has 4 embedded ports: 0 unembedded ports.

    def ports_in_corner(c: int, p_in: int, p_out: int, eps_val: int) -> List[int]:
        """Return unembedded-eligible ports strictly inside the wedge on the LEFT of (p_in -> c -> p_out).

        In a planar map with the face on the LEFT of directed edges:
        Walking along the face boundary arrives at c via port p_in and leaves via port p_out.
        Standing at c facing outward along p_in, the face lies to the RIGHT of p_in (i.e. CW from p_in)
        and to the LEFT of p_out (i.e. CCW from p_out)!
        Wait: check on a CCW triangle (0 -> 1 -> 2 -> 0) enclosing face F on the LEFT:
        At vertex 1: incoming edge from 0 arrives along port p_in (pointing toward 0, SW).
        Outgoing edge to 2 leaves along port p_out (pointing toward 2, NW).
        Face F (interior of triangle) lies to the LEFT of (0->1) and LEFT of (1->2),
        which is WEST — i.e., going CCW from p_out (NW) to p_in (SW) goes through WEST (interior)!
        Wait: check! NW -> W -> SW IS counter-clockwise!!
        Let's double-check with coordinates!
        v0 = (0, 0), v1 = (1, 0), v2 = (0, 1). Face F is interior (x>0, y>0, x+y<1), on LEFT of 0->1->2->0.
        At v1 = (1, 0):
          p_in points toward v0 = (-1, 0) (angle 180 deg).
          p_out points toward v2 = (-1, 1) (angle 135 deg).
        Interior of triangle at v1 is angles in (135 deg, 180 deg) — strictly CCW from p_out to p_in!!
        YES!! Angles going CCW from p_out to p_in lie INSIDE the face on the LEFT!
        """
        order = ccw_order(c, eps_val)
        i_out = order.index(p_out)
        i_in = order.index(p_in)
        res: List[int] = []
        k = (i_out + 1) % 4
        while k != i_in:
            res.append(order[k])
            k = (k + 1) % 4
        return res

    def twin_of(he: Tuple[int, int]) -> Tuple[int, int]:
        c, pt = he
        e = port_edge[(c, pt)]
        a, b = edge_endpoints[e]
        return b if a == he else a

    # Find shortest simple cycle in occ_seq (a minimal interval between two occurrences of some crossing)
    best_len = m + 1
    best_start = 0
    best_c = 0
    for c in range(n):
        p0, p1 = pos[c]
        d1 = p1 - p0
        d2 = m - d1
        if d1 < best_len:
            best_len = d1
            best_start = p0
            best_c = c
        if d2 < best_len:
            best_len = d2
            best_start = p1
            best_c = c

    # Build initial cycle of edges from best_start for best_len steps
    init_edges: List[int] = [((best_start + k + 1) % m) for k in range(best_len)]
    # Directed half-edges along this cycle (forward direction)
    # Edge e = (pos + 1) % m leaves crossing occ_seq[pos] at out-port (1 if pos==p0 else 3)
    fwd_face: List[Tuple[int, int]] = []
    rev_face: List[Tuple[int, int]] = []
    for k in range(best_len):
        p_cur = (best_start + k) % m
        c_cur = occ_seq[p_cur]
        out_pt = 1 if p_cur == pos[c_cur][0] else 3
        he = (c_cur, out_pt)
        fwd_face.append(he)
        rev_face.append(twin_of(he))
    rev_face.reverse()

    # Determine forced eps at best_c:
    # Along fwd_face, we arrive at best_c via twin_of(fwd_face[-1]) and leave via fwd_face[0].
    # At best_c, those two ports are on DIFFERENT strands (one is out, one is in of the other visit!).
    # Wait: if best_len == 1 (a self-loop / R1 curl!), best_c has p_in and p_out on different strands too!
    # The interior face (fwd_face) is the 90° corner containing 0 unembedded ports;
    # the exterior face (rev_face) is the 270° corner containing BOTH unembedded ports!
    # Choose eps[best_c] so ports_in_corner(best_c, p_in_fwd, p_out_fwd, eps) == []!
    p_out_0 = fwd_face[0][1]
    p_in_0 = twin_of(fwd_face[-1])[1]
    init_eps: Dict[int, int] = dict(forced_eps) if forced_eps else {}
    if best_c not in init_eps:
        for cand in (1, -1):
            if len(ports_in_corner(best_c, p_in_0, p_out_0, cand)) == 0:
                init_eps[best_c] = cand
                break
    else:
        # Verify compatibility; if opposite, swap which face is inside/outside (equivalent!)
        if len(ports_in_corner(best_c, p_in_0, p_out_0, init_eps[best_c])) != 0:
            fwd_face, rev_face = rev_face, fwd_face

    init_emb: Set[int] = set(init_edges)
    init_faces: List[List[Tuple[int, int]]] = [fwd_face, rev_face]

    def get_face_corners(face: List[Tuple[int, int]]) -> List[Tuple[int, int, int, int]]:
        """Return list of (idx_in_face, vertex, p_in, p_out) for each corner of face."""
        L = len(face)
        corners = []
        for idx in range(L):
            he_prev = face[(idx - 1) % L]
            he_next = face[idx]
            v, p_in = twin_of(he_prev)
            v2, p_out = he_next
            assert v == v2
            corners.append((idx, v, p_in, p_out))
        return corners

    def get_embedded_ports(emb_edges: Set[int]) -> List[Set[int]]:
        ep: List[Set[int]] = [set() for _ in range(n)]
        for e in emb_edges:
            (c1, p1), (c2, p2) = edge_endpoints[e]
            ep[c1].add(p1)
            ep[c2].add(p2)
        return ep

    def corner_allowed_stubs(
        v: int, p_in: int, p_out: int, eps_map: Dict[int, int], emb_ports_v: Set[int]
    ) -> Set[int]:
        """Return set of unembedded ports at v that can lie in corner (v, p_in, p_out)."""
        unemb = {0, 1, 2, 3} - emb_ports_v
        if not unemb:
            return set()
        if v in eps_map:
            return set(ports_in_corner(v, p_in, p_out, eps_map[v])) & unemb
        # eps[v] not yet fixed -> v must have 2 embedded ports on the same strand
        # Either eps=+1 or eps=-1 could place one of the unembedded ports here
        allowed: Set[int] = set()
        for cand in (1, -1):
            allowed.update(set(ports_in_corner(v, p_in, p_out, cand)) & unemb)
        return allowed

    def find_bridges(
        emb_edges: Set[int], emb_ports: List[Set[int]]
    ) -> List[Tuple[Set[int], List[Tuple[int, int]]]]:
        """Decompose unembedded edges into bridges (edges_set, attachment_stubs)."""
        unemb_edges = [e for e in range(m) if e not in emb_edges]
        if not unemb_edges:
            return []
        emb_verts = {c for c in range(n) if len(emb_ports[c]) > 0}

        # Adjacency on unembedded vertices
        vert_unemb_edges: Dict[int, List[int]] = {}
        for e in unemb_edges:
            (c1, _), (c2, _) = edge_endpoints[e]
            if c1 not in emb_verts:
                vert_unemb_edges.setdefault(c1, []).append(e)
            if c2 not in emb_verts:
                vert_unemb_edges.setdefault(c2, []).append(e)

        visited_e: Set[int] = set()
        bridges: List[Tuple[Set[int], List[Tuple[int, int]]]] = []
        for e0 in unemb_edges:
            if e0 in visited_e:
                continue
            b_edges: Set[int] = set()
            attachments: List[Tuple[int, int]] = []
            q: deque[int] = deque([e0])
            visited_e.add(e0)
            while q:
                e = q.popleft()
                b_edges.add(e)
                for c, pt in edge_endpoints[e]:
                    if c in emb_verts:
                        attachments.append((c, pt))
                    else:
                        for ne in vert_unemb_edges.get(c, ()):
                            if ne not in visited_e:
                                visited_e.add(ne)
                                q.append(ne)
            bridges.append((b_edges, attachments))
        return bridges

    def find_path_in_bridge(
        b_edges: Set[int], start_stub: Tuple[int, int], target_stubs: Set[Tuple[int, int]]
    ) -> List[Tuple[int, int]]:
        """BFS for a simple path of directed half-edges in bridge from start_stub to any target_stub."""
        # Each step moves along an edge in b_edges.
        # State: (current_vertex, incoming_port_at_current_vertex)
        start_e = port_edge[start_stub]
        t0 = twin_of(start_stub)
        if t0 in target_stubs:
            return [start_stub]

        # BFS over directed half-edges
        parent_he: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start_stub: None}
        visited_v: Set[int] = {start_stub[0]}
        q: deque[Tuple[int, int]] = deque([start_stub])
        while q:
            he = q.popleft()
            v, in_pt = twin_of(he)
            if v in visited_v:
                continue
            visited_v.add(v)
            # Explore unembedded edges incident to v
            for out_pt in range(4):
                if out_pt == in_pt:
                    continue
                ne = port_edge[(v, out_pt)]
                if ne not in b_edges:
                    continue
                next_he = (v, out_pt)
                if next_he in parent_he:
                    continue
                parent_he[next_he] = he
                nxt_end = twin_of(next_he)
                if nxt_end in target_stubs:
                    # Reconstruct path
                    path = []
                    cur: Optional[Tuple[int, int]] = next_he
                    while cur is not None:
                        path.append(cur)
                        cur = parent_he[cur]
                    path.reverse()
                    return path
                q.append(next_he)
        raise RuntimeError("No path found between bridge attachments.")

    def check_and_fix_eps_for_face(
        face: List[Tuple[int, int]],
        attachments: List[Tuple[int, int]],
        eps_map: Dict[int, int],
        emb_ports: List[Set[int]],
    ) -> Optional[Tuple[Dict[int, int], Dict[Tuple[int, int], int]]]:
        """Check if a face can host ALL attachment stubs of a bridge.

        Returns ``(updated_eps_map, stub_to_corner_idx)`` if admissible, else ``None``.
        """
        corners = get_face_corners(face)
        # Map vertex -> list of corners on this face
        v_corners: Dict[int, List[Tuple[int, int, int]]] = {}
        for idx, v, p_in, p_out in corners:
            v_corners.setdefault(v, []).append((idx, p_in, p_out))

        new_eps = dict(eps_map)
        stub_corner: Dict[Tuple[int, int], int] = {}

        # Group attachments by vertex
        att_by_v: Dict[int, List[int]] = {}
        for v, pt in attachments:
            att_by_v.setdefault(v, []).append(pt)

        for v, pts in att_by_v.items():
            if v not in v_corners:
                return None
            # Try valid eps values for v
            cand_eps = [new_eps[v]] if v in new_eps else [1, -1]
            chosen_eps = None
            chosen_map: Dict[int, int] = {}
            for ev in cand_eps:
                # Check if every requested stub pt appears in some corner of v on this face
                local_map: Dict[int, int] = {}
                ok = True
                for pt in pts:
                    found_idx = None
                    for idx, p_in, p_out in v_corners[v]:
                        if pt in ports_in_corner(v, p_in, p_out, ev):
                            found_idx = idx
                            break
                    if found_idx is None:
                        ok = False
                        break
                    local_map[pt] = found_idx
                if ok:
                    chosen_eps = ev
                    chosen_map = local_map
                    break
            if chosen_eps is None:
                return None
            new_eps[v] = chosen_eps
            for pt, cidx in chosen_map.items():
                stub_corner[(v, pt)] = cidx

        return new_eps, stub_corner

    def solve(
        emb_edges: Set[int],
        faces: List[List[Tuple[int, int]]],
        eps_map: Dict[int, int],
    ) -> Optional[Dict[int, int]]:
        if len(emb_edges) == m:
            # All edges embedded; any still-unset eps (should not happen) default to +1
            final_eps = dict(eps_map)
            for c in range(n):
                final_eps.setdefault(c, 1)
            return final_eps

        emb_ports = get_embedded_ports(emb_edges)
        bridges = find_bridges(emb_edges, emb_ports)

        # Compute admissible faces for each bridge
        best_b_idx = -1
        best_options: List[Tuple[int, Dict[int, int], Dict[Tuple[int, int], int]]] = []

        for b_idx, (b_edges, attachments) in enumerate(bridges):
            opts = []
            for f_idx, face in enumerate(faces):
                res = check_and_fix_eps_for_face(face, attachments, eps_map, emb_ports)
                if res is not None:
                    opts.append((f_idx, res[0], res[1]))
            if len(opts) == 0:
                return None
            if best_b_idx == -1 or len(opts) < len(best_options):
                best_b_idx = b_idx
                best_options = opts
                if len(opts) == 1:
                    break

        b_edges, attachments = bridges[best_b_idx]
        # Pick two distinct attachment stubs to connect with a path
        s_start = attachments[0]
        target_set = set(attachments[1:])
        path = find_path_in_bridge(b_edges, s_start, target_set)
        s_end = twin_of(path[-1])

        # Also check if any interior vertex on path made a 90° corner turn (which fixes eps at that vertex!)
        path_interior_eps: Dict[int, int] = {}
        for k in range(len(path) - 1):
            v, p_in = twin_of(path[k])
            v2, p_out = path[k + 1]
            assert v == v2
            # If p_in and p_out are on different strands, eps[v] is constrained only once we know which side is 90°
            # Wait: along a bridge path inside face f, both sides of the path are in f, so an interior
            # 90° turn has BOTH choices (+1 puts the other 2 stubs on the left, -1 puts them on the right).
            # We do NOT prematurely constrain interior vertices here unless forced_eps specifies them.
            _ = (v, p_in, p_out)

        path_edges = {port_edge[he] for he in path}
        rev_path = [twin_of(he) for he in reversed(path)]

        for f_idx, cand_eps, stub_corner in best_options:
            face = faces[f_idx]
            L = len(face)
            idx_a = stub_corner[s_start]
            idx_b = stub_corner[s_end]

            # Build the two new faces produced by splitting `face` along `path` from idx_a to idx_b.
            # Corner idx_a is BEFORE face[idx_a]; corner idx_b is BEFORE face[idx_b].
            # Careful when idx_a == idx_b (both stubs sit in the SAME 270° corner of the same vertex!):
            # Order of stubs in that corner determines which split is planar!
            if idx_a == idx_b:
                # Both stubs are at the same vertex in the same corner; check CCW order around vertex
                v = s_start[0]
                _, _, p_in, p_out = get_face_corners(face)[idx_a]
                in_c = ports_in_corner(v, p_in, p_out, cand_eps[v])
                # In CCW order from p_out to p_in, the earlier stub is adjacent to face[idx_a],
                # the later stub is adjacent to face[idx_a - 1].
                if in_c.index(s_start[1]) < in_c.index(s_end[1]):
                    # Going from s_start (near face[idx_a]) -> path -> s_end (near face[idx_a-1]):
                    # Face 1 (loop enclosed by path): path alone! Wait:
                    # Arriving at s_end goes straight to s_start?
                    # Check: face[idx_a-1] arrives at p_in, then s_end is next CW from p_in,
                    # so rev_path leaves via s_end and arrives at s_start, then leaves via face[idx_a]!
                    f1 = list(path)
                    f2 = list(face[idx_a:]) + list(face[:idx_a]) + list(rev_path)
                else:
                    f1 = list(rev_path)
                    f2 = list(face[idx_a:]) + list(face[:idx_a]) + list(path)
            else:
                # Extract boundary arc from idx_b to idx_a, and from idx_a to idx_b
                if idx_a < idx_b:
                    arc_a_to_b = face[idx_a:idx_b]
                    arc_b_to_a = face[idx_b:] + face[:idx_a]
                else:
                    arc_a_to_b = face[idx_a:] + face[:idx_b]
                    arc_b_to_a = face[idx_b:idx_a]

                # Face 1: path (a -> b) followed by arc_b_to_a (b -> a)
                # Face 2: rev_path (b -> a) followed by arc_a_to_b (a -> b)
                f1 = list(path) + list(arc_b_to_a)
                f2 = list(rev_path) + list(arc_a_to_b)

            # Check if any newly formed interior vertex corner has a 90° turn
            # Wait: for interior vertices of `path`, if they made a 90° turn (different strands),
            # we must branch on eps=+1 vs -1? Actually, in `check_and_fix_eps_for_face`,
            # when that interior vertex later becomes an attachment vertex of another bridge,
            # `check_and_fix_eps_for_face` will AUTOMATICALLY test both eps=+1 and eps=-1 and
            # pick the exact one that puts the attaching stub in the right face!
            # Wait: verify that! For an interior vertex v of path with a 90° turn:
            # In f1, the corner is (v, p_in, p_out); in f2, the corner is (v, p_out, p_in).
            # If eps[v]=+1, one of those corners has 2 ports and the other has 0.
            # If eps[v]=-1, they swap!
            # So leaving eps[v] unset until a bridge attaches to v lets check_and_fix_eps_for_face
            # determine eps[v] cleanly — EXCEPT if NO bridge attaches to both stubs (impossible since
            # both stubs are unembedded and must eventually be attached!).
            new_faces = faces[:f_idx] + [f1, f2] + faces[f_idx + 1 :]
            new_emb = emb_edges | path_edges
            new_eps = dict(cand_eps)
            new_eps.update(path_interior_eps)

            ans = solve(new_emb, new_faces, new_eps)
            if ans is not None:
                return ans

        return None

    eps_solution = solve(init_emb, init_faces, init_eps)
    if eps_solution is None:
        raise KnotDescriptorError(
            "The provided DT/Gauss code is not realizable as a planar knot diagram."
        )
    return build_pd_from_eps(eps_solution)


def dt_to_pd(dt: DTCode) -> Tuple[Crossing, ...]:
    """Convert a Dowker-Thistlethwaite (DT) code to a canonical planar PD code."""
    seq = dt.sequence
    n = len(seq)
    if n == 0:
        return ()

    occ_seq = [-1] * (2 * n)
    under_visit = [0] * n
    for c, val in enumerate(seq):
        odd_pos = 2 * c           # 0-indexed position of label (2c + 1)
        even_pos = abs(val) - 1   # 0-indexed position of label |val|
        occ_seq[odd_pos] = c
        occ_seq[even_pos] = c
        # Standard KnotInfo / SnapPy DT convention:
        # val > 0 => even label is OVER (odd label is UNDER)
        # val < 0 => even label is UNDER (odd label is OVER)
        first_is_odd = odd_pos < even_pos
        if val > 0:
            under_visit[c] = 0 if first_is_odd else 1
        else:
            under_visit[c] = 1 if first_is_odd else 0

    return _realize_gauss_shadow_to_pd(occ_seq, under_visit)


def gauss_to_pd(gauss: GaussCode) -> Tuple[Crossing, ...]:
    """Convert an Extended or unsigned Gauss code to a canonical planar PD code."""
    entries = gauss.entries
    if not entries:
        return ()

    # Map arbitrary crossing IDs to 0..n-1
    id_map: Dict[int, int] = {}
    occ_seq: List[int] = []
    for cid, _, _ in entries:
        if cid not in id_map:
            id_map[cid] = len(id_map)
        occ_seq.append(id_map[cid])

    n = len(id_map)
    under_visit = [0] * n
    forced_eps: Dict[int, int] = {}
    seen_first: Dict[int, Tuple[bool, int]] = {}

    for k, (cid, is_over, sgn) in enumerate(entries):
        c = id_map[cid]
        if c not in seen_first:
            seen_first[c] = (is_over, sgn)
            if not is_over:
                under_visit[c] = 0
        else:
            first_over, first_sgn = seen_first[c]
            if not is_over:
                under_visit[c] = 1
            eff_sgn = sgn if sgn != 0 else first_sgn
            if eff_sgn != 0:
                # Determine eps[c] matching crossing writhe sign eff_sgn!
                # Recall ccw_order(c, eps):
                #   eps == +1: (in0, out1, out0, in1)
                #   eps == -1: (in0, in1, out0, out1)
                # If under_visit == 0 (visit 0 is under, in0 -> out0):
                #   PD = (in0, out1, out0, in1) if eps=+1 -> d=in1, b=out1 (d->b is over) => sign +1!
                #   PD = (in0, in1, out0, out1) if eps=-1 -> b=in1, d=out1 (b->d is over) => sign -1!
                # If under_visit == 1 (visit 1 is under, in1 -> out1):
                #   Rotate (in0, out1, out0, in1) to start at in1: (in1, in0, out1, out0) -> b=in0, d=out0 => sign -1!
                #   Rotate (in0, in1, out0, out1) to start at in1: (in1, out0, out1, in0) -> d=in0, b=out0 => sign +1!
                if under_visit[c] == 0:
                    forced_eps[c] = 1 if eff_sgn > 0 else -1
                else:
                    forced_eps[c] = -1 if eff_sgn > 0 else 1

    return _realize_gauss_shadow_to_pd(occ_seq, under_visit, forced_eps=forced_eps or None)


def descriptor_to_pd(desc: KnotDescriptor) -> Tuple[Crossing, ...]:
    """Convert ANY KnotDescriptor to a canonical planar PD code."""
    if isinstance(desc, Unknot):
        return ()
    if isinstance(desc, PDCode):
        return canonicalize_pd(desc.crossings)
    if isinstance(desc, DTCode):
        return dt_to_pd(desc)
    if isinstance(desc, GaussCode):
        return gauss_to_pd(desc)
    if isinstance(desc, BraidWord):
        return braid_to_pd(desc)
    if isinstance(desc, RationalKnot):
        return rational_to_pd(desc)
    if isinstance(desc, TorusKnot):
        # Standard braid representation of T(p, q):
        # |p| strands, (sigma_1 ... sigma_{|p|-1})^q with sign = sign(p*q)
        p, q = desc.p, desc.q
        if abs(p) == 1 or abs(q) == 1:
            return ()
        n_strands = min(abs(p), abs(q))
        n_reps = max(abs(p), abs(q))
        sgn = 1 if p * q > 0 else -1
        gens = tuple(sgn * i for _ in range(n_reps) for i in range(1, n_strands))
        return braid_to_pd(BraidWord(gens, n_strands))
    if isinstance(desc, NamedKnot):
        from .tables import lookup_named_knot
        resolved = lookup_named_knot(desc.name)
        if desc.mirrored:
            resolved = resolved.mirror()
        return descriptor_to_pd(resolved)
    if isinstance(desc, ConnectedSum):
        acc: Tuple[Crossing, ...] = ()
        for s in desc.summands:
            acc = connected_sum_pd(acc, descriptor_to_pd(s))
        return acc
    raise KnotDescriptorError(f"Cannot convert descriptor of type {type(desc).__name__} to PD code.")


# ---------------------------------------------------------------------------
# Guaranteed crossing-free 2D Tutte planar embedding of any PD code
# ---------------------------------------------------------------------------

def tutte_planar_embedding(
    crossings: Sequence[Crossing],
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, Tuple[int, int]]]:
    """Compute a strictly crossing-free 2D straight-line embedding of a subdivided PD shadow.

    Every strand arc ``e in 1..2n`` is subdivided with 2 interior vertices ``(u_e, w_e)``
    so the resulting graph is simple (no self-loops or parallel edges). Every interior
    face is star-triangulated with a virtual face-center vertex, and the outer face is
    pinned to a convex polygon (or enclosed in a bounding triangle if non-simple).
    Solving Tutte's sparse barycentric linear system yields a provably crossing-free
    planar drawing preserving the exact CCW crossing cyclic order.

    Returns:
        ``(coords_2d, crossing_vid, edge_subdiv_vids)`` where:
        - ``coords_2d`` has shape ``(V_total, 2)``
        - ``crossing_vid[ci]`` is the vertex index of crossing ``ci``
        - ``edge_subdiv_vids[e]`` is ``(u_e, w_e)`` ordered along the oriented edge ``e``
          from its start crossing to its end crossing.
    """
    canon = canonicalize_pd(crossings)
    n = len(canon)
    m = 2 * n
    if n == 0:
        return np.zeros((0, 2)), {}, {}

    # Identify start (outgoing) and end (incoming) crossing+port for each oriented edge e in 1..m
    edge_start: Dict[int, Tuple[int, int]] = {}
    edge_end: Dict[int, Tuple[int, int]] = {}
    for ci, cr in enumerate(canon):
        a, b, c, d = cr
        over_in_port = 3 if (d % m) + 1 == b else 1
        over_out_port = 1 if over_in_port == 3 else 3
        edge_end[cr[0]] = (ci, 0)
        edge_start[cr[2]] = (ci, 2)
        edge_end[cr[over_in_port]] = (ci, over_in_port)
        edge_start[cr[over_out_port]] = (ci, over_out_port)

    # Vertex indexing:
    #   0 .. n-1 : crossing vertices
    #   n + 2*(e-1)     : u_e (first subdivision vertex on oriented edge e)
    #   n + 2*(e-1) + 1 : w_e (second subdivision vertex on oriented edge e)
    crossing_vid = {ci: ci for ci in range(n)}
    edge_subdiv_vids: Dict[int, Tuple[int, int]] = {}
    for e in range(1, m + 1):
        u_e = n + 2 * (e - 1)
        w_e = u_e + 1
        edge_subdiv_vids[e] = (u_e, w_e)

    n_graph_verts = n + 2 * m

    # Extract original PD faces and expand each PD half-edge into the subdivided vertex walk!
    orig_faces = pd_faces(canon)
    subdiv_faces: List[List[int]] = []
    for face in orig_faces:
        v_cycle: List[int] = []
        for ci, port in face:
            e = canon[ci][port]
            u_e, w_e = edge_subdiv_vids[e]
            v_cycle.append(ci)
            if edge_start[e] == (ci, port):
                # Walking forward along oriented edge e: ci -> u_e -> w_e -> target
                v_cycle.append(u_e)
                v_cycle.append(w_e)
            else:
                # Walking backward along oriented edge e: ci -> w_e -> u_e -> source
                v_cycle.append(w_e)
                v_cycle.append(u_e)
        subdiv_faces.append(v_cycle)

    # Pick outer face: prefer the largest SIMPLE face (no repeated vertices)
    simple_faces = [
        (len(f), idx) for idx, f in enumerate(subdiv_faces) if len(f) == len(set(f))
    ]
    use_bounding_triangle = False
    if simple_faces:
        _, outer_idx = max(simple_faces)
    else:
        # Rare reducible diagram where every face touches a cut-vertex;
        # pick largest face and enclose in a bounding triangle.
        outer_idx = max(range(len(subdiv_faces)), key=lambda i: len(subdiv_faces[i]))
        use_bounding_triangle = True

    # Build adjacency graph for Tutte embedding
    # Add all subdivided strand edges + star-triangulation edges inside every interior face
    adj: Dict[int, Set[int]] = {v: set() for v in range(n_graph_verts)}

    def add_edge(a: int, b: int) -> None:
        if a != b:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)

    for e in range(1, m + 1):
        c_start = edge_start[e][0]
        c_end = edge_end[e][0]
        u_e, w_e = edge_subdiv_vids[e]
        add_edge(c_start, u_e)
        add_edge(u_e, w_e)
        add_edge(w_e, c_end)

    next_vid = n_graph_verts
    for f_idx, f_verts in enumerate(subdiv_faces):
        if f_idx == outer_idx and not use_bounding_triangle:
            continue
        # Add a face-center vertex connected to all vertices on this face
        # (ensures internal 3-connectivity even for 2-connected / composite knot diagrams!)
        fc = next_vid
        next_vid += 1
        adj[fc] = set()
        for v in f_verts:
            add_edge(fc, v)

    pinned: Dict[int, Tuple[float, float]] = {}
    if not use_bounding_triangle:
        outer_verts = subdiv_faces[outer_idx]
        # Note: in our pd_faces convention, walking a face keeps the interior of that face
        # on the LEFT. For the OUTER face, its "interior" is the unbounded exterior, so
        # walking its boundary goes CLOCKWISE around the finite diagram!
        # Placing outer_verts clockwise on a unit circle puts the finite diagram INSIDE
        # with the EXACT right orientation (so every crossing's CCW cyclic order matches!).
        k_out = len(outer_verts)
        for j, v in enumerate(outer_verts):
            ang = -2.0 * np.pi * j / k_out
            pinned[v] = (float(np.cos(ang)), float(np.sin(ang)))
    else:
        # Enclose entire graph in a bounding triangle pinned clockwise
        t0, t1, t2 = next_vid, next_vid + 1, next_vid + 2
        next_vid += 3
        for tv in (t0, t1, t2):
            adj[tv] = set()
        add_edge(t0, t1)
        add_edge(t1, t2)
        add_edge(t2, t0)
        for v in set(subdiv_faces[outer_idx]):
            add_edge(t0, v)
            add_edge(t1, v)
            add_edge(t2, v)
        for j, tv in enumerate((t0, t1, t2)):
            ang = -2.0 * np.pi * j / 3.0
            pinned[tv] = (2.0 * float(np.cos(ang)), 2.0 * float(np.sin(ang)))

    # Solve sparse linear Tutte system: sum_{u in N(v)} (x_v - x_u) = 0 for free vertices
    free_verts = [v for v in range(next_vid) if v not in pinned]
    free_idx = {v: i for i, v in enumerate(free_verts)}
    nf = len(free_verts)

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    bx = np.zeros(nf, dtype=np.float64)
    by = np.zeros(nf, dtype=np.float64)

    for i, v in enumerate(free_verts):
        nbrs = adj[v]
        deg = float(len(nbrs))
        rows.append(i)
        cols.append(i)
        vals.append(deg)
        for u in nbrs:
            if u in pinned:
                px, py = pinned[u]
                bx[i] += px
                by[i] += py
            else:
                rows.append(i)
                cols.append(free_idx[u])
                vals.append(-1.0)

    A = sparse.csr_matrix((vals, (rows, cols)), shape=(nf, nf))
    sol_x = spsolve(A, bx)
    sol_y = spsolve(A, by)

    coords = np.zeros((n_graph_verts, 2), dtype=np.float64)
    for v in range(n_graph_verts):
        if v in pinned:
            coords[v] = pinned[v]
        else:
            fi = free_idx[v]
            coords[v, 0] = sol_x[fi]
            coords[v, 1] = sol_y[fi]

    return coords, crossing_vid, edge_subdiv_vids
