"""Built-in prime knot catalog (0-8 crossings) + optional KnotInfo lookup (up to 13 crossings).

All built-in entries store verified minimal braid words, Dowker-Thistlethwaite (DT)
codes, and normalized Alexander polynomials (coefficient tuples from t^0 up to t^d).
If ``database-knotinfo`` is installed, all 12,966 prime knots up to 13 crossings
(``9_1`` through ``13n_5110``) are resolved seamlessly on demand.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .descriptors import BraidWord, DTCode, KnotDescriptor, KnotDescriptorError, PDCode, Unknot


@dataclass(frozen=True)
class TableEntry:
    name: str
    crossings: int
    braid: Tuple[int, ...]
    dt: Tuple[int, ...]
    alexander: Tuple[int, ...]
    pd: Optional[Tuple[Tuple[int, int, int, int], ...]] = None


# Common human-readable aliases
ALIASES: Dict[str, str] = {
    "unknot": "0_1",
    "trivial": "0_1",
    "circle": "0_1",
    "trefoil": "3_1",
    "right_trefoil": "3_1",
    "left_trefoil": "-3_1",
    "overhand": "3_1",
    "cloverleaf": "3_1",
    "figure_eight": "4_1",
    "figure8": "4_1",
    "fig8": "4_1",
    "listing": "4_1",
    "cinquefoil": "5_1",
    "solomon_seal": "5_1",
    "pentafoil": "5_1",
    "three_twist": "5_2",
    "stevedore": "6_1",
    "miller_institute": "6_2",
    "septoil": "7_1",
    "heptafoil": "7_1",
    "granny": "3_1 # 3_1",
    "square": "3_1 # -3_1",
    "reef": "3_1 # -3_1",
    "true_lovers": "8_19",
}


# Built-in Rolfsen prime knot table: all 36 prime knots with <= 8 crossings.
# Alexander polynomials are stored as coefficient tuples [c_0, c_1, ..., c_d]
# normalized so c_0 > 0 and c_0 != 0.
BUILTIN_TABLE: Dict[str, TableEntry] = {
    "0_1": TableEntry("0_1", 0, (), (), (1,)),
    "3_1": TableEntry("3_1", 3, (1, 1, 1), (4, 6, 2), (1, -1, 1)),
    "4_1": TableEntry("4_1", 4, (1, -2, 1, -2), (4, 6, 8, 2), (1, -3, 1)),
    "5_1": TableEntry("5_1", 5, (1, 1, 1, 1, 1), (6, 8, 10, 2, 4), (1, -1, 1, -1, 1)),
    "5_2": TableEntry("5_2", 5, (1, 1, 1, 2, -1, 2), (4, 8, 10, 2, 6), (2, -3, 2)),
    "6_1": TableEntry("6_1", 6, (1, 1, 2, -1, -3, 2, -3), (4, 8, 12, 10, 2, 6), (2, -5, 2)),
    "6_2": TableEntry("6_2", 6, (1, 1, 1, -2, 1, -2), (4, 8, 10, 12, 2, 6), (1, -3, 3, -3, 1)),
    "6_3": TableEntry("6_3", 6, (1, 1, -2, 1, -2, -2), (4, 8, 10, 2, 12, 6), (1, -3, 5, -3, 1)),
    "7_1": TableEntry("7_1", 7, (1, 1, 1, 1, 1, 1, 1), (8, 10, 12, 14, 2, 4, 6), (1, -1, 1, -1, 1, -1, 1)),
    "7_2": TableEntry("7_2", 7, (1, 1, 1, 2, -1, 2, 3, -2, 3), (4, 10, 14, 12, 2, 8, 6), (3, -5, 3)),
    "7_3": TableEntry("7_3", 7, (1, 1, 1, 1, 1, 2, -1, 2), (6, 10, 12, 14, 2, 4, 8), (2, -3, 3, -3, 2)),
    "7_4": TableEntry("7_4", 7, (1, 1, 2, -1, 2, 2, 3, -2, 3), (6, 10, 12, 14, 4, 2, 8), (4, -7, 4)),
    "7_5": TableEntry("7_5", 7, (1, 1, 1, 1, 2, -1, 2, 2), (4, 10, 12, 14, 2, 8, 6), (2, -4, 5, -4, 2)),
    "7_6": TableEntry("7_6", 7, (1, 1, -2, 1, 3, -2, 3), (4, 8, 12, 2, 14, 6, 10), (1, -5, 7, -5, 1)),
    "7_7": TableEntry("7_7", 7, (-1, 2, -1, 2, -3, 2, -3), (4, 8, 10, 12, 2, 14, 6), (1, -5, 9, -5, 1)),
    "8_1": TableEntry("8_1", 8, (1, 1, 2, -1, 2, 3, -2, -4, 3, -4), (4, 10, 16, 14, 12, 2, 8, 6), (3, -7, 3)),
    "8_2": TableEntry("8_2", 8, (1, 1, 1, 1, 1, -2, 1, -2), (4, 10, 12, 14, 16, 2, 6, 8), (1, -3, 3, -3, 3, -3, 1)),
    "8_3": TableEntry("8_3", 8, (1, 1, 2, -1, -3, 2, -3, -4, 3, -4), (6, 12, 10, 16, 14, 4, 2, 8), (4, -9, 4)),
    "8_4": TableEntry("8_4", 8, (-1, -1, -1, 2, -1, 2, 3, -2, 3), (6, 10, 12, 16, 14, 4, 2, 8), (2, -5, 5, -5, 2)),
    "8_5": TableEntry("8_5", 8, (1, 1, 1, -2, 1, 1, 1, -2), (6, 8, 12, 2, 14, 16, 4, 10), (1, -3, 4, -5, 4, -3, 1)),
    "8_6": TableEntry("8_6", 8, (1, 1, 1, 1, 2, -1, -3, 2, -3), (4, 10, 14, 16, 12, 2, 8, 6), (2, -6, 7, -6, 2)),
    "8_7": TableEntry("8_7", 8, (-1, -1, -1, -1, 2, -1, 2, 2), (4, 10, 12, 14, 2, 16, 6, 8), (1, -3, 5, -5, 5, -3, 1)),
    "8_8": TableEntry("8_8", 8, (-1, -1, -1, -2, 1, 3, -2, 3, 3), (4, 8, 12, 2, 16, 14, 6, 10), (2, -6, 9, -6, 2)),
    "8_9": TableEntry("8_9", 8, (1, 1, 1, -2, 1, -2, -2, -2), (6, 10, 12, 14, 16, 4, 2, 8), (1, -3, 5, -7, 5, -3, 1)),
    "8_10": TableEntry("8_10", 8, (-1, -1, -1, 2, -1, -1, 2, 2), (4, 8, 12, 2, 14, 16, 6, 10), (1, -3, 6, -7, 6, -3, 1)),
    "8_11": TableEntry("8_11", 8, (1, 1, 2, -1, 2, 2, -3, 2, -3), (4, 10, 12, 14, 16, 2, 8, 6), (2, -7, 9, -7, 2)),
    "8_12": TableEntry("8_12", 8, (1, -2, 1, 3, -2, -4, 3, -4), (4, 8, 14, 10, 2, 16, 6, 12), (1, -7, 13, -7, 1)),
    "8_13": TableEntry("8_13", 8, (1, 1, -2, 1, -2, -2, -3, 2, -3), (4, 10, 12, 14, 2, 16, 8, 6), (2, -7, 11, -7, 2)),
    "8_14": TableEntry("8_14", 8, (1, 1, 1, 2, -1, 2, -3, 2, -3), (4, 8, 10, 14, 2, 16, 6, 12), (2, -8, 11, -8, 2)),
    "8_15": TableEntry("8_15", 8, (1, 1, -2, 1, 3, 2, 2, 2, 3), (4, 8, 12, 2, 14, 6, 16, 10), (3, -8, 11, -8, 3)),
    "8_16": TableEntry("8_16", 8, (-1, -1, 2, -1, -1, 2, -1, 2), (6, 8, 14, 12, 4, 16, 2, 10), (1, -4, 8, -9, 8, -4, 1)),
    "8_17": TableEntry("8_17", 8, (1, 1, -2, 1, -2, 1, -2, -2), (6, 8, 12, 14, 4, 16, 2, 10), (1, -4, 8, -11, 8, -4, 1)),
    "8_18": TableEntry("8_18", 8, (1, -2, 1, -2, 1, -2, 1, -2), (6, 8, 10, 12, 14, 16, 2, 4), (1, -5, 10, -13, 10, -5, 1)),
    "8_19": TableEntry("8_19", 8, (1, 1, 1, 2, 1, 1, 1, 2), (4, 8, -12, 2, -14, -16, -6, -10), (1, -1, 0, 1, 0, -1, 1)),
    "8_20": TableEntry("8_20", 8, (1, 1, 1, -2, -1, -1, -1, -2), (4, 8, -12, 2, -14, -6, -16, -10), (1, -2, 3, -2, 1)),
    "8_21": TableEntry("8_21", 8, (1, 1, 1, 2, -1, -1, 2, 2), (4, 8, -12, 2, 14, -6, 16, 10), (1, -4, 5, -4, 1)),
}


_KNOTINFO_CACHE: Optional[Dict[str, dict]] = None


def normalize_knot_name(name: str) -> Optional[str]:
    """Normalize standard knot names like '3_1', '10_124', '11a_1', 'K11a1', '12n888'."""
    s = name.strip()
    if s.startswith(("K", "k")) and len(s) > 2 and s[1].isdigit():
        s = s[1:]
    # Rolfsen: 3_1 .. 10_165
    m = re.fullmatch(r"(\d+)[_\s-](\d+)", s)
    if m:
        return f"{int(m.group(1))}_{int(m.group(2))}"
    # Hoste-Thistlethwaite: 11a_1, 11a1, 12n_888, 13a_42
    m_ht = re.fullmatch(r"(\d+)([anAN])_?(\d+)", s)
    if m_ht:
        return f"{int(m_ht.group(1))}{m_ht.group(2).lower()}_{int(m_ht.group(3))}"
    return None


def _load_knotinfo_cache() -> Optional[Dict[str, dict]]:
    global _KNOTINFO_CACHE
    if _KNOTINFO_CACHE is not None:
        return _KNOTINFO_CACHE
    try:
        from database_knotinfo import link_list  # type: ignore[import-not-found]
    except ImportError:
        return None
    rows = link_list()
    _KNOTINFO_CACHE = {r["name"]: r for r in rows[1:] if "name" in r}
    return _KNOTINFO_CACHE


def lookup_named_knot(name: str, prefer: str = "dt") -> KnotDescriptor:
    """Resolve a standard knot name (e.g. ``'4_1'``, ``'8_19'``, ``'11a_1'``) to a concrete descriptor.

    Args:
        name: Canonical knot name.
        prefer: Preferred representation (``"dt"`` [default, minimal crossing count],
            ``"braid"``, or ``"pd"``).

    Returns:
        Concrete :class:`KnotDescriptor` (:class:`DTCode`, :class:`BraidWord`,
        :class:`PDCode`, or :class:`Unknot`).
    """
    norm = normalize_knot_name(name) or name
    if norm == "0_1":
        return Unknot()

    if norm in BUILTIN_TABLE:
        entry = BUILTIN_TABLE[norm]
        if prefer == "dt":
            return DTCode(entry.dt)
        if prefer == "pd" and entry.pd is not None:
            return PDCode(entry.pd)
        return BraidWord(entry.braid)

    # Try optional database-knotinfo (all 12,966 prime knots up to 13 crossings)
    ki = _load_knotinfo_cache()
    if ki is not None and norm in ki:
        row = ki[norm]
        if prefer == "pd" and row.get("pd_notation"):
            pd = ast.literal_eval(row["pd_notation"])
            return PDCode(tuple(tuple(int(x) for x in c) for c in pd))
        if prefer == "dt" and row.get("dt_notation"):
            dt = ast.literal_eval(row["dt_notation"])
            return DTCode(tuple(int(x) for x in dt))
        if row.get("braid_notation"):
            b = ast.literal_eval(row["braid_notation"])
            return BraidWord(tuple(int(x) for x in b))
        if row.get("pd_notation"):
            pd = ast.literal_eval(row["pd_notation"])
            return PDCode(tuple(tuple(int(x) for x in c) for c in pd))
        if row.get("dt_notation"):
            dt = ast.literal_eval(row["dt_notation"])
            return DTCode(tuple(int(x) for x in dt))

    # Try optional spherogram
    try:
        import spherogram  # type: ignore[import-not-found]
    except ImportError:
        spherogram = None
    if spherogram is not None:
        try:
            link = spherogram.Link(norm)
            return PDCode(tuple(tuple(int(x) for x in c) for c in link.PD_code()))
        except (ValueError, KeyError, RuntimeError):
            pass

    raise KnotDescriptorError(
        f"Knot '{name}' is not in the built-in 0-8 crossing table. "
        "You can either:\n"
        "  1. Pass an explicit PD, DT, Gauss, Braid, Torus, or Rational descriptor directly, or\n"
        "  2. Install optional table support (`pip install database-knotinfo`) for all 12,966 knots up to 13 crossings."
    )


def list_builtin_knots() -> list[str]:
    """Return all knot names in the built-in 0-8 crossing catalog."""
    return list(BUILTIN_TABLE.keys())
