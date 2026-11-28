"""Knot descriptor dataclasses and unified string parser.

Supports arbitrary knot specifications:
- Rolfsen / Alexander-Briggs / Hoste-Thistlethwaite names (e.g. ``"3_1"``, ``"4_1"``, ``"8_19"``, ``"11a_1"``)
- Common names (e.g. ``"trefoil"``, ``"figure-eight"``, ``"stevedore"``, ``"granny"``, ``"square"``)
- Torus knots (e.g. ``"T(2, 3)"``, ``"T(3, 5)"``, ``"T(4, -7)"``)
- Artin braid words (e.g. ``"braid: [1, -2, 1, -2]"``, ``"braid: s1 s2^-1 s1 s2^-1"``, ``"braid: a B a B"``)
- Planar Diagram (PD) codes (e.g. ``"PD: [[1,5,2,4],[3,1,4,6],[5,3,6,2]]"``)
- Dowker-Thistlethwaite (DT) codes (e.g. ``"DT: [4, 6, 2]"``, ``"DT: cba"``)
- Extended Gauss codes (e.g. ``"Gauss: O1+ U2+ O3+ U1+ O2+ U3+"``)
- Rational / 2-bridge knots (e.g. ``"rational: [2, 1, 2]"``, ``"2-bridge(7, 3)"``)
- Mirror images (``"-3_1"``, ``"3_1*"``, ``"m3_1"``, ``"mirror(4_1)"``)
- Connected sums (``"3_1 # 3_1"``, ``"3_1 # -3_1"``, ``"T(2,3) # 4_1 # 5_2"``)
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Sequence, Tuple, Union


class KnotDescriptorError(ValueError):
    """Raised when a knot descriptor cannot be parsed or is invalid."""


class KnotDescriptor:
    """Base class for all knot descriptors."""

    def mirror(self) -> "KnotDescriptor":
        raise NotImplementedError


@dataclass(frozen=True)
class Unknot(KnotDescriptor):
    """The trivial unknot (0_1)."""

    def mirror(self) -> "Unknot":
        return self

    def __str__(self) -> str:
        return "0_1"


@dataclass(frozen=True)
class TorusKnot(KnotDescriptor):
    """Torus knot T(p, q) with gcd(|p|, |q|) == 1."""

    p: int
    q: int

    def __post_init__(self) -> None:
        if self.p == 0 or self.q == 0:
            raise KnotDescriptorError(f"Torus knot parameters must be non-zero: T({self.p}, {self.q})")
        g = math.gcd(abs(self.p), abs(self.q))
        if g != 1:
            raise KnotDescriptorError(
                f"T({self.p}, {self.q}) has {g} link components (gcd={g}); "
                "parameters must be coprime for a single-component knot."
            )

    def mirror(self) -> "TorusKnot":
        return TorusKnot(self.p, -self.q)

    def __str__(self) -> str:
        return f"T({self.p}, {self.q})"


@dataclass(frozen=True)
class BraidWord(KnotDescriptor):
    """Closed Artin braid word whose closure is a single-component knot.

    Generators are 1-indexed signed integers: ``+i`` is ``sigma_i`` and
    ``-i`` is ``sigma_i^{-1}``.
    """

    generators: Tuple[int, ...]
    n_strands: int = 0

    def __post_init__(self) -> None:
        gens = tuple(int(g) for g in self.generators)
        if any(g == 0 for g in gens):
            raise KnotDescriptorError("Braid generators must be non-zero integers (+/-1, +/-2, ...).")
        min_strands = max((abs(g) for g in gens), default=0) + 1
        n = max(self.n_strands, min_strands) if gens else max(self.n_strands, 1)
        object.__setattr__(self, "generators", gens)
        object.__setattr__(self, "n_strands", n)

        # Validate that closure has exactly 1 component
        n_comp = self.num_components()
        if n_comp != 1:
            raise KnotDescriptorError(
                f"Braid closure of {list(gens)} on {n} strands has {n_comp} components; "
                "a knot must have exactly 1 component."
            )

    def permutation(self) -> Tuple[int, ...]:
        """Return the strand permutation induced by the braid (0-indexed)."""
        perm = list(range(self.n_strands))
        for g in self.generators:
            i = abs(g) - 1
            perm[i], perm[i + 1] = perm[i + 1], perm[i]
        return tuple(perm)

    def num_components(self) -> int:
        """Number of closed components in the braid closure."""
        perm = self.permutation()
        visited = [False] * self.n_strands
        cycles = 0
        for i in range(self.n_strands):
            if not visited[i]:
                cycles += 1
                cur = i
                while not visited[cur]:
                    visited[cur] = True
                    cur = perm[cur]
        return cycles

    def mirror(self) -> "BraidWord":
        return BraidWord(tuple(-g for g in self.generators), self.n_strands)

    def __str__(self) -> str:
        return f"braid({list(self.generators)})"


@dataclass(frozen=True)
class PDCode(KnotDescriptor):
    """Planar Diagram (PD) code in KnotAtlas / SnapPy convention.

    Each crossing is a 4-tuple ``(a, b, c, d)`` listed counter-clockwise
    around the crossing, where ``a`` is the incoming under-strand, ``c`` is
    the outgoing under-strand, and ``(b, d)`` is the over-strand.
    """

    crossings: Tuple[Tuple[int, int, int, int], ...]

    def __post_init__(self) -> None:
        normalized = tuple(tuple(int(x) for x in c) for c in self.crossings)
        for c in normalized:
            if len(c) != 4:
                raise KnotDescriptorError(f"Each PD crossing must have 4 edge labels, got {c}")
        object.__setattr__(self, "crossings", normalized)

    def mirror(self) -> "PDCode":
        from .planar import mirror_pd
        return PDCode(mirror_pd(self.crossings))

    def __str__(self) -> str:
        return f"PD({[list(c) for c in self.crossings]})"


@dataclass(frozen=True)
class DTCode(KnotDescriptor):
    """Dowker-Thistlethwaite (DT) code of signed even integers."""

    sequence: Tuple[int, ...]

    def __post_init__(self) -> None:
        seq = tuple(int(x) for x in self.sequence)
        n = len(seq)
        if n > 0:
            abs_vals = sorted(abs(x) for x in seq)
            expected = list(range(2, 2 * n + 1, 2))
            if abs_vals != expected:
                raise KnotDescriptorError(
                    f"Invalid DT code {list(seq)}: absolute values must be a permutation of {expected}."
                )
        object.__setattr__(self, "sequence", seq)

    def mirror(self) -> "DTCode":
        return DTCode(tuple(-x for x in self.sequence))

    def __str__(self) -> str:
        return f"DT({list(self.sequence)})"


@dataclass(frozen=True)
class GaussCode(KnotDescriptor):
    """Extended Gauss code: sequence of ``(crossing_id, is_over, sign)`` entries.

    ``is_over`` is ``True`` for an over-crossing and ``False`` for under.
    ``sign`` is ``+1`` or ``-1`` (local crossing writhe sign) or ``0`` if
    unspecified (in which case a planar realization will determine valid signs).
    """

    entries: Tuple[Tuple[int, bool, int], ...]

    def __post_init__(self) -> None:
        norm = tuple((int(cid), bool(over), int(sgn)) for cid, over, sgn in self.entries)
        counts: dict[int, list[bool]] = {}
        for cid, over, sgn in norm:
            if sgn not in (-1, 0, 1):
                raise KnotDescriptorError(f"Gauss entry sign must be -1, 0, or +1; got {sgn}")
            counts.setdefault(cid, []).append(over)
        for cid, overs in counts.items():
            if len(overs) != 2 or overs[0] == overs[1]:
                raise KnotDescriptorError(
                    f"Crossing {cid} in Gauss code must appear once over and once under."
                )
        object.__setattr__(self, "entries", norm)

    def mirror(self) -> "GaussCode":
        return GaussCode(tuple((cid, not over, -sgn) for cid, over, sgn in self.entries))

    def __str__(self) -> str:
        parts = []
        for cid, over, sgn in self.entries:
            ou = "O" if over else "U"
            s = "+" if sgn > 0 else ("-" if sgn < 0 else "")
            parts.append(f"{ou}{cid}{s}")
        return "Gauss(" + " ".join(parts) + ")"


@dataclass(frozen=True)
class RationalKnot(KnotDescriptor):
    """Rational (2-bridge) knot specified by Conway continued-fraction terms ``[a1, a2, ...]``."""

    terms: Tuple[int, ...]

    def __post_init__(self) -> None:
        t = tuple(int(x) for x in self.terms)
        if not t or any(x == 0 for x in t):
            raise KnotDescriptorError(f"Rational knot terms must be non-empty non-zero integers: {t}")
        object.__setattr__(self, "terms", t)

    def mirror(self) -> "RationalKnot":
        return RationalKnot(tuple(-x for x in self.terms))

    def __str__(self) -> str:
        return f"rational({list(self.terms)})"


@dataclass(frozen=True)
class NamedKnot(KnotDescriptor):
    """A knot identified by Rolfsen / Hoste-Thistlethwaite name (e.g. ``'4_1'``)."""

    name: str
    mirrored: bool = False

    def mirror(self) -> "NamedKnot":
        return NamedKnot(self.name, not self.mirrored)

    def __str__(self) -> str:
        return f"-{self.name}" if self.mirrored else self.name


@dataclass(frozen=True)
class ConnectedSum(KnotDescriptor):
    """Connected sum K1 # K2 # ... # Km of two or more knots."""

    summands: Tuple[KnotDescriptor, ...]

    def __post_init__(self) -> None:
        flat: list[KnotDescriptor] = []
        for s in self.summands:
            if isinstance(s, ConnectedSum):
                flat.extend(s.summands)
            elif isinstance(s, Unknot):
                continue
            else:
                flat.append(s)
        if not flat:
            flat = [Unknot()]
        object.__setattr__(self, "summands", tuple(flat))

    def mirror(self) -> "ConnectedSum":
        return ConnectedSum(tuple(s.mirror() for s in self.summands))

    def __str__(self) -> str:
        return " # ".join(str(s) for s in self.summands)


DescriptorLike = Union[str, KnotDescriptor]


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _split_connected_sum(text: str) -> list[str]:
    """Split a descriptor string on top-level '#' characters (outside brackets/parens)."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in text:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "#" and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _parse_alpha_dt(alpha: str) -> Tuple[int, ...]:
    """Parse alphabetical DT notation (e.g. ``'cba'`` or ``'dFb...'``).

    Standard Thistlethwaite alphabetical convention:
    ``a=2, b=4, c=6, ..., z=52`` and uppercase ``A=-2, B=-4, ..., Z=-52``.
    """
    seq = []
    for ch in alpha:
        if "a" <= ch <= "z":
            seq.append(2 * (ord(ch) - ord("a") + 1))
        elif "A" <= ch <= "Z":
            seq.append(-2 * (ord(ch) - ord("A") + 1))
        else:
            raise KnotDescriptorError(f"Invalid character '{ch}' in alphabetical DT code '{alpha}'")
    return tuple(seq)


def _parse_braid_body(body: str) -> BraidWord:
    """Parse braid word from list, sigma notation, or letter notation."""
    s = body.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            vals = ast.literal_eval(s)
        except Exception as exc:
            raise KnotDescriptorError(f"Could not parse braid list '{body}': {exc}") from exc
        if not isinstance(vals, (list, tuple)):
            raise KnotDescriptorError(f"Expected list of integers in braid word, got {body}")
        return BraidWord(tuple(int(v) for v in vals))

    # Comma- or space-separated integers like "1, -2, 1, -2"
    int_tokens = re.split(r"[\s,]+", s)
    if all(re.fullmatch(r"[+-]?\d+", tok) for tok in int_tokens if tok):
        return BraidWord(tuple(int(tok) for tok in int_tokens if tok))

    # Sigma notation: s1 s2^-1 s1^2 σ1 σ2⁻¹
    sigma_pattern = re.compile(
        r"(?:sigma|s|σ)_?(\d+)(?:\^?\(?([+-]?\d+)\)?|(⁻¹|⁻\d+))?", re.IGNORECASE
    )
    cleaned = s.replace("*", " ").replace(",", " ").strip()
    tokens = cleaned.split()
    gens: list[int] = []
    if all(sigma_pattern.fullmatch(tok) for tok in tokens):
        for tok in tokens:
            m = sigma_pattern.fullmatch(tok)
            assert m is not None
            idx = int(m.group(1))
            if m.group(2) is not None:
                power = int(m.group(2))
            elif m.group(3) is not None:
                sup_map = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
                power = int(m.group(3).translate(sup_map))
            else:
                power = 1
            if power == 0:
                continue
            step = idx if power > 0 else -idx
            gens.extend([step] * abs(power))
        return BraidWord(tuple(gens))

    # Letter notation: "a B a B" or "aBaB" where a=+1, A=-1, b=+2, B=-2, ...
    compact = re.sub(r"[\s,*]+", "", s)
    if compact and all(ch.isalpha() for ch in compact):
        for ch in compact:
            if "a" <= ch <= "z":
                gens.append(ord(ch) - ord("a") + 1)
            elif "A" <= ch <= "Z":
                gens.append(-(ord(ch) - ord("A") + 1))
            else:
                raise KnotDescriptorError(f"Invalid braid letter '{ch}'")
        return BraidWord(tuple(gens))

    raise KnotDescriptorError(f"Could not parse braid word: '{body}'")


def _parse_pd_body(body: str) -> PDCode:
    """Parse PD code from nested lists or KnotTheory X[a,b,c,d] notation."""
    s = body.strip()
    # KnotTheory format: X[1,5,2,4], X[3,1,4,6], ...
    x_matches = re.findall(r"X\s*\[\s*([^\]]+)\s*\]", s, flags=re.IGNORECASE)
    if x_matches:
        crossings = []
        for grp in x_matches:
            nums = tuple(int(x.strip()) for x in grp.split(","))
            crossings.append(nums)
        return PDCode(tuple(crossings))  # type: ignore[arg-type]

    try:
        parsed = ast.literal_eval(s)
    except Exception as exc:
        raise KnotDescriptorError(f"Could not parse PD code '{body}': {exc}") from exc
    if not isinstance(parsed, (list, tuple)):
        raise KnotDescriptorError(f"PD code must be a sequence of 4-tuples, got '{body}'")
    return PDCode(tuple(tuple(int(x) for x in c) for c in parsed))  # type: ignore[arg-type]


def _parse_dt_body(body: str) -> DTCode:
    """Parse DT code from integer list or alphabetical DT notation."""
    s = body.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            vals = ast.literal_eval(s)
        except Exception as exc:
            raise KnotDescriptorError(f"Could not parse DT list '{body}': {exc}") from exc
        return DTCode(tuple(int(v) for v in vals))

    tokens = [tok for tok in re.split(r"[\s,]+", s) if tok]
    if tokens and all(re.fullmatch(r"[+-]?\d+", tok) for tok in tokens):
        return DTCode(tuple(int(tok) for tok in tokens))

    if re.fullmatch(r"[A-Za-z]+", s):
        return DTCode(_parse_alpha_dt(s))

    raise KnotDescriptorError(f"Could not parse DT code: '{body}'")


def _parse_gauss_body(body: str) -> GaussCode:
    """Parse extended Gauss code like 'O1+ U2+ O3+ U1+ O2+ U3+' or signed list '[1, -2, 3, -1, 2, -3]'."""
    s = body.strip()
    # Format 1: O1+ U2- ... or 1o+ 2u- ...
    tokens = [tok for tok in re.split(r"[\s,]+", s.strip("[]()")) if tok]
    ou_re = re.compile(r"^([OUou])(\d+)([+-]?)$")
    if tokens and all(ou_re.fullmatch(tok) for tok in tokens):
        entries = []
        for tok in tokens:
            m = ou_re.fullmatch(tok)
            assert m is not None
            over = m.group(1).upper() == "O"
            cid = int(m.group(2))
            sgn = 1 if m.group(3) == "+" else (-1 if m.group(3) == "-" else 0)
            entries.append((cid, over, sgn))
        return GaussCode(tuple(entries))

    # Format 2: signed integers [+1, -2, +3, -1, +2, -3] where positive = over, negative = under
    if tokens and all(re.fullmatch(r"[+-]?\d+", tok) for tok in tokens):
        entries = []
        for tok in tokens:
            val = int(tok)
            if val == 0:
                raise KnotDescriptorError("Gauss code crossing IDs must be non-zero.")
            entries.append((abs(val), val > 0, 0))
        return GaussCode(tuple(entries))

    raise KnotDescriptorError(f"Could not parse Gauss code: '{body}'")


def _continued_fraction(p: int, q: int) -> Tuple[int, ...]:
    """Compute finite integer continued fraction expansion of p/q (with |p| > 0, gcd(p, q) == 1)."""
    if p == 0 or q == 0:
        raise KnotDescriptorError(f"2-bridge parameters must be non-zero: ({p}, {q})")
    if math.gcd(abs(p), abs(q)) != 1:
        raise KnotDescriptorError(f"2-bridge({p}, {q}) requires gcd(|p|, |q|) == 1 for a knot.")
    sign = 1 if p * q > 0 else -1
    a, b = abs(p), abs(q)
    terms: list[int] = []
    while b != 0:
        quot, rem = divmod(a, b)
        if quot == 0:
            # Handle |p| < |q| by starting with standard reciprocal reduction
            a, b = b, a
            continue
        terms.append(quot)
        a, b = b, rem
    if sign < 0:
        terms = [-x for x in terms]
    return tuple(terms)


def parse_descriptor(descriptor: DescriptorLike) -> KnotDescriptor:
    """Parse a string or KnotDescriptor into a canonical KnotDescriptor instance.

    Args:
        descriptor: Knot string descriptor (e.g. ``"4_1"``, ``"3_1 # -3_1"``,
            ``"T(3, 5)"``, ``"DT: [4, 6, 8, 2]"``, ``"PD: [[...]]"``,
            ``"braid: s1 s2^-1 s1 s2^-1"``, ``"Gauss: O1+ U2+ ..."``,
            ``"rational: [2, 1, 2]"``) or an existing :class:`KnotDescriptor`.

    Returns:
        Parsed :class:`KnotDescriptor`.
    """
    if isinstance(descriptor, KnotDescriptor):
        return descriptor

    # Support spherogram.Link objects if passed directly
    if hasattr(descriptor, "PD_code") and callable(descriptor.PD_code):
        return PDCode(tuple(tuple(int(x) for x in c) for c in descriptor.PD_code()))

    if not isinstance(descriptor, str):
        raise KnotDescriptorError(f"Unsupported descriptor type: {type(descriptor).__name__}")

    raw = descriptor.strip()
    if not raw:
        raise KnotDescriptorError("Empty knot descriptor.")

    # Connected sum splitting at top level
    sum_parts = _split_connected_sum(raw)
    if len(sum_parts) > 1:
        return ConnectedSum(tuple(parse_descriptor(p) for p in sum_parts))

    # Handle explicit mirror(...) wrapper
    m_mirror = re.fullmatch(r"mirror\s*\((.+)\)", raw, flags=re.IGNORECASE)
    if m_mirror:
        return parse_descriptor(m_mirror.group(1)).mirror()

    # Check prefixed explicit formats BEFORE stripping leading '-'
    m_pref = re.fullmatch(
        r"(PD|DT|GAUSS|BRAID|RATIONAL|CONWAY)\s*(?::\s*|\((.*)\)|(\[.*\]))(.*)",
        raw,
        flags=re.IGNORECASE,
    )
    if m_pref:
        kind = m_pref.group(1).upper()
        if m_pref.group(2) is not None:
            body = m_pref.group(2)
        elif m_pref.group(3) is not None:
            body = m_pref.group(3) + m_pref.group(4)
        else:
            body = m_pref.group(4)
        body = body.strip()
        if kind == "PD":
            return _parse_pd_body(body)
        if kind == "DT":
            return _parse_dt_body(body)
        if kind == "GAUSS":
            return _parse_gauss_body(body)
        if kind == "BRAID":
            return _parse_braid_body(body)
        if kind in ("RATIONAL", "CONWAY"):
            if body.startswith("[") and body.endswith("]"):
                vals = ast.literal_eval(body)
                return RationalKnot(tuple(int(v) for v in vals))
            tokens = [tok for tok in re.split(r"[\s,]+", body) if tok]
            return RationalKnot(tuple(int(tok) for tok in tokens))

    # Leading/trailing mirror indicators: "-3_1", "3_1*", "m3_1", "-T(2,3)"
    mirrored = False
    s = raw
    if s.startswith("-"):
        mirrored = not mirrored
        s = s[1:].strip()
    if s.endswith("*"):
        mirrored = not mirrored
        s = s[:-1].strip()
    if re.fullmatch(r"m(?=\d+[_a-zA-Z])", s[:1] + s[1:3]):  # handled cleanly below
        pass
    m_lead_m = re.fullmatch(r"m(\d+(?:[an])?_\d+)", s)
    if m_lead_m:
        mirrored = not mirrored
        s = m_lead_m.group(1)

    # Torus knot: T(p, q) or torus(p, q)
    m_torus = re.fullmatch(r"(?:T|torus)\s*\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)", s, flags=re.IGNORECASE)
    if m_torus:
        tk = TorusKnot(int(m_torus.group(1)), int(m_torus.group(2)))
        return tk.mirror() if mirrored else tk

    # 2-bridge(p, q)
    m_2b = re.fullmatch(r"2-?bridge\s*\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)", s, flags=re.IGNORECASE)
    if m_2b:
        rk = RationalKnot(_continued_fraction(int(m_2b.group(1)), int(m_2b.group(2))))
        return rk.mirror() if mirrored else rk

    # Raw KnotTheory X[a,b,c,d]... without PD prefix
    if re.search(r"X\s*\[", s, flags=re.IGNORECASE):
        pd = _parse_pd_body(s)
        return pd.mirror() if mirrored else pd

    # Common named aliases
    from .tables import ALIASES, normalize_knot_name

    alias_key = re.sub(r"[\s\-]+", "_", s.lower())
    if alias_key in ALIASES:
        desc = parse_descriptor(ALIASES[alias_key])
        return desc.mirror() if mirrored else desc

    # Unknot
    if alias_key in ("0_1", "unknot", "circle", "trivial"):
        return Unknot()

    # Standard Rolfsen / Hoste-Thistlethwaite name: e.g. 3_1, 10_124, 11a_1, 12n_888, K11a1
    norm_name = normalize_knot_name(s)
    if norm_name is not None:
        if norm_name == "0_1":
            return Unknot()
        return NamedKnot(norm_name, mirrored=mirrored)

    raise KnotDescriptorError(
        f"Unrecognized knot descriptor '{descriptor}'. "
        "Supported formats: Rolfsen/HT names ('3_1', '4_1', '8_19'), aliases ('trefoil', 'granny'), "
        "'T(p, q)', 'braid: [...]', 'DT: [...]', 'PD: [[...]]', 'Gauss: ...', 'rational: [...]', "
        "mirrors ('-3_1', '3_1*'), and connected sums ('3_1 # 4_1')."
    )
