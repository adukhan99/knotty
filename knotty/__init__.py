"""knotty: Drop-in arbitrary DNA knot generator & Mobius-energy pre-minimizer for MDNA."""

from .anchors import Anchor, AnchorFit, anchor_curve, recommend_n_bp_for_anchors
from .api import KnotResult, control_points, generate, make_dna
from .bezier import ClosedBezierCurve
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
    parse_descriptor,
)
from .invariants import (
    alexander_polynomial_from_pd,
    alexander_polynomial_from_polygon,
    format_alexander_polynomial,
    gauss_writhe,
    min_nonlocal_distance,
    polygon_to_pd,
    ropelength_estimate,
)
from .mdna_bridge import recommend_n_bp, register_with_mdna
from .mobius import MinimizationResult, minimize_mobius, mobius_energy, mobius_energy_and_grad
from .tables import list_builtin_knots

__version__ = "0.1.0"

__all__ = [
    # High-level API
    "generate",
    "control_points",
    "make_dna",
    "register_with_mdna",
    "recommend_n_bp",
    "KnotResult",
    # Positional anchors (fixed points)
    "Anchor",
    "AnchorFit",
    "anchor_curve",
    "recommend_n_bp_for_anchors",
    # Curve & optimization
    "ClosedBezierCurve",
    "MinimizationResult",
    "minimize_mobius",
    "mobius_energy",
    "mobius_energy_and_grad",
    # Descriptors
    "parse_descriptor",
    "KnotDescriptor",
    "KnotDescriptorError",
    "Unknot",
    "TorusKnot",
    "BraidWord",
    "PDCode",
    "DTCode",
    "GaussCode",
    "RationalKnot",
    "NamedKnot",
    "ConnectedSum",
    "list_builtin_knots",
    # Topological & geometric invariants
    "polygon_to_pd",
    "alexander_polynomial_from_pd",
    "alexander_polynomial_from_polygon",
    "format_alexander_polynomial",
    "gauss_writhe",
    "min_nonlocal_distance",
    "ropelength_estimate",
]
