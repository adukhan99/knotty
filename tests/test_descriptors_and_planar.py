"""Tests for knot descriptor parsing, planar realization (DT/Gauss/Braid/Rational/Sum), and 3D embedding."""

import pytest

import knotty
from knotty.descriptors import (
    BraidWord,
    ConnectedSum,
    DTCode,
    GaussCode,
    KnotDescriptorError,
    NamedKnot,
    PDCode,
    RationalKnot,
    TorusKnot,
    Unknot,
    parse_descriptor,
)
from knotty.embed import embed_descriptor, embed_pd
from knotty.invariants import (
    alexander_polynomial_from_pd,
    alexander_polynomial_from_polygon,
    format_alexander_polynomial,
)
from knotty.planar import braid_to_pd, descriptor_to_pd, dt_to_pd, gauss_to_pd, mirror_pd
from knotty.tables import BUILTIN_TABLE


class TestDescriptorParsing:
    def test_named_and_aliases(self):
        assert isinstance(parse_descriptor("0_1"), Unknot)
        assert isinstance(parse_descriptor("unknot"), Unknot)
        assert parse_descriptor("trefoil") == NamedKnot("3_1", mirrored=False)
        assert parse_descriptor("left_trefoil") == NamedKnot("3_1", mirrored=True)
        assert parse_descriptor("-3_1") == NamedKnot("3_1", mirrored=True)
        assert parse_descriptor("3_1*") == NamedKnot("3_1", mirrored=True)
        assert parse_descriptor("m4_1") == NamedKnot("4_1", mirrored=True)
        assert parse_descriptor("mirror(5_2)") == NamedKnot("5_2", mirrored=True)
        assert parse_descriptor("figure-eight") == NamedKnot("4_1", mirrored=False)
        assert parse_descriptor("K11a1") == NamedKnot("11a_1", mirrored=False)

    def test_torus_and_errors(self):
        assert parse_descriptor("T(2, 3)") == TorusKnot(2, 3)
        assert parse_descriptor("torus(3, -5)") == TorusKnot(3, -5)
        assert parse_descriptor("-T(2, 3)") == TorusKnot(2, -3)
        with pytest.raises(KnotDescriptorError):
            parse_descriptor("T(2, 4)")  # 2-component link

    def test_braid_formats_and_errors(self):
        assert parse_descriptor("braid: [1, -2, 1, -2]") == BraidWord((1, -2, 1, -2), 3)
        assert parse_descriptor("braid: s1 s2^-1 s1 s2^-1") == BraidWord((1, -2, 1, -2), 3)
        assert parse_descriptor("braid: σ1 σ2⁻¹ σ1 σ2⁻¹") == BraidWord((1, -2, 1, -2), 3)
        assert parse_descriptor("braid: a B a B") == BraidWord((1, -2, 1, -2), 3)
        assert parse_descriptor("braid: s1^3") == BraidWord((1, 1, 1), 2)
        with pytest.raises(KnotDescriptorError):
            parse_descriptor("braid: [1, 1]")  # Hopf link (2 components)

    def test_pd_dt_gauss_rational(self):
        pd = parse_descriptor("PD: [[1,5,2,4],[3,1,4,6],[5,3,6,2]]")
        assert isinstance(pd, PDCode) and len(pd.crossings) == 3

        pd_x = parse_descriptor("X[1,5,2,4], X[3,1,4,6], X[5,3,6,2]")
        assert pd_x == pd

        dt_num = parse_descriptor("DT: [4, 6, 2]")
        dt_alpha = parse_descriptor("DT: bca")
        assert dt_num == DTCode((4, 6, 2))
        assert dt_alpha == DTCode((4, 6, 2))

        g = parse_descriptor("Gauss: O1+ U2+ O3+ U1+ O2+ U3+")
        assert isinstance(g, GaussCode) and len(g.entries) == 6

        g_signed = parse_descriptor("Gauss: [1, -2, 3, -1, 2, -3]")
        assert isinstance(g_signed, GaussCode) and len(g_signed.entries) == 6

        r = parse_descriptor("rational: [2, 2, 1]")
        assert r == RationalKnot((2, 2, 1))

        r2 = parse_descriptor("2-bridge(7, 3)")
        assert isinstance(r2, RationalKnot)

    def test_connected_sums(self):
        granny = parse_descriptor("granny")
        assert isinstance(granny, ConnectedSum) and len(granny.summands) == 2
        sq = parse_descriptor("3_1 # -3_1")
        assert isinstance(sq, ConnectedSum) and sq.summands == (
            NamedKnot("3_1", False),
            NamedKnot("3_1", True),
        )
        triple = parse_descriptor("T(2, 3) # 4_1 # 5_2")
        assert isinstance(triple, ConnectedSum) and len(triple.summands) == 3

    def test_invalid_descriptors(self):
        with pytest.raises(KnotDescriptorError):
            parse_descriptor("")
        with pytest.raises(KnotDescriptorError):
            parse_descriptor("not_a_real_knot_xyz")
        with pytest.raises(KnotDescriptorError):
            DTCode((4, 4, 2))


class TestAllBuiltinPrimeKnots:
    """Verify all 36 prime knots (0_1 through 8_21) via BOTH Braid AND DT -> PD -> Tutte 3D."""

    @pytest.mark.parametrize("name", list(BUILTIN_TABLE.keys()))
    def test_braid_and_dt_embeddings_match_alexander_polynomial(self, name):
        entry = BUILTIN_TABLE[name]
        if name == "0_1":
            pts = embed_descriptor(Unknot())
            assert alexander_polynomial_from_polygon(pts) == (1,)
            return

        # 1. Smooth 3D braid embedding
        p_braid = embed_descriptor(BraidWord(entry.braid))
        assert alexander_polynomial_from_polygon(p_braid) == entry.alexander

        # 2. DT -> DMP planar realization -> PD -> Tutte 2D -> 3D lift
        pd_dt = dt_to_pd(DTCode(entry.dt))
        assert alexander_polynomial_from_pd(pd_dt) == entry.alexander
        p_dt = embed_pd(pd_dt)
        assert alexander_polynomial_from_polygon(p_dt) == entry.alexander


class TestArbitraryDescriptorsAndOperations:
    def test_gauss_codes(self):
        # Trefoil extended Gauss code
        g = parse_descriptor("Gauss: O1+ U2+ O3+ U1+ O2+ U3+")
        pd = gauss_to_pd(g)
        assert alexander_polynomial_from_pd(pd) == (1, -1, 1)

        # Unsigned Gauss code for trefoil
        g2 = parse_descriptor("Gauss: [1, -2, 3, -1, 2, -3]")
        pd2 = gauss_to_pd(g2)
        assert alexander_polynomial_from_pd(pd2) == (1, -1, 1)

    def test_rational_knots(self):
        # [3] = 3_1, [2, 2] = 4_1, [2, 2, 1] = 5_2, [3, 2] = 5_2
        assert alexander_polynomial_from_pd(descriptor_to_pd(parse_descriptor("rational: [3]"))) == (1, -1, 1)
        assert alexander_polynomial_from_pd(descriptor_to_pd(parse_descriptor("rational: [2, 2]"))) == (1, -3, 1)
        assert alexander_polynomial_from_pd(descriptor_to_pd(parse_descriptor("rational: [2, 2, 1]"))) == (2, -3, 2)
        assert alexander_polynomial_from_pd(descriptor_to_pd(parse_descriptor("rational: [3, 2]"))) == (2, -3, 2)

    def test_connected_sum_polynomial_multiplicativity(self):
        # Delta(3_1 # 4_1) = (1 - t + t^2) * (1 - 3t + t^2) = 1 - 4t + 5t^2 - 4t^3 + t^4
        pd = descriptor_to_pd(parse_descriptor("3_1 # 4_1"))
        assert alexander_polynomial_from_pd(pd) == (1, -4, 5, -4, 1)
        pts = embed_pd(pd)
        assert alexander_polynomial_from_polygon(pts) == (1, -4, 5, -4, 1)

    def test_mirror_flips_writhe(self):
        pd = descriptor_to_pd(parse_descriptor("3_1"))
        pd_m = mirror_pd(pd)
        assert alexander_polynomial_from_pd(pd_m) == (1, -1, 1)
        w1 = knotty.gauss_writhe(embed_pd(pd))
        w2 = knotty.gauss_writhe(embed_pd(pd_m))
        assert w1 * w2 < 0
        assert abs(abs(w1) - abs(w2)) < 0.2

    def test_high_crossing_dt_and_torus(self):
        # 12-crossing non-alternating knot 12n_1
        dt12 = parse_descriptor("DT: [4, 8, 10, -14, 2, -16, -20, -6, -22, -12, -24, -18]")
        pd12 = descriptor_to_pd(dt12)
        assert format_alexander_polynomial(alexander_polynomial_from_pd(pd12)) == (
            "1 - 5*t + 13*t^2 - 19*t^3 + 13*t^4 - 5*t^5 + t^6"
        )
        assert alexander_polynomial_from_polygon(embed_pd(pd12)) == (1, -5, 13, -19, 13, -5, 1)

        # (3, 7) torus knot (14 crossings!)
        p37 = embed_descriptor(TorusKnot(3, 7))
        alex37 = alexander_polynomial_from_polygon(p37)
        # Delta_{T(3,7)}(t) = (1-t)(1-t^21)/((1-t^3)(1-t^7)) -> degree (3-1)(7-1) = 12
        assert len(alex37) == 13 and alex37[0] == 1 and alex37[-1] == 1
