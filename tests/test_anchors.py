"""Tests for positional anchors (forcing the knot through fixed 3D points)."""

import contextlib
import io
import warnings

import numpy as np
import pytest

import knotty
from knotty import Anchor
from knotty.anchors import (
    _arc_points,
    as_anchors,
    base_pair_positions,
    bspline_basis_rows,
)
from knotty.cli import main as cli_main
from knotty.invariants import alexander_polynomial_from_polygon


@pytest.fixture(scope="module")
def trefoil():
    return knotty.generate("3_1", max_iter=150)


@pytest.fixture(scope="module")
def fig8():
    return knotty.generate("4_1", max_iter=150)


def _bp_errors(res):
    fit = res.anchor_fit
    pos = base_pair_positions(res.bezier_curve, fit.n_bp, fit.bp_indices)
    return np.linalg.norm(pos - fit.positions, axis=1)


class TestAnchorInputs:
    def test_normalisation(self):
        assert as_anchors((3, 14, 3)) == [Anchor((3.0, 14.0, 3.0))]
        assert as_anchors([(1, 2, 3), Anchor((4, 5, 6), bp=7)])[1].bp == 7
        with pytest.raises(ValueError):
            Anchor((1, 2))
        with pytest.raises(ValueError):
            Anchor((1, 2, 3), bp=-1)

    def test_basis_rows_match_evaluate(self, trefoil):
        c = trefoil.bezier_curve
        u = np.random.default_rng(0).random(7)
        W = bspline_basis_rows(c.n_segments, u)
        assert np.allclose(W @ c.bspline_control_points, c.evaluate(u))

    def test_arc_point_vjp_matches_finite_differences(self, trefoil):
        P = trefoil.bezier_curve.sample(60, uniform_arclength=False)
        fr = np.array([0.13, 0.71])
        V = np.random.default_rng(1).normal(size=(2, 3))
        _, vjp = _arc_points(P, fr)
        g = vjp(V)
        d = np.random.default_rng(2).normal(size=P.shape)
        h = 1e-6
        fd = (np.sum(_arc_points(P + h * d, fr)[0] * V) - np.sum(_arc_points(P - h * d, fr)[0] * V)) / (2 * h)
        assert abs(fd - np.sum(g * d)) < 1e-5


class TestAnchoredGeometry:
    @pytest.mark.parametrize(
        "anchors",
        [
            [(3, 14, 3)],
            [Anchor((3, 14, 3), bp=120)],
            [Anchor((3, 14, 3), bp=20), Anchor((10, 5, 0), bp=60)],
        ],
    )
    def test_rigid_cases_are_exact_and_keep_shape(self, trefoil, anchors):
        res = trefoil.anchored(anchors, n_bp=400)
        fit = res.anchor_fit
        assert not fit.deformed
        assert fit.max_residual_nm < 0.05
        assert np.max(_bp_errors(res)) < 0.05
        assert res.topology_verified is True
        assert abs(res.bezier_curve.arc_length() / (400 * 0.34) - 1.0) < 1e-4
        for a, b in zip(fit.anchors, fit.bp_indices, strict=True):
            if a.bp is not None:
                assert b == a.bp

    def test_deformation_meets_many_anchors_and_preserves_topology(self, fig8):
        anchors = [
            Anchor((3, 14, 3), bp=20),
            Anchor((10, 5, 0), bp=60),
            Anchor((-5, 0, 4), bp=150),
            (0, 8, -6),
        ]
        res = fig8.anchored(anchors, n_bp=400)
        fit = res.anchor_fit
        assert fit.deformed
        assert fit.max_residual_nm < 0.05
        assert res.topology_verified is True
        assert res.final_alexander == (1, -3, 1)
        # Length is held exactly so bp spacing stays at the 0.34 nm rise.
        assert abs(res.bezier_curve.arc_length() / (400 * 0.34) - 1.0) < 1e-3
        assert fit.clearance_nm > 2.0

    def test_export_keeps_absolute_position(self, trefoil):
        res = trefoil.anchored([Anchor((3, 14, 3), bp=0)], n_bp=300)
        pts = res.to_mdna_points(n_points=150)
        assert np.allclose(pts[0], pts[-1])
        assert np.linalg.norm(pts[0] - [3, 14, 3]) < 0.05
        with pytest.raises(ValueError):
            res.to_mdna_points(n_bp=301)

    def test_control_points_with_anchors(self):
        pts = knotty.control_points("3_1", n_bp=300, max_iter=100, anchors=[Anchor((3, 14, 3), bp=0)])
        assert np.linalg.norm(pts[0] - [3, 14, 3]) < 0.05

    def test_auto_n_bp_and_sequence(self, trefoil):
        auto = trefoil.anchored([(0, 0, 0), (40, 0, 0)])
        assert auto.anchor_fit.n_bp >= trefoil.recommended_n_bp()
        assert auto.anchor_fit.max_residual_nm < 0.05
        seq = "ACGT" * 80
        res = trefoil.anchored([Anchor((1, 2, 3), bp=5)], sequence=seq)
        assert res.anchor_fit.n_bp == len(seq)

    def test_infeasible_anchors_raise(self, trefoil):
        with pytest.raises(ValueError, match="separates them"):
            trefoil.anchored([Anchor((0, 0, 0), bp=0), Anchor((50, 0, 0), bp=10)], n_bp=300)
        with pytest.raises(ValueError, match="half"):
            trefoil.anchored([(0, 0, 0), (80, 0, 0)], n_bp=300)
        with pytest.raises(ValueError, match="out of range"):
            trefoil.anchored([Anchor((0, 0, 0), bp=300)], n_bp=300)

    def test_overconstrained_warns(self, trefoil):
        anchors = [(3, 14, 3), (10, 5, 0), (-5, 0, 4), (0, 8, -6)]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = trefoil.anchored(anchors, n_bp=200, max_iter=300)
        assert any(issubclass(x.category, UserWarning) for x in w)
        assert res.topology_verified is True  # never at the cost of the knot type


def test_cli_anchor_option(tmp_path):
    out = tmp_path / "pts.npy"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli_main(
            ["generate", "3_1", "--max-iter", "100", "--n-bp", "300",
             "--anchor", "3,14,3@0", "--out-npy", str(out)]
        )
    assert rc == 0
    assert "Anchored:" in buf.getvalue()
    pts = np.load(out)
    assert np.linalg.norm(pts[0] - [3, 14, 3]) < 0.05


def test_mdna_anchor_end_to_end():
    pytest.importorskip("mdna")
    seq = ("GATTACA" * 60)[:400]
    with contextlib.redirect_stdout(io.StringIO()):
        dna = knotty.make_dna("3_1", sequence=seq, anchors=[Anchor((3, 14, 3), bp=120)], max_iter=150)
    axis = dna.frames[:, 0, 0, :]
    assert dna.n_bp == len(seq)
    assert np.linalg.norm(axis[120] - [3, 14, 3]) < 0.34  # within one base-pair rise
    assert alexander_polynomial_from_polygon(axis) == (1, -1, 1)
