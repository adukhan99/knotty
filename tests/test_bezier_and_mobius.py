"""Tests for ClosedBezierCurve, exact Mobius & bending gradients, collision detection, and minimization."""

import numpy as np
import pytest

import knotty
from knotty.bezier import ClosedBezierCurve
from knotty.embed import embed_descriptor, embed_unknot
from knotty.invariants import _try_project_to_pd
from knotty.mobius import (
    bending_energy_and_grad,
    mobius_energy,
    mobius_energy_and_grad,
    step_causes_strand_crossing,
)


class TestBezierCurve:
    def test_c2_continuity_and_closure(self):
        pts = embed_descriptor(knotty.parse_descriptor("T(2, 3)"), n_points=48)
        curve = ClosedBezierCurve.from_polygon(pts, n_segments=32, interpolate=True)
        segs = curve.segments
        assert segs.shape == (32, 4, 3)

        # C^0: end of segment k equals start of segment k+1
        np.testing.assert_allclose(segs[:, 3, :], np.roll(segs[:, 0, :], -1, axis=0), atol=1e-12)
        # C^1: outgoing handle matches incoming handle
        t_out = segs[:, 3, :] - segs[:, 2, :]
        t_in = np.roll(segs[:, 1, :] - segs[:, 0, :], -1, axis=0)
        np.testing.assert_allclose(t_out, t_in, atol=1e-12)

        # Closed mdna control points have exact endpoint closure and uniform spacing
        ctrl = curve.to_mdna_control_points(n_points=120, n_bp=150)
        assert ctrl.shape == (120, 3)
        np.testing.assert_allclose(ctrl[0], ctrl[-1], atol=1e-12)
        seg_lens = np.linalg.norm(np.diff(ctrl, axis=0), axis=1)
        assert np.std(seg_lens) / np.mean(seg_lens) < 0.01
        assert abs(np.sum(seg_lens) - 150 * 0.34) < 0.2


class TestExactGradientsAndPhysics:
    def test_mobius_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(123)
        pts = embed_descriptor(knotty.parse_descriptor("T(2, 3)"), n_points=28)
        pts = pts + 0.06 * rng.normal(size=pts.shape)

        E0, G_ana = mobius_energy_and_grad(pts)
        assert np.isfinite(E0) and E0 > 0

        eps = 1e-6
        G_fd = np.zeros_like(pts)
        for i in range(len(pts)):
            for d in range(3):
                p_p = pts.copy()
                p_p[i, d] += eps
                p_m = pts.copy()
                p_m[i, d] -= eps
                G_fd[i, d] = (mobius_energy(p_p) - mobius_energy(p_m)) / (2.0 * eps)

        rel_err = np.linalg.norm(G_ana - G_fd) / np.linalg.norm(G_fd)
        assert rel_err < 1e-7, f"Mobius analytic gradient mismatch: rel_err={rel_err:.2e}"
        # Energy-only helper must match energy-and-grad exactly
        assert abs(mobius_energy(pts) - E0) < 1e-12

    def test_collinear_overlapping_projection_rejected(self):
        # Two non-adjacent segments overlap collinearly when projected along z
        poly = np.array([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.5],
            [1.5, 0.0, 1.0],
            [-0.5, 0.0, 1.0],
            [-0.5, -1.0, 0.5],
        ])
        assert _try_project_to_pd(poly, np.array([0.0, 0.0, 1.0])) is None
        # Non-degenerate fallback direction still succeeds
        assert knotty.alexander_polynomial_from_polygon(poly) == (1,)

    def test_bending_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(456)
        pts = embed_descriptor(knotty.parse_descriptor("T(2, 3)"), n_points=28)
        pts = pts + 0.06 * rng.normal(size=pts.shape)

        E0, G_ana = bending_energy_and_grad(pts)
        assert np.isfinite(E0) and E0 > 0

        eps = 1e-6
        G_fd = np.zeros_like(pts)
        for i in range(len(pts)):
            for d in range(3):
                p_p = pts.copy()
                p_p[i, d] += eps
                p_m = pts.copy()
                p_m[i, d] -= eps
                G_fd[i, d] = (bending_energy_and_grad(p_p)[0] - bending_energy_and_grad(p_m)[0]) / (2.0 * eps)

        rel_err = np.linalg.norm(G_ana - G_fd) / np.linalg.norm(G_fd)
        assert rel_err < 1e-7, f"Bending analytic gradient mismatch: rel_err={rel_err:.2e}"

    def test_mobius_scale_invariance_and_circle_limit(self):
        c1 = embed_unknot(128)
        c2 = c1 * 7.3 + np.array([10.0, -5.0, 2.0])
        assert abs(mobius_energy(c1) - mobius_energy(c2)) < 1e-10
        assert abs(mobius_energy(embed_unknot(256)) - 4.0) < 0.08
        assert abs(knotty.ropelength_estimate(embed_unknot(256)) - 2.0 * np.pi) < 0.01

    def test_continuous_collision_detector(self):
        # Two segments passing right through each other on a 6-gon
        P_old = np.array([
            [-1.0, 0.0,  0.2],
            [ 1.0, 0.0,  0.2],
            [ 1.0, 1.0,  0.0],
            [ 0.0, 1.0, -0.2],
            [ 0.0, -1.0, -0.2],
            [-1.0, -1.0, 0.0],
        ])
        P_cross = P_old.copy()
        P_cross[0, 2] = -0.2
        P_cross[1, 2] = -0.2
        P_cross[3, 2] = 0.2
        P_cross[4, 2] = 0.2
        assert step_causes_strand_crossing(P_old, P_cross) is True

        # Small safe perturbation does not cross
        P_safe = P_old.copy()
        P_safe[0, 2] += 0.05
        assert step_causes_strand_crossing(P_old, P_safe) is False


class TestMobiusMinimization:
    @pytest.mark.parametrize(
        "desc,expected_alex",
        [
            ("3_1", (1, -1, 1)),
            ("4_1", (1, -3, 1)),
            ("5_2", (2, -3, 2)),
            ("6_1", (2, -5, 2)),
            ("8_19", (1, -1, 0, 1, 0, -1, 1)),
            ("3_1 # 3_1", (1, -2, 3, -2, 1)),
            ("3_1 # -3_1", (1, -2, 3, -2, 1)),
            ("T(3, 5)", (1, -1, 0, 1, -1, 1, 0, -1, 1)),
            ("Gauss: O1+ U2+ O3+ U1+ O2+ U3+", (1, -1, 1)),
            ("DT: [4, 8, 10, -14, 2, -16, -20, -6, -22, -12, -24, -18]", (1, -5, 13, -19, 13, -5, 1)),
        ],
    )
    def test_minimization_decreases_energy_and_preserves_topology(self, desc, expected_alex):
        res = knotty.generate(desc, minimize=True, max_iter=200)
        assert res.topology_verified is True
        assert res.final_alexander == expected_alex
        assert res.final_energy < res.initial_energy
        assert res.ropelength_proxy < 350.0

    def test_pure_mobius_trefoil_hits_classic_benchmark(self):
        # Classic Kusner-Sullivan Mobius energy minimum of 3_1 is ~74.41
        res = knotty.generate("3_1", minimize=True, w_bend=0.0, max_iter=250)
        assert res.topology_verified is True
        assert 73.5 <= res.final_energy <= 77.5
        assert abs(res.writhe - 3.35) < 0.3

    def test_achiral_knots_minimize_to_near_zero_writhe(self):
        for name in ("4_1", "6_3", "3_1 # -3_1"):
            res = knotty.generate(name, minimize=True, max_iter=250)
            assert res.topology_verified is True
            assert abs(res.writhe) < 0.25, f"Expected near-zero writhe for achiral {name}, got {res.writhe}"

    def test_polygon_mode_also_works(self):
        res = knotty.generate("3_1", minimize=True, mode="polygon", max_iter=150)
        assert res.topology_verified is True
        assert res.minimization is not None and res.minimization.collision_free is True
        assert res.final_energy < res.initial_energy

    def test_collision_free_flag_reflects_check_collisions(self):
        res = knotty.generate("3_1", minimize=True, check_collisions=False, max_iter=80)
        assert res.minimization is not None and res.minimization.collision_free is None
        assert res.topology_verified is True
