"""End-to-end integration tests with Jocelyn Vreede's mdna."""

import subprocess
import sys
import warnings

import numpy as np
import pytest

import knotty
from knotty.invariants import alexander_polynomial_from_polygon

mdna = pytest.importorskip("mdna")


class TestMdnaDropInIntegration:
    @pytest.mark.parametrize(
        "desc,expected_alex",
        [
            ("3_1", (1, -1, 1)),
            ("4_1", (1, -3, 1)),
            ("5_2", (2, -3, 2)),
            ("8_19", (1, -1, 0, 1, 0, -1, 1)),
            ("3_1 # -3_1", (1, -2, 3, -2, 1)),
        ],
    )
    def test_drop_in_control_points_and_make_dna_preserve_knot_topology(self, desc, expected_alex):
        res = knotty.generate(desc, minimize=True, max_iter=200)
        n_bp = res.recommended_n_bp(min_clearance_nm=2.5)

        # Build DNA via drop-in control_points -> mdna.make
        pts = res.to_mdna_points(n_points=200, n_bp=n_bp)
        dna = mdna.make(n_bp=n_bp, control_points=pts, circular=True, dLk=0)

        assert dna.circular is True
        assert dna.n_bp == n_bp

        # Verify the actual DNA helical axis frames realize the EXACT knot!
        axis = dna.frames[:, 0, 0, :]
        assert axis.shape == (n_bp, 3)
        assert alexander_polynomial_from_polygon(axis) == expected_alex

        # Verify no steric overlap (tube diameter >= 2.0 nm B-DNA diameter)
        clearance = knotty.min_nonlocal_distance(axis)
        assert clearance >= 2.0, f"DNA knot {desc} has steric overlap: clearance={clearance:.2f} nm"

        # Verify White-Fuller linking number consistency Lk = Tw + Wr
        lk, wr, tw = dna.get_linking_number()
        assert abs(lk - (tw + wr)) < 0.25

    def test_one_liner_make_dna_auto_n_bp_and_clash_warning(self):
        dna = knotty.make_dna("3_1", dLk=0, max_iter=150)
        assert dna.circular is True
        assert dna.n_bp >= 120
        assert alexander_polynomial_from_polygon(dna.frames[:, 0, 0, :]) == (1, -1, 1)

        # Deliberately tiny n_bp should emit a clash warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _ = knotty.make_dna("4_1", n_bp=60, dLk=0, max_iter=100)
            assert any("steric clashes" in str(msg.message) for msg in w)

    def test_register_with_mdna_shapes(self):
        knotty.register_with_mdna()
        assert hasattr(mdna.Shapes, "knot")
        pts = mdna.Shapes.knot("3_1", n_bp=180, max_iter=150)
        assert pts.shape == (200, 3)
        np.testing.assert_allclose(pts[0], pts[-1], atol=1e-12)
        dna = mdna.make(n_bp=180, control_points=pts, circular=True, dLk=0)
        assert alexander_polynomial_from_polygon(dna.frames[:, 0, 0, :]) == (1, -1, 1)

    def test_pdb_save_and_reload_preserves_knot(self, tmp_path):
        dna = knotty.make_dna("3_1", n_bp=160, dLk=0, max_iter=150)
        pdb_stem = str(tmp_path / "trefoil_dna")
        dna.save_pdb(filename=pdb_stem)

        loaded = mdna.load(filename=pdb_stem + ".pdb", circular=True)
        assert loaded.n_bp == 160
        axis = loaded.get_frames()[:, 0, 0, :]
        assert alexander_polynomial_from_polygon(axis) == (1, -1, 1)

    def test_mdna_mc_minimization_on_mobius_preminimized_knot(self):
        # Mobius pre-minimization + auto n_bp for exvol_rad=2.0 (EV_dist = 4.0 nm)
        # gives a clash-free starting configuration that mdna's excluded-volume
        # Monte Carlo minimizer relaxes without EVBeads overlap errors!
        dna = knotty.make_dna("3_1", dLk=0, exvol_rad=2.0, max_iter=150)
        dna.minimize(simple=True, exvol_rad=2.0, endpoints_fixed=False, dump_every=10)
        axis_after = dna.frames[:, -1, 0, :]
        assert alexander_polynomial_from_polygon(axis_after) == (1, -1, 1)

    def test_cli_smoke(self, tmp_path):
        out_npy = tmp_path / "fig8.npy"
        proc = subprocess.run(
            [sys.executable, "-m", "knotty.cli", "generate", "4_1", "--max-iter", "100", "--out-npy", str(out_npy)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "1 - 3*t + t^2" in proc.stdout
        assert out_npy.exists()
        arr = np.load(out_npy)
        assert arr.shape == (200, 3)
        np.testing.assert_allclose(arr[0], arr[-1], atol=1e-12)
