# API & CLI Reference

## High-Level Functions

### `knotty.generate(descriptor, **options) -> KnotResult`

Generate a 3D knot curve from any descriptor, optionally minimize its Möbius energy, and verify topology.

Key keyword arguments:
- `minimize: bool = True` — Run 3D Möbius + WLC bending pre-minimization.
- `n_bezier_segments: int | None = None` — Number of $C^2$ cubic Bézier segments (auto-selected without collapsing tight crossings if `None`).
- `samples_per_segment: int = 2` — Quadrature points per Bézier segment during optimization.
- `max_iter: int = 300` — Maximum L-BFGS-B iterations.
- `w_uniform: float = 0.5` — Scale-invariant arc-length uniformity regularizer weight.
- `w_bend: float = 0.1` — Scale-invariant WLC DNA bending energy weight (`0.0` for pure Möbius energy).
- `mode: str = "bezier"` — `"bezier"` (optimize Bézier/B-spline control points directly) or `"polygon"`.
- `embed_method: str = "auto"` — `"auto"` or `"pd"` (force universal PD Tutte + lift).
- `verify_topology: bool = True` — Check exact Alexander polynomial before and after minimization.
- `check_collisions: bool = True` — Enable continuous 3D strand-crossing collision guard.

### `knotty.control_points(descriptor, *, n_points=200, n_bp=None, target_length_nm=None, minimize=True, **kwargs) -> np.ndarray`

Drop-in control-point generator returning a closed `(n_points, 3)` array (`pts[-1] == pts[0]`) for `mdna.make(control_points=..., circular=True)`.

### `knotty.make_dna(descriptor, *, sequence=None, n_bp=None, dLk=0, bp_per_turn=10.5, exvol_rad=2.0, **kwargs) -> mdna.Nucleic`

One-line circular DNA knot builder returning an `mdna.Nucleic` object.

`make_dna` and `control_points` also accept `anchors=[...]`: `knotty.Anchor((x, y, z), bp=None)` objects or bare `(x, y, z)` triples in nm that the DNA axis must pass through. `make_dna` also accepts `anchor_kwargs={...}` for `anchor_curve`. See [Fixed Points](mdna-integration.md#fixed-points-anchoring-the-knot-to-a-protein-or-anything-else).

### `knotty.anchor_curve(curve, anchors, n_bp, *, tol_nm=0.05, max_iter=1500, ...) -> AnchorFit`

Low-level fitter behind `KnotResult.anchored`. It places, and if needed deforms, a curve so base pairs sit on the anchors. Returns `AnchorFit` with `.curve` (absolute nm, bp 0 at `u = 0`), `.n_bp`, `.bp_indices`, `.residuals_nm`, `.max_residual_nm`, `.clearance_nm`, `.deformed`. `knotty.recommend_n_bp_for_anchors(curve, anchors)` gives the smallest `n_bp` at which the knot spans the anchors.

### `knotty.register_with_mdna() -> None`

Attaches `knotty.control_points` as `mdna.Shapes.knot`.

---

## Core Classes

### `KnotResult`

Returned by `knotty.generate()`:
- `.descriptor` — Parsed `KnotDescriptor`
- `.bezier_curve` — `ClosedBezierCurve` instance
- `.bezier_segments` — `(M, 4, 3)` NumPy array of explicit cubic Bézier control points
- `.initial_energy`, `.final_energy`, `.energy_history` — Discrete Möbius energy diagnostics
- `.initial_alexander`, `.final_alexander`, `.alexander_str`, `.topology_verified` — Exact Alexander polynomial verification
- `.writhe`, `.ropelength_proxy` — 3D Gauss writhe and Gonzalez–Maddocks ropelength
- `.recommended_n_bp(exvol_rad=2.0, min_clearance_nm=None)` — Clash-free B-DNA base-pair count
- `.clearance_nm(n_bp)` — Minimum tube diameter (nm) when scaled to `n_bp`
- `.to_mdna_points(n_points=200, n_bp=None)` — Closed control points for `mdna.make`
- `.to_mdna(**kwargs)` — Build `mdna.Nucleic` directly
- `.anchored(anchors, *, n_bp=None, sequence=None, **fit_kwargs)` — Copy whose DNA axis passes through fixed points; exports then keep absolute position (`.anchor_fit` holds diagnostics)
- `.summary()` — Formatted diagnostic report
- `.plot(show_initial=False, ax=None)` — 3D matplotlib visualization

### `ClosedBezierCurve`

$C^2$ periodic piecewise cubic Bézier curve backed by periodic cubic B-spline control points:
- `ClosedBezierCurve.from_polygon(points, n_segments=None, interpolate=False)`
- `.segments` — `(M, 4, 3)` cubic Bézier control points
- `.evaluate(u)`, `.derivative(u, order=1)`, `.curvature(u)`, `.arc_length()`
- `.sample(n_points=200, uniform_arclength=True, closed_endpoint=False)`
- `.scaled(factor)`, `.scaled_to_length(target_length)`
- `.to_mdna_control_points(n_points=200, n_bp=None, target_length_nm=None)`

---

## Low-Level Energy & Invariant Functions

- `knotty.mobius_energy(points)` / `knotty.mobius_energy_and_grad(points)`
- `knotty.minimize_mobius(points, **kwargs) -> MinimizationResult`
- `knotty.polygon_to_pd(points, simplify=True)`
- `knotty.alexander_polynomial_from_pd(crossings)` / `knotty.alexander_polynomial_from_polygon(points)`
- `knotty.format_alexander_polynomial(coeffs)`
- `knotty.gauss_writhe(points)`
- `knotty.min_nonlocal_distance(points)` / `knotty.ropelength_estimate(points)`

---

## Command-Line Interface

`knotty` installs a `knotty` entry point (also runnable as `python -m knotty.cli`):

```bash
# List built-in prime knots
knotty list

# Inspect a knot and print Möbius energy, Alexander polynomial, writhe, and recommended n_bp
knotty generate "5_2"

# Export closed control points (.npy) and a 3D plot (.png)
knotty generate "3_1 # -3_1" --out-npy square_knot.npy --plot square_knot.png

# Build circular DNA via mdna and save directly to PDB
knotty generate "8_19" --out-pdb knot_8_19.pdb --dLk 0

# Force base pair 120 through (3, 14, 3) nm and let any base pair pass (10, 5, 0) nm
knotty generate "3_1" --anchor 3,14,3@120 --anchor 10,5,0 --n-bp 400 --out-pdb anchored.pdb
```
