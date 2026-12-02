# MDNA Integration

`knotty` is designed as a zero-friction drop-in extension for [MDNA](https://github.com/Heezch/mdna) (`mdna` itself is an optional runtime dependency so curve generation and minimization work standalone as well).

## How `knotty` Matches `mdna.SplineFrames`

In `mdna`, `mdna.SplineFrames` fits an open cubic B-spline (`scipy.interpolate.splprep(..., s=0, k=3)`) through `control_points`, meaning closed circular curves must repeat the first point at the end (`pts[-1] == pts[0]`), just like `mdna.Shapes.circle()` and `mdna.Shapes.trefoil()`.

`knotty.control_points()` and `ClosedBezierCurve.to_mdna_control_points()` export arc-length-uniform `(n_points, 3)` arrays in **nanometers** with exact endpoint closure (`pts[-1] == pts[0]`), ready to drop straight into `mdna.make()`.

## Three Ways to Build Knotted DNA

### 1. Drop-in Control Points

```python
import mdna
import knotty

pts = knotty.control_points("5_2", n_bp=300)
dna = mdna.make(n_bp=300, control_points=pts, circular=True, dLk=0)
```

### 2. One-Line DNA Builder (`knotty.make_dna`)

```python
import knotty

# Auto-selects clash-free n_bp for mdna.minimize(exvol_rad=2.0)
dna = knotty.make_dna("4_1", dLk=0)
dna.save_pdb("figure_eight")
```

You can also pass an explicit `sequence` or `n_bp`:

```python
dna = knotty.make_dna("3_1", sequence="GC" * 140, dLk=-2)
```

### 3. Opt-in `mdna.Shapes.knot` Registration

If you want knots directly on `mdna.Shapes`:

```python
import mdna
import knotty

knotty.register_with_mdna()
pts = mdna.Shapes.knot("6_2", n_bp=350)
dna = mdna.make(n_bp=350, control_points=pts, circular=True, dLk=0)
```

## Fixed Points: Anchoring the Knot to a Protein (or Anything Else)

By default knotty returns a centred curve, because Möbius energy has no preferred position or size. If the DNA must reach a known place, such as a protein at `(3, 14, 3)` nm, pass **anchors**. The curve is then built in absolute nanometre coordinates at its physical length `n_bp × 0.34 nm`, and the DNA helical axis passes through every anchor.

```python
import knotty
from knotty import Anchor

# Pass through (3, 14, 3) nm at whichever base pair fits best
dna = knotty.make_dna("3_1", anchors=[(3, 14, 3)])

# Put base pair 120 of *your* sequence (0-based) on the protein
seq = "GATTACA..."  # your 400-bp construct
dna = knotty.make_dna("3_1", sequence=seq, anchors=[Anchor((3, 14, 3), bp=120)], dLk=0)

# Several sites, mixing indexed and free anchors
dna = knotty.make_dna(
    "4_1",
    anchors=[Anchor((3, 14, 3), bp=120), Anchor((20, -4, 10), bp=250), (0, 0, -12)],
)
```

Or keep the intermediate result to inspect the fit:

```python
res = knotty.generate("3_1").anchored([Anchor((3, 14, 3), bp=120)], sequence=seq)
print(res.summary())          # per-anchor base pair, residual, clearance, rigid/deformed
res.anchor_fit.bp_indices     # base pair chosen for each anchor (free anchors included)
dna = res.to_mdna(sequence=seq, dLk=0)
pts = res.to_mdna_points()    # raw control points; pts[0] is base pair 0
```

**How it works.**
1. **Rigid placement.** knotty first searches over rotations, translations, and which base pair is bp 0. It never mirrors the curve, so chirality is preserved. With one anchor, or two indexed anchors that are geometrically compatible, this is exact and leaves the Möbius-minimized shape untouched.
2. **Constrained deformation**, only when rigid placement can't meet every anchor. L-BFGS minimizes Möbius + WLC bending energy plus an anchor penalty on each base pair's true arc-length position. Total length is held exactly, so base-pair spacing stays at 0.34 nm. The continuous strand-crossing guard stays on throughout, so the knot type cannot change, and the Alexander polynomial is re-checked afterwards.

**Sizing.** If `n_bp`/`sequence` is omitted, knotty picks the larger of two sizes: the clash-free size and the size at which the knot naturally spans the anchors. Anchors that cannot be reached raise `ValueError`. That happens when indexed anchors are farther apart than the DNA between them, or when any two anchors are more than half the loop apart. If the anchors are reachable only by squeezing the knot, you get a `UserWarning` reporting the residual and clearance; increase `n_bp`.

**Accuracy and units.** Anchors are met to `tol_nm=0.05` nm on the knotty curve. In the final mdna structure, `dna.frames[bp, 0, 0, :]` lands within about 0.1–0.2 nm, because mdna re-spaces base pairs along its own spline. Anchors are in **nm**, the frame of `dna.frames`. PDB files written by mdna are in Å, so divide PDB coordinates by 10.

**What anchors do *not* do.** An anchor puts the DNA *axis* on a point. It does not keep the rest of the knot out of the protein's volume. To make the DNA wrap a protein surface rather than pierce its centre, place the anchor at the binding site on the protein surface, not at the protein's centre of mass.

CLI: `knotty generate 3_1 --anchor 3,14,3@120 --anchor 10,5,0 --sequence GATT... --out-pdb knot.pdb`

## Clash-Free Sizing & `mdna.minimize(exvol_rad=...)`

In `mdna`'s PMCpy Monte Carlo engine (`EVBeads`), `exvol_rad` is the excluded-volume bead **radius**, so the enforced center-to-center exclusion distance is:

$$\text{EV\_dist} = 2 \times \text{exvol\_rad}$$

At `mdna`'s default `exvol_rad=2.0` nm, non-adjacent strands must be at least **4.0 nm** apart (representing coarse-grained hydrated/screened DNA beads), or `EVBeads` raises `ValueError: Overlap detected in initial configuration!`.

`knotty` handles this automatically using the Gonzalez–Maddocks tube diameter of the Möbius-minimized curve:

- `recommend_n_bp(curve, exvol_rad=2.0)` scales the curve to target clearance `2 * exvol_rad + 0.5` nm (`4.5 nm` by default) at `0.34 nm/bp`.
- For tighter bare-DNA steric clearance ($\approx 2.5\text{ nm} > 2.0\text{ nm}$ B-DNA diameter), pass `exvol_rad=1.0` (or `min_clearance_nm=2.5`).
- If you pass an explicit `n_bp` that causes strand clearance below `2.0 nm`, `build_mdna_nucleic` / `make_dna` emits a `UserWarning` with the recommended clash-free `n_bp`.

### Full Pre-Minimization + Monte Carlo Relaxation Workflow

```python
import knotty

# 1. Generate & Möbius pre-minimize the knot curve, auto-sized for exvol_rad=2.0 nm
res = knotty.generate("3_1")
print(res.summary())

# 2. Build relaxed circular DNA (dLk=0 uses mdna's White–Fuller writhe correction)
dna = res.to_mdna(dLk=0, exvol_rad=2.0)

# 3. Relax with mdna's excluded-volume Monte Carlo minimizer
dna.minimize(simple=True, exvol_rad=2.0, endpoints_fixed=False)

# 4. Verify knot topology is preserved after MC relaxation
axis = dna.frames[:, -1, 0, :]
print("Post-MC Alexander polynomial:", knotty.format_alexander_polynomial(
    knotty.alexander_polynomial_from_polygon(axis)
))
dna.save_pdb("relaxed_trefoil")
```

## Linking Number (`dLk`) Notes

`make_dna()` and `KnotResult.to_mdna()` default to `dLk=0`, which invokes `mdna.Twister.adjust_to_dLk()` so that the base-pair twist compensates for the knot's 3D writhe via the White–Fuller theorem ($Lk = Tw + Wr$). Pass `dLk=None` if you prefer `mdna`'s legacy circular twist behavior, or pass an integer `dLk` (e.g. `dLk=-3`) to introduce supercoiling on top of the knot.
