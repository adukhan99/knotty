# Bézier Curves, Möbius Pre-Minimization & Invariants

`knotty` works entirely on smooth 3D curves until the final `mdna` point-export step. The pipeline has four stages:

```text
Descriptor ──▶ Initial 3D Embedding ──▶ C² Cubic Bézier ──▶ Möbius + WLC Pre-Min ──▶ Topological Verification
```

## 1. Initial 3D Embedding (`knotty.planar`, `knotty.embed`)

Depending on the descriptor type, `knotty` selects a guaranteed self-intersection-free initial 3D curve:

- **Torus knots `T(p, q)`** — Analytic trigonometric curve on a torus with chirality matched to standard right-handed convention (`T(2, 3)` has positive writhe).
- **Artin braid words** — Smooth closed 3D braid with $C^2$ cosine radial swaps and sinusoidal $z$-bumps matching Artin crossing handedness.
- **Universal PD / DT / Gauss / Rational / Connected sums** —
  1. DT and Gauss codes are realized as planar PD codes using a 4-regular straight-through **Demoucron–Malgrange–Pertuiset (DMP)** face-embedding algorithm (validating Euler characteristic $V - E + F = 2$).
  2. Every strand arc is subdivided with two interior vertices (eliminating self-loops and multi-edges), every interior face is star-triangulated, and **Tutte's barycentric spring embedding** solves a single sparse linear system to yield a provably crossing-free 2D straight-line drawing preserving exact CCW cyclic orders.
  3. Crossing vertices are lifted to $+h_c$ (over-strand) and $-h_c$ (under-strand) while subdivision vertices remain at $z = 0$, giving an exact 3D ambient-isotopic lift for any crossing number.

By default, named knots use their minimal-crossing DT diagram through the Tutte pipeline (pass `embed_method="pd"` to force the PD Tutte pipeline on any descriptor).

## 2. $C^2$ Closed Cubic Bézier Curve (`knotty.bezier.ClosedBezierCurve`)

A periodic uniform cubic B-spline with $M$ control points $B \in \mathbb{R}^{M \times 3}$ uniquely defines $M$ $C^2$-continuous cubic Bézier segments of shape `(M, 4, 3)` with no extra continuity constraints:

- Evaluating the curve at $Q = s M$ quadrature points is a constant linear map $P = A B$.
- Any gradient $\nabla_P E$ computed on the curve pulls back directly to the Bézier/B-spline control points via $\nabla_B E = A^T \nabla_P E$.
- Non-uniform Tutte polygons are preserved via variation-diminishing B-spline control points (never crushing tight interior crossings with premature uniform resampling).

## 3. Möbius Energy + DNA Bending Pre-Minimization (`knotty.mobius`)

### Discrete Möbius Energy

`knotty` implements O'Hara's scale- and Möbius-invariant knot energy via the **Kusner–Sullivan midpoint quadrature**:

$$E_M(P) = \sum_{i \neq j} \left(\frac{1}{\|m_i - m_j\|^2} - \frac{1}{d_{ij}^2}\right) \ell_i \ell_j$$

where $m_i$ is the midpoint of edge $i$, $\ell_i$ is its length, and $d_{ij}$ is the shortest intrinsic geodesic distance along the closed loop.

- Fully vectorized $O(N^2)$ NumPy evaluation with **exact analytic gradients** (including the full implicit $\partial d_{ij} / \partial \ell_k$ geodesic derivatives computed via cyclic prefix sums, verified against central finite differences to $< 10^{-8}$ relative error).
- Converges to $E_M(\text{circle}) = 4.0$ and $E_M(3_1) \approx 75.7$ (classic Kusner–Sullivan trefoil benchmark $\approx 74.41$).

### DNA Worm-Like Chain Bending Regularizer (`w_bend`)

Pure Möbius energy has two mathematical properties that are undesirable for DNA pre-minimization:
1. **Non-compact Möbius invariance** allows sphere inversions to pinch one lobe while keeping $E_M$ unchanged.
2. **Freedman–He–Wang pull-tight** causes composite knots ($K_1 \# K_2$) to shrink one factor knot down to a point.

To resolve both while matching double-stranded DNA elasticity, `minimize_mobius()` adds a scale-invariant discrete **Worm-Like Chain (WLC) bending energy** with exact analytic gradients:

$$E_{\text{bend}}(P) = L \int \kappa(s)^2 \, ds \approx 4 L \sum_{i=0}^{N-1} \frac{1 - \hat{e}_{i-1} \cdot \hat{e}_i}{\ell_{i-1} + \ell_i}$$

- Default `w_bend=0.1` produces plump, balanced, symmetric shapes for both prime and composite knots (and relaxes achiral knots like `4_1`, `6_3`, and `3_1 # -3_1` to near-zero writhe).
- Set `w_bend=0.0` to study pure mathematical Möbius energy minimization.

### Continuous 3D Collision Guard

During L-BFGS-B optimization, a per-iteration callback checks consecutive iterates with an **exact cubic coplanarity continuous collision test** (`step_causes_strand_crossing`). If a step attempts to pass one strand across another, the optimizer immediately interrupts, backtracks to a safe collision-free step, and restarts with a tighter trust box.

## 4. Topological & Geometric Invariants (`knotty.invariants`)

Every `generate()` call (with `verify_topology=True`) verifies the knot before and after minimization:

- **Exact Alexander Polynomial $\Delta_K(t)$**: Projects the 3D curve onto a generic plane, extracts the PD code, simplifies with Reidemeister I & II moves, builds the Wirtinger/Fox free calculus matrix over $\mathbb{Z}[t]$, and computes its determinant via **exact fraction-free Bareiss elimination** in Python `int` arithmetic (zero floating-point rounding error).
- **Exact 3D Gauss Writhe**: Vectorized Klenin–Langowski solid-angle integral (`gauss_writhe`).
- **Gonzalez–Maddocks Tube Diameter & Ropelength**: Exact tangent-point diameter $D_{\text{tp}}(x_i, x_j) = \|x_j - x_i\|^2 / \|(x_j - x_i) \times \hat{t}_i\|$ (`min_nonlocal_distance`) and ropelength $2 L / D_{\text{tube}}$ (`ropelength_estimate`, giving $2\pi \approx 6.283$ for a round circle).
