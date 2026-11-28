# Knot Descriptors

`knotty.parse_descriptor()` accepts both human-readable strings and typed Python dataclasses. All formats can be freely combined with mirrors and connected sums.

## Supported String Formats

| Format | Examples | Notes |
|--------|----------|-------|
| **Rolfsen / HT names** | `"0_1"`, `"3_1"`, `"4_1"`, `"8_19"`, `"11a_1"`, `"K12n888"` | All 36 prime knots up to 8 crossings (`0_1`–`8_21`) are built in. Installing optional `database-knotinfo` or `spherogram` resolves all 12,966 prime knots up to 13 crossings automatically. |
| **Common aliases** | `"unknot"`, `"trefoil"`, `"left_trefoil"`, `"figure-eight"`, `"cinquefoil"`, `"three-twist"`, `"stevedore"`, `"granny"`, `"square"` | Case-insensitive; spaces and hyphens are normalized to underscores. |
| **Torus knots** | `"T(2, 3)"`, `"T(3, 5)"`, `"torus(4, -9)"` | Arbitrary coprime integers $(p, q)$. Negative $p$ or $q$ produces the mirror chirality. Raises `KnotDescriptorError` if $\gcd(|p|, |q|) > 1$ (multi-component link). |
| **Artin braid words** | `"braid: [1, -2, 1, -2]"`, `"braid: s1 s2^-1 s1 s2^-1"`, `"braid: σ1 σ2⁻¹ σ1 σ2⁻¹"`, `"braid: a B a B"`, `"braid: s1^3"` | Positive integers / lowercase letters represent $\sigma_i$; negative / uppercase represent $\sigma_i^{-1}$. Validates that the braid closure is a single-component knot. |
| **Planar Diagram (PD)** | `"PD: [[1,5,2,4],[3,1,4,6],[5,3,6,2]]"`, `"X[1,5,2,4], X[3,1,4,6], X[5,3,6,2]"` | Standard KnotAtlas / SnapPy CCW convention `(a, b, c, d)` where `a -> c` is the under-strand and `(b, d)` is the over-strand. Validated for single component and planarity ($V - E + F = 2$). |
| **Dowker–Thistlethwaite (DT)** | `"DT: [4, 6, 8, 2]"`, `"DT: [4, 8, -12, 2, -14, -16, -6, -10]"`, `"DT: bca"` | Supports signed even integer lists and Thistlethwaite alphabetical codes (`a=2, b=4, ...`, uppercase negative). Realized to a planar PD code automatically via DMP face embedding. |
| **Extended / unsigned Gauss** | `"Gauss: O1+ U2+ O3+ U1+ O2+ U3+"`, `"Gauss: [1, -2, 3, -1, 2, -3]"` | Supports full signed `O`/`U` extended Gauss codes or unsigned signed-integer codes (positive = over, negative = under). |
| **Rational / 2-bridge** | `"rational: [3]"`, `"rational: [2, 2, 1]"`, `"conway: 3 2"`, `"2-bridge(7, 3)"` | Conway continued-fraction terms or $p/q$ rational fraction (validates odd numerator / single component). |
| **Mirrors** | `"-3_1"`, `"3_1*"`, `"m4_1"`, `"mirror(5_2)"`, `"-T(2, 3)"` | Flips chirality (reverses over/under at every crossing). |
| **Connected sums** | `"3_1 # 3_1"`, `"3_1 # -3_1"`, `"T(2, 3) # 4_1 # 5_2"` | Arbitrarily many summands of any descriptor type, composed via exact planar PD splicing. |

## Programmatic Dataclasses

You can also construct descriptors directly in Python and pass them to `knotty.generate()`, `knotty.control_points()`, or `knotty.make_dna()`:

```python
import knotty

k1 = knotty.TorusKnot(3, 5)
k2 = knotty.BraidWord((1, -2, 1, -2))
k3 = knotty.DTCode((4, 8, 10, 2, 6))
k4 = knotty.PDCode(((1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)))
k5 = knotty.RationalKnot((2, 2, 1))
composite = knotty.ConnectedSum((k1, k2.mirror()))

res = knotty.generate(composite)
```

If `spherogram` is installed, `spherogram.Link` objects are also accepted directly by `parse_descriptor()`.

## Built-in Catalog

Call `knotty.list_builtin_knots()` to list the 36 built-in prime knots (`0_1` through `8_21`). For any prime knot from `9_1` through `13n_5110`, either pass its DT/PD/braid code directly or install `database-knotinfo`:

```bash
pip install database-knotinfo
```

Once installed, names like `"10_124"`, `"11a_1"`, or `"12n_888"` resolve automatically with no extra configuration.
