# knotty

Drop-in arbitrary DNA knot generator and 3D Möbius-energy pre-minimizer for [MDNA](https://github.com/Heezch/mdna).

Give `knotty` any knot descriptor—Rolfsen/Hoste–Thistlethwaite names, torus knots, Artin braids, PD/DT/Gauss codes, rational/2-bridge notations, mirrors, or connected sums—and it builds a $C^2$ closed cubic Bézier curve in 3D, pre-minimizes it under **O'Hara's Möbius energy**, verifies topological preservation via the exact **Alexander polynomial**, and exports clash-free closed control points or `mdna.Nucleic` circular DNA structures. Some familiarity with knot theory is assumed to produce more complex assemblies (knotoids, links, and braids).

## Installation

```bash
pip install -e .
```

Optional extras:
- **MDNA integration**: `pip install mdna` (or install from [Heezch/mdna](https://github.com/Heezch/mdna))
- **Full 12,966-knot catalog (up to 13 crossings)**: `pip install database-knotinfo`
- **3D plotting**: `pip install matplotlib`

## Quick Start

### Drop-in control points for `mdna.make()`

```python
import mdna
import knotty

pts = knotty.control_points("4_1")  # Figure-eight, Möbius pre-minimized
dna = mdna.make(n_bp=250, control_points=pts, circular=True, dLk=0)
```

### One-line circular DNA knot (ready for `dna.minimize()`)

```python
import knotty

# Auto-sizes n_bp so non-local strands clear mdna's exvol_rad=2.0 nm (EV_dist=4.0 nm)
dna = knotty.make_dna("3_1 # -3_1", dLk=0)
dna.minimize(simple=True, exvol_rad=2.0, endpoints_fixed=False)
dna.save_pdb("square_knot")
```

### Pass through fixed points (e.g. a bound protein)

```python
import knotty
from knotty import Anchor

# Base pair 120 of your sequence sits at (3, 14, 3) nm; topology is preserved
dna = knotty.make_dna("3_1", sequence=my_seq, anchors=[Anchor((3, 14, 3), bp=120)])
```

### Arbitrary descriptors & Bézier inspection

```python
import knotty

res = knotty.generate("DT: [4, 8, 10, -14, 2, -16, -20, -6, -22, -12, -24, -18]")  # 12n_1
print(res.summary())

segs = res.bezier_segments  # (M, 4, 3) C^2 cubic Bézier control points
```

## Documentation

| Guide | What's Inside |
|-------|---------------|
| [Knot Descriptors](docs/descriptors.md) | Every supported knot notation (names, torus, braids, PD, DT, Gauss, rational, mirrors, connected sums) |
| [Bézier Curves, Möbius Pre-Minimization & Invariants](docs/mobius-and-bezier.md) | 3D embedding engines, $C^2$ Bézier math, Möbius + WLC bending optimization, collision guard, and Alexander polynomial verification |
| [MDNA Integration](docs/mdna-integration.md) | Drop-in control points, fixed-point anchors, `exvol_rad` / `EVBeads` clash-free sizing, `dLk`, `Shapes.knot`, and MC minimization |
| [API & CLI Reference](docs/api-and-cli.md) | Public Python API (`generate`, `KnotResult`, `ClosedBezierCurve`, invariants) and `knotty` CLI commands |

## License

MIT
