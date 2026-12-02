"""Command-line interface for knotty."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .anchors import Anchor
from .api import generate
from .tables import list_builtin_knots


def _parse_anchor(text: str) -> Anchor:
    """Parse ``'x,y,z'`` or ``'x,y,z@bp'`` (nm, 0-based base pair)."""
    pos, _, bp = text.partition("@")
    try:
        xyz = [float(v) for v in pos.replace(" ", "").split(",")]
        if len(xyz) != 3:
            raise ValueError
        return Anchor(tuple(xyz), bp=int(bp) if bp.strip() else None)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Anchor must look like 'x,y,z' or 'x,y,z@bp' (nm), got {text!r}.") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="knotty",
        description="Generate arbitrary 3D knots, minimize with Mobius energy, and export to MDNA / PDB.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List built-in prime knots (0-8 crossings).")

    p_gen = sub.add_parser("generate", help="Generate and Mobius-minimize a knot.")
    p_gen.add_argument("descriptor", help="Knot descriptor (e.g. '4_1', '3_1 # -3_1', 'T(3,5)', 'DT: [4,8,10,2,6]').")
    p_gen.add_argument("--no-minimize", action="store_true", help="Skip Mobius energy minimization.")
    p_gen.add_argument("--max-iter", type=int, default=300, help="Max Mobius optimization iterations.")
    p_gen.add_argument("--n-bp", type=int, default=None, help="Target number of DNA base pairs (auto if omitted).")
    p_gen.add_argument(
        "--anchor", type=_parse_anchor, action="append", default=None, metavar="X,Y,Z[@BP]",
        help="Fixed point (nm) the DNA axis must pass through; '@BP' pins a 0-based base pair. Repeatable.",
    )
    p_gen.add_argument("--sequence", type=str, default=None, help="DNA sequence for --out-pdb (sets n_bp).")
    p_gen.add_argument("--dLk", type=int, default=0, help="Target delta linking number for mdna.")
    p_gen.add_argument("--n-points", type=int, default=200, help="Number of exported control points.")
    p_gen.add_argument("--out-npy", type=Path, default=None, help="Save closed control points to .npy file.")
    p_gen.add_argument("--out-pdb", type=str, default=None, help="Build DNA via mdna and save PDB (stem or .pdb).")
    p_gen.add_argument("--plot", type=Path, default=None, help="Save 3D plot image (e.g. knot.png).")

    args = parser.parse_args(argv)

    if args.cmd == "list":
        knots = list_builtin_knots()
        print(f"Built-in prime knots ({len(knots)}): " + ", ".join(knots))
        print("Plus arbitrary T(p,q), braid, PD, DT, Gauss, rational/2-bridge, mirrors, connected sums, and optional database-knotinfo (12,966 knots).")
        return 0

    if args.cmd == "generate":
        res = generate(
            args.descriptor,
            minimize=not args.no_minimize,
            max_iter=args.max_iter,
        )
        if args.anchor:
            res = res.anchored(args.anchor, n_bp=args.n_bp, sequence=args.sequence)
        print(res.summary())

        if args.out_npy is not None:
            pts = res.to_mdna_points(n_points=args.n_points, n_bp=args.n_bp)
            np.save(args.out_npy, pts)
            print(f"Saved control points {pts.shape} -> {args.out_npy}")

        if args.out_pdb is not None:
            stem = args.out_pdb[:-4] if args.out_pdb.endswith(".pdb") else args.out_pdb
            dna = res.to_mdna(
                sequence=args.sequence,
                n_bp=None if args.sequence else args.n_bp,
                dLk=args.dLk,
                n_control_points=args.n_points,
            )
            dna.save_pdb(filename=stem)
            print(f"Saved DNA knot ({dna.n_bp} bp) -> {stem}.pdb")

        if args.plot is not None:
            import matplotlib
            matplotlib.use("Agg")
            fig, _ = res.plot(show_initial=not args.no_minimize)
            fig.savefig(args.plot, dpi=150, bbox_inches="tight")
            print(f"Saved 3D plot -> {args.plot}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
