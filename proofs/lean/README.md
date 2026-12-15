# Cell topology proofs

With [elan](https://github.com/leanprover/elan) installed, run from this directory:

```sh
lake build
lake env lean check_axioms.lean
```

The toolchain file pins Lean 4.36.0. There are no external packages. The audit
requires exactly 13 named theorems and rejects custom axioms. It checks the
axiom dependencies of every theorem, definition and opaque declaration in the
topology module, including generated auxiliaries. Only `propext`,
`Classical.choice` and `Quot.sound` are allowed.

[Topology.lean](IsolineProofs/Topology.lean) verifies local invariants of
handwritten cell tables **before interpolation, snapping threshold hits to
corners, or cancelling segments**. It does not prove equivalence to Rust,
saddle selection, global topology, or numerical accuracy.

The proofs cover all 16 contour masks with both saddle choices. For masks 5
and 10 they pin the exact directed segment pairs for each choice. A crossing
on a shared edge of two valid cells has degree two.

For all 81 classifications of four corners relative to `[lo, hi)`, each
threshold has one start for every end across a shared edge. On a border,
the proofs compare the perimeter table with an independent specification
that clips each endpoint to the band. An inside-to-inside edge keeps both
corners. A below-to-above edge keeps only the span from `lo` to `hi`, so
neither grid corner contributes flow. Reversing a side reverses its span.
Interior edges contribute no perimeter span.
