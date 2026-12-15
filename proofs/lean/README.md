# Cell topology proofs

With [elan](https://github.com/leanprover/elan) installed, run from this directory:

```sh
lake build
lake env lean check_axioms.lean
```

The toolchain file pins Lean 4.36.0. There are no external packages. The audit
checks every declaration in the topology module and permits only `propext`,
`Classical.choice` and `Quot.sound` as dependencies.

[Topology.lean](IsolineProofs/Topology.lean) models the Rust tables by hand.
The 16 contour masks are checked with both saddle decisions. A crossing on a
shared edge of two valid cells has degree two. For the 81 classifications of
four corners relative to `[lo, hi)`, each threshold has one start for every
end across that edge. The two candidate perimeter spans reverse exactly.
Rust emits those spans only at domain or nodata boundaries.

These are statements about edge crossings before interpolation, merging exact
threshold hits at corners, or removing degenerate segments. They do not verify
the saddle calculation, line or ring tracing, or the Rust implementation itself.
