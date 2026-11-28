# Scientific Assumptions and Matrix Conventions

This document records assumptions that are easy to lose during software
refactoring. It is not a substitute for validation against reference AdNDP,
NBO, and quantum-chemistry calculations.

## AdNDP Working Basis

The AdNDP search operates on NBO NAO density matrices and treats the printed
NAO basis as orthonormal. For a candidate fragment with NAO indices `I`, the
code extracts the residual-density subblock

```text
D_I = D_res[I, I]
```

and solves the ordinary symmetric eigenproblem

```text
D_I u = n u.
```

The largest eigenvalue `n` is the occupation number and `u` is embedded into
the full NAO coefficient vector. This is equivalent to a generalized
eigenproblem only when the working overlap matrix is the identity. An AO or
nonorthogonal backend must introduce the appropriate overlap metric rather than
reusing this implementation unchanged.

## Depletion

An accepted candidate is removed from the residual density by subtracting its
rank-one contribution,

```text
D_res <- D_res - n c c^T,
```

restricted to the candidate subspace. Search-mode behavior depends on when
this subtraction occurs:

- LD evaluates a complete pass before applying accepted depletions.
- FC depletes immediately after each accepted candidate.
- LDFC retains legacy hybrid behavior for reproducibility.

All three modes repeat center-size sweeps until no additional candidate exceeds
the applicable threshold.

## Near-Degenerate Subspaces

When two leading fragment occupations differ by no more than the configured
near-degeneracy tolerance, BOND records a scientific warning because their
individual eigenvectors may be non-unique rotations of the same bonding
subspace. Warning-only behavior is the default.

The optional planar adaptation is deliberately restricted to two-orbital
groups in a reliably planar molecule with sufficient Cartesian s/p NAO
support. If `U` contains the two natural fragment vectors and `R` is reflection
through the molecular plane in the supported NAO basis, BOND diagonalizes

```text
R_sub = U^T R U
```

and rotates `U` into even and odd vectors `Psi`. For a nearly rather than
exactly degenerate pair, the rotated occupation matrix

```text
N_sym = Psi^T D_I Psi
```

can contain a small off-diagonal element. BOND therefore removes the complete
block `Psi N_sym Psi^T`, not only its diagonal rank-one terms. This is exactly
the original contribution `U diag(n) U^T`. The report records the original and
adapted occupations, parity scores, and maximum off-diagonal coupling.

The current implementation does not claim full point-group adaptation and does
not adapt nonplanar, d/f-dominated, or groups larger than two. Those cases retain
the natural fragment eigenvectors and an explanatory warning.

## Spin Channels

Restricted analyses use the total density and a nominal occupation limit of
two. Unrestricted analyses localize alpha and beta densities independently
with a nominal occupation limit of one, then combine their results in reports.
Direct fragment searches and residual rebuilding must use the depleted density
for the requested spin channel.

## Distance Criterion

A multi-atom candidate satisfies a distance cutoff only when every atom pair
in the candidate is within the cutoff. Equivalently, the farthest pair in the
candidate must not exceed the configured distance.

## Active-Space Construction

AdNDP bonding orbitals are not themselves a complete orthogonal molecular-
orbital basis. The current active-space implementation:

1. Builds reference bonding orbitals and phase-designed antibonding guesses.
2. Removes from each multicenter trial antibond the component parallel to its
   source bond.
3. Applies the selected preliminary orthogonalization to each reference block.
4. Projects bonding references into the canonical occupied subspace and
   antibonding/local-virtual references into the canonical virtual subspace.
5. Normalizes each retained projected column and orthogonalizes the bonding
   and antibonding blocks separately.
6. Constructs occupied and virtual complements so the exported projected set
   spans the complete one-particle space for each spin channel.

The preliminary and post-projection orthogonalizations determine the
individual orbitals. Changing their order can alter local groups even when
the final active space spans the same subspace. If a trial block loses
numerical rank, BOND selects independent input columns in input order
before orthogonalization and records the discarded trials.

## Orbital Isosurfaces

The GUI provides two reversible contour definitions. The relative-amplitude
mode uses a user-selected percentage `p_amp` (12 percent by default):

```text
|psi|_iso = p_amp max_grid |psi|.
```

The enclosed-density mode ranks grid points by `|psi|^2` and chooses the
amplitude cutoff whose high-density region contains a user-selected fraction,
90 percent by default. Both percentages can be varied from 1 to 99 percent in
the GUI:

```text
sum_{|psi_i| >= |psi|_iso} |psi_i|^2 w_i
------------------------------------------------ = target fraction.
             sum_i |psi_i|^2 w_i
```

Here `w_i` are three-dimensional trapezoidal weights. Grid spacings are
converted from Angstrom to bohr before integration because the evaluated AO
functions use bohr-based normalization. The occupation number multiplying a
bond density cancels from this ratio, so the same cutoff applies to
`|psi|^2` and `ON |psi|^2`.

The density grid starts from the same coefficient-supported molecular box as
the legacy surface. It expands, while approximately preserving resolution,
when appreciable density reaches a boundary. A density contour is rejected if
diffuse tails remain at the boundary after the bounded expansion. The reported
enclosed fraction can slightly exceed its target because symmetry-equivalent
grid points share the same cutoff value.

This procedure defines a highest-density visualization region on a finite
numerical grid. It is not an atomic population analysis or a replacement for
analytic orbital normalization. Compare surfaces only after checking the
reported grid norm, boundary behavior, and grid sensitivity for diffuse basis
sets.

## Export Validation

Before downstream use, verify at minimum:

- expected orbital count and spin-channel count;
- `C.T @ S @ C` is the identity in the target AO ordering;
- projected bonding occupations are near two (restricted) or one (spin
  resolved), and projected virtual occupations are near zero;
- occupied/virtual leakage and projector-closure diagnostics are within the
  intended tolerance;
- ORCA/Molden basis-function ordering matches the target program;
- the localized orbitals remain chemically recognizable after projection and
  orthogonalization.
