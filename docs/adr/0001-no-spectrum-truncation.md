# No heuristic truncation of the frequency spectrum

The inverse transform evaluates the Green's function at every frequency of the
oversampled grid, even where the Source spectrum is numerically negligible
(for a Ricker source at 0.5–10 Hz this is 96–99.8% of the grid). We decided
not to skip those frequencies by a built-in tolerance, because the solver's
value is that results are exact to the Precision the caller asked for, and any
hand-chosen cutoff silently replaces that with an error bound nobody requested.
Speed comes from Precision and vectorization instead.

## Considered options

- **Built-in cutoff** where |spectrum| falls below a fixed fraction of its peak:
  rejected; it makes accuracy depend on a heuristic rather than a choice.
- **Explicit opt-in tolerance argument** defaulting to zero: not rejected
  outright, but deferred; it only makes sense once the Green's function and the
  Spectrum are separated, and double Precision buys more without any accuracy
  policy at all.
