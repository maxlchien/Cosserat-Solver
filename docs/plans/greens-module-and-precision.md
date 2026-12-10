# Plan: Green's function module and call-time precision

**Status: done.** Steps 1–5 merged as PRs #44–#48 (step 4 is Cosserat-Viewer#1). Kept as the record of the plan.

Decided 2026-12-10. Vocabulary: `GLOSSARY.md`. Decisions: ADR-0001, ADR-0002.

## Shape

- `cosserat_solver/greens.py`: `GreensFunction(material, dim=3, backend=Backend.AUTO, openmp=OpenMP.AUTO, precision=Precision.QUAD)`.
  Construction resolves everything once: per-extension availability (fixes `FORTRAN_AVAILABLE` being derived from the 2D extension only), combination validation, kernel selection, material unpacking.
  One method: `evaluate(points: (n, 3), omega: (m,)) -> complex (n, m, 6, 6)`. Elastic is padded to 6×6 here and nowhere else.
  Adapters: Fortran quad, Fortran double, numpy (3D); 2D wrapped as-is behind the same interface.
- `Material(kind, rho, lam, mu, nu, J, lam_c, mu_c, nu_c)`, `Material.elastic(rho, lam, mu)`, `Material.from_dict(...)`. Used internally; the dict signature of `generate_trace` is unchanged and gains `precision=` and `openmp=` kwargs beside the existing bool pair.
- `consts.py`: `Backend {AUTO, FORTRAN, PYTHON}`, `OpenMP {AUTO, ON, OFF}`, `Precision {DOUBLE, QUAD}`, each parsing from its lowercase string.
- The Source spectrum is multiplied in trace synthesis, not inside the Green's function. `cont_ifft` always receives arrays; its try/except scalar fallback is deleted.
- Precision rules: numpy backend is double only. `PYTHON + QUAD` raises at construction. `AUTO` falling back to Python logs one warning naming the effective precision. 2D raises on a non-default precision (2D precision is `digits_precision`).

## Native (PR 3)

- Each 3D kernel body (`dispersion_core`, `cosserat_core`, `elastic_core`) moves to a `*.inc` file unchanged, still written against `rk`.
- Six ~8-line modules instantiate `f64` and `f128` (`use iso_fortran_env, only: rk => real64` / `real128`, then `include`).
- Generic interfaces resolve by argument kind; the `_c.f90` shims take an integer `precision` and convert inputs to that kind; one Python extension per core; the C layer passes one extra int.
- fypp only if templating spreads beyond these three kernels. Candidate #5 (array buffers across the native seam) is a later pass.

## Sequence

1. Merge `spherical_wavefield` into `dev` (merges cleanly; brings the points-batched entry and `spherical_wavefield.py`).
2. PR "greens module": everything in **Shape** except double precision. `greens_wrapper` functions become deprecated shims over the module. `tests/unit-tests/test_greens.py`: contract test parametrized over (material kind, backend) asserting Fortran ≈ numpy at the existing tolerance, plus construction-error cases. Check manually against the branch: viewer `pytest` (incl. `test_single_station_matches_solver_reference`) and the SPECFEMPP `HomogeneousIsotropicCosseratDomain` workflow.
3. PR "precision": include-templating, `Precision.DOUBLE`, optional `precision:` YAML key (default `quad`) and `--precision` CLI flag, parity tests parametrized over precision at the existing tolerance. No accuracy map.
4. Viewer PR: `precision=double` for preview, `quad` for full; libgomp preload import switched from `greens_wrapper` to `greens`.
5. PR: delete the shims and their per-wrapper tests.

## External consumers

- `cosserat-viewer` (`src/cosserat_viewer/compute.py`): uses `consts.MATERIAL_TYPE_*`, `Ricker3D`, `generate_trace(receiver_dict, 3, mtype, material_dict, [src], sim_dict, save_to_file=False)` returning `(times, {"HXX.semd": ...})`, and imports `greens_wrapper` only to preload libgomp. Editable path dependency: it builds its own extensions from this working tree. Unchanged until step 4.
- SPECFEMPP `tests/integration-tests/displacement_tests/Newmark/serial/dim3/HomogeneousIsotropicCosseratDomain` via `Newmark/cosserat_solver.smk`: CLI only (`cosserat-solver --yaml params.yaml --o output`), `backend: fortran`, no precision key, relies on `NET.STA.CHAN.semd/.semr` filenames and `cosserat_solver.log`; traces are committed. No changes needed. Constraints: `precision` stays optional, `backend: fortran` keeps meaning Fortran quad.

## Rejected

GPU path; install-time precision; hand-duplicated kernel files; spectrum truncation (ADR-0001). Details in ADR-0002.

## Measurements behind the decisions (2026-12-07, 128-core node)

- Green's function, Fortran quad: 64 µs/evaluation serial, 8 µs on 32 threads.
- Complex sqrt·exp·divide: 68 ns double vs 3780 ns quad (55×).
- Viewer full task (N=1000, ext=8, 8001 ω, 2 threads): 0.29 s total, 0.29 s Green's function, 0.014 s ifft.
- Spherical wavefield example: ~120 s, independent of f0 (0.5/2/10 Hz); 24.6 M evaluations.
