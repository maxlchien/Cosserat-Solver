# CLAUDE.md

Guidance for working in this repository.

## What this is

`cosserat-solver` simulates wave propagation in Cosserat (micropolar) and elastic
media in an **infinite homogeneous medium**. It computes seismograms at specified
receiver locations by evaluating the Fourier-domain Green's function analytically
(Eringen, *Microcontinuum Field Theories*, 1999) — not with a timestep/grid method,
so results are free of grid-discretization error. It computes point seismograms, not
the full wavefield.

3D elastic and Cosserat are tested and implemented. 2D Cosserat has an
implementation whose Fortran backend is checked against the mpmath one, but it has
no reference traces and may be inaccurate.

## Layout

- `src/cosserat_solver/` — the package.
  - `cli.py` — entry point for the `cosserat-solver` console script.
  - `greens.py` — the Green's function module: `GreensFunction(material, dim, backend, openmp, precision)`
    with one `evaluate(points, omega)`; the only place that picks a backend.
  - `material.py` — `Material` (typed material parameters; `Material.from_dict`).
  - `consts.py` — constants plus the `MaterialType`, `Backend`, `OpenMP`, `Precision` enums.
  - `trace_generator.py` — generates traces (accepts the backend/OpenMP/precision options below).
  - `dim3/` — 3D `cosserat`, `elastic`, `dispersion` + their `_*_core_wrapper.py` native wrappers.
    Each Fortran kernel body lives in one `*.inc` file, included by a quad module
    (`<name>.f90`) and a double module (`<name>_f64.f90`).
  - `dim2/` — 2D (no reference traces).
  - `fourier.py`, `ricker.py`, `source.py`, `read_yaml.py`, `spherical_wavefield.py`.
  - `*/CMakeLists.txt`, `fortran_common/` — native (Fortran) sources built via scikit-build-core/CMake.
- `tests/` — `unit-tests/`, `displacement-tests/` (gated), `examples/` (gated).
- `examples/` — runnable examples with Snakemake `Snakefile`s.
- `comparisons/` — solver-vs-SPECFEM comparison setups.

## Backends

Everything that evaluates the Green's function goes through `GreensFunction`
(`greens.py`). Construct it once per material; construction resolves and validates
the backend, OpenMP policy and precision, and `evaluate(points (n, dim), omega (m,))`
returns `(n, m, c, c)` with no further policy work. The Source spectrum is not part of
it; callers multiply it in. See `GLOSSARY.md` and `docs/adr/`.

- **Backend** (`Backend.AUTO | FORTRAN | PYTHON`): Fortran implementations wrapped
  in C and then Python, or a slower Python one (numpy in 3D, mpmath in 2D). The
  Fortran extensions are optional; `fortran_available(dim, material_type)` reports
  each one. `AUTO` falls back to Python with a warning; an explicit `FORTRAN` raises.
- **Precision** (`Precision.QUAD | DOUBLE`): 3D Fortran defaults to quad (the
  reference) and can run double (~10x faster); 3D Python is double only; 2D Fortran
  is quad only; 2D Python takes `digits_precision` instead. A precision the backend
  cannot provide raises, it is never silently lowered. No spectrum truncation
  (ADR-0001); precision is a call-time choice (ADR-0002).
  CLI `--precision quad|double` or YAML `precision:`; omitted means the backend default.
- **OpenMP policy** (`OpenMP.AUTO | ON | OFF`): vectorized Fortran routines use
  OpenMP by default. `GreensFunction` and `generate_trace` take `openmp=`;
  `generate_trace` and the spherical wavefield functions also take the mutually
  exclusive `force_use_openmp` / `force_no_openmp` bools; the CLI takes
  `--force-use-openmp` / `--force-no-openmp`.
- Native signatures: changing a C/Fortran entry point changes what consumers'
  `.so` must match; the cosserat-viewer builds its own extensions from this tree
  (editable path dependency), so it needs a rebuild too.

## Build / install

Use `uv`. After editing **any native (Fortran/C++) code**, rebuild the extensions with:

```
uv pip install -e .
```

`uv sync` alone does **not** rebuild the native extensions — always use the editable
install above to pick up Fortran/CMake changes.

## Testing

Default to the **fast unit tests** during development; run the gated
displacement/example tests only when asked (they take cores and time).

Two ways to run:

- Direct (quick iteration, in the current venv after an editable install):
  ```
  pytest tests/unit-tests
  ```
- Via nox (reinstalls the package first, isolated):
  ```
  nox -s tests                    # unit + regular tests
  nox -s displacement_tests       # gated; optional positional = max cores (default 32)
  ```

Gated suites require explicit flags: `pytest tests --displacement-tests --max-cores=N`.

## Conventions

Enforce the existing style strictly:

- `ruff` lint **and** format govern the codebase (config in `pyproject.toml`).
- `from __future__ import annotations` is required at the top of every module
  (ruff `isort.required-imports`).
- No bare `print` (`T20`) except in the files allowlisted under
  `[tool.ruff.lint.per-file-ignores]` — use `loguru` (`from loguru import logger`) elsewhere.
- Run `pre-commit` before finishing changes:
  ```
  pre-commit run --all-files
  ```
  (ruff check --fix, ruff format, plus the standard hygiene hooks.)

## Usage

Write a `params.yaml`, then:

```
cosserat-solver --yaml <path/to/params.yaml> --o <output-directory>
```

`--o` defaults to `OUTPUT_FILES`. See `README.md` for the full parameter and CLI
reference and the `examples/` Snakemake workflows.

## Agent skills

### Issue tracker

Issues live in GitHub Issues (maxlchien/Cosserat-Solver); use the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.
