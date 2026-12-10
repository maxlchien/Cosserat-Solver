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
implementation but is untested and may be inaccurate.

## Layout

- `src/cosserat_solver/` — the package.
  - `cli.py` — entry point for the `cosserat-solver` console script.
  - `greens_wrapper.py` — unified Green's-function interface; picks Fortran or Python backend.
  - `trace_generator.py` — generates traces (accepts the OpenMP flags below).
  - `dim3/` — 3D `cosserat`, `elastic`, `dispersion` + their `_*_core_wrapper.py` native wrappers.
  - `dim2/` — 2D (untested).
  - `fourier.py`, `ricker.py`, `source.py`, `read_yaml.py`, `consts.py`, `spherical_wavefield.py`.
  - `*/CMakeLists.txt`, `fortran_common/` — native (Fortran) sources built via scikit-build-core/CMake.
- `tests/` — `unit-tests/`, `displacement-tests/` (gated), `examples/` (gated).
- `examples/` — runnable examples with Snakemake `Snakefile`s.
- `comparisons/` — solver-vs-SPECFEM comparison setups.

## Backends

Green's-function computation has Fortran implementations, wrapped in C and then in
Python. The wrappers support **vectorized** computation over multiple frequencies or
locations, which avoids repeated round-trips into the backend. Vectorized functions
use **OpenMP by default**, and accept arguments to force it on or off.

- Python-level API: `force_use_openmp` / `force_no_openmp` (bools) on
  `trace_generator` and `spherical_wavefield` entry points. They are mutually exclusive.
- CLI: `--force-use-openmp` / `--force-no-openmp` (mutually exclusive).
- The Fortran backend is optional. If the native extensions are not built,
  `greens_wrapper` falls back to a slower Python implementation and emits a warning
  (`FORTRAN_AVAILABLE` / `HAS_FORTRAN` reflect availability).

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
