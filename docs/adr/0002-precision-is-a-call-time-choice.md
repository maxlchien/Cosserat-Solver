# Precision is chosen per call, and both precisions live in one build

The 3D Fortran Green's function was quad precision only, hard-coded as a kind
parameter at build time. The interactive viewer spends essentially all of its
time there, and quad is ~55× slower than double for the complex arithmetic
involved. We decided that Precision (quad or double) is an explicit argument of
the Green's function module, quad stays the default and the reference, and both
kinds are compiled into the same library from a single source body per kernel
(Fortran include-template with one small instantiating module per kind,
generic interfaces resolving by kind).

## Considered options

- **Install-time CMake option** (the common HPC-Fortran convention): rejected
  because the viewer needs double for preview and quad for full output in one
  process, and double-vs-quad parity cannot be tested in one process.
- **Compile the same source twice into two libraries** (FFTW style): works,
  but doubles CMake targets and needs macro-renamed C symbols.
- **fypp templates** (Fortran stdlib convention): the fallback if templating
  spreads beyond the three 3D kernels; not worth a build dependency for three
  files.
- **Hand-maintained per-precision copies** (BLAS/LAPACK style): rejected as
  duplication.
- **Making the numpy backend the double path**: kept in reserve; it conflates
  Precision with Backend and has no OpenMP or batched-points path.
- **GPU offload**: rejected. There is no quad on the GPU, so it presupposes the
  double kernel anyway, and once double exists a viewer task is a few
  milliseconds of CPU work, below launch overhead. Only the batched Spherical
  wavefield is GPU-shaped, and its cost in quad is accepted.
