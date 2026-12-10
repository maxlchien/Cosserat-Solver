"""
The Green's function module: the one place that evaluates the Green's function.

Construct a :class:`GreensFunction` once per Material. Construction resolves the
Backend, OpenMP policy and Precision and validates the combination; after that,
:meth:`GreensFunction.evaluate` does no policy work at all::

    greens = GreensFunction(Material.from_dict(params, "cosserat"))
    G = greens.evaluate(points, omega)  # (n_points, n_omega, 6, 6)

The Source spectrum is not part of the Green's function; callers multiply it in.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from loguru import logger

from cosserat_solver import consts
from cosserat_solver.consts import (
    DIMENSION_2D,
    DIMENSION_3D,
    Backend,
    MaterialType,
    OpenMP,
    Precision,
)
from cosserat_solver.material import Material

# Kernel: (points of shape (n, dim), omega of shape (m,)) -> complex (n, m, c, c)
Kernel = Callable[[np.ndarray, np.ndarray], np.ndarray]
# PointKernel: (x of shape (dim,), omega of shape (m,)) -> complex (m, c, c)
PointKernel = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _per_point(point_kernel: PointKernel, components: int) -> Kernel:
    """Lift a single-point kernel to a points kernel for backends that cannot batch."""

    def kernel(points: np.ndarray, omega: np.ndarray) -> np.ndarray:
        out = np.empty(
            (points.shape[0], omega.shape[0], components, components),
            dtype=np.complex128,
        )
        for i, x in enumerate(points):
            out[i] = point_kernel(x, omega)
        return out

    return kernel


# Precisions each backend can evaluate at, per dimension; the first is the default.
# The 2D Python backend is governed by ``digits_precision`` (mpmath) instead, so it
# accepts no Precision.
_SUPPORTED_PRECISIONS = {
    (DIMENSION_3D, Backend.FORTRAN): (Precision.QUAD, Precision.DOUBLE),
    (DIMENSION_3D, Backend.PYTHON): (Precision.DOUBLE,),
    (DIMENSION_2D, Backend.FORTRAN): (Precision.QUAD,),
    (DIMENSION_2D, Backend.PYTHON): (),
}


def fortran_available(dim: int, material_type: MaterialType | int | str) -> bool:
    """Whether the native extension for this dimension and Material kind is built."""
    material_type = MaterialType.parse(material_type)
    if dim == DIMENSION_2D:
        from cosserat_solver.dim2._integrator_core_wrapper import (  # noqa: PLC0415
            HAS_FORTRAN,
        )

        return HAS_FORTRAN
    if material_type == MaterialType.ELASTIC:
        from cosserat_solver.dim3._elastic_core_wrapper import (  # noqa: PLC0415
            HAS_FORTRAN,
        )

        return HAS_FORTRAN
    from cosserat_solver.dim3._cosserat_core_wrapper import (  # noqa: PLC0415
        HAS_FORTRAN,
    )

    return HAS_FORTRAN


def _fail(err: str, exc: type[Exception] = ValueError) -> None:
    logger.error(err)
    raise exc(err)


class GreensFunction:
    """
    The Green's function of one Material, evaluated by a fixed Backend at a fixed
    Precision.

    Parameters
    ----------
    material : Material
        The medium.
    dim : int, default=3
        2 or 3. 2D supports Cosserat only.
    backend : Backend | int | str, default=Backend.AUTO
        ``fortran``, ``python``, or ``auto`` (Fortran if its extension is built,
        otherwise Python with a warning). Explicit ``fortran`` raises if the
        extension is not built.
    openmp : OpenMP | int | str, default=OpenMP.AUTO
        OpenMP policy for the Fortran backend; ignored by the Python backend.
    precision : Precision | int | str | None, default=None
        ``quad`` or ``double``. None means the backend's own precision: quad for
        Fortran, double for 3D Python, ``digits_precision`` for 2D Python.
        3D Fortran evaluates at either: quad is the reference, double is roughly
        15-20x faster.
        A precision the resolved backend cannot provide raises, it is never
        silently changed.
    digits_precision : int, default=consts.COMPUTE_PRECISION
        mpmath digits, used only by the 2D Python backend.

    Raises
    ------
    ValueError
        Unsupported dimension, Material kind, policy value, or
        (backend, precision) combination.
    RuntimeError
        ``backend="fortran"`` but the extension is not built.

    Attributes
    ----------
    backend : Backend
        The resolved backend (never AUTO).
    precision : Precision | None
        The resolved precision; None only for the 2D Python backend.
    openmp : OpenMP
    """

    def __init__(
        self,
        material: Material,
        dim: int = DIMENSION_3D,
        backend: Backend | int | str = Backend.AUTO,
        openmp: OpenMP | int | str = OpenMP.AUTO,
        precision: Precision | int | str | None = None,
        digits_precision: int = consts.COMPUTE_PRECISION,
    ):
        if not isinstance(material, Material):
            _fail(
                f"material must be a Material, got {type(material).__name__}. "
                "Use Material.from_dict(...) to build one from a parameter dict.",
                TypeError,
            )
        if dim not in (DIMENSION_2D, DIMENSION_3D):
            _fail(f"Invalid dimension {dim}. Dimension must be either 2 or 3.")
        if dim == DIMENSION_2D and material.kind == MaterialType.ELASTIC:
            _fail("2D supports Cosserat Materials only; elastic is 3D only.")

        requested_backend = Backend.parse(backend)
        self.openmp = OpenMP.parse(openmp)
        requested_precision = None if precision is None else Precision.parse(precision)

        self.material = material
        self.dim = dim
        self._digits_precision = digits_precision
        self.components = 3 if dim == DIMENSION_2D else 6
        self.backend = self._resolve_backend(requested_backend, requested_precision)
        self.precision = self._resolve_precision(requested_precision)
        self._kernel = self._select_kernel()

    # ------------------------------------------------------------------ resolution

    def _resolve_backend(
        self, requested: Backend, precision: Precision | None
    ) -> Backend:
        built = fortran_available(self.dim, self.material.kind)
        kind = self.material.kind.name.lower()
        if requested == Backend.FORTRAN:
            if not built:
                _fail(
                    f"Fortran backend not available for {self.dim}D {kind}.",
                    RuntimeError,
                )
            return Backend.FORTRAN
        if requested == Backend.PYTHON:
            return Backend.PYTHON
        # AUTO
        if built:
            return Backend.FORTRAN
        python_precisions = _SUPPORTED_PRECISIONS[(self.dim, Backend.PYTHON)]
        if precision is not None and precision not in python_precisions:
            _fail(
                f"Fortran backend not available for {self.dim}D {kind}, and the "
                f"Python backend cannot provide {precision.name.lower()} precision.",
                RuntimeError,
            )
        effective = (
            python_precisions[0].name.lower()
            if python_precisions
            else f"{self._digits_precision}-digit mpmath"
        )
        logger.warning(
            "Fortran backend not available for {dim}D {kind}; falling back to the "
            "Python backend ({effective} precision).",
            dim=self.dim,
            kind=kind,
            effective=effective,
        )
        return Backend.PYTHON

    def _resolve_precision(self, requested: Precision | None) -> Precision | None:
        supported = _SUPPORTED_PRECISIONS[(self.dim, self.backend)]
        if requested is None:
            return supported[0] if supported else None
        if requested not in supported:
            backend = self.backend.name.lower()
            if supported:
                options = ", ".join(p.name.lower() for p in supported)
                _fail(
                    f"The {self.dim}D {backend} backend cannot evaluate at "
                    f"{requested.name.lower()} precision (supported: {options})."
                )
            _fail(
                f"The {self.dim}D {backend} backend takes digits_precision, "
                "not precision."
            )
        return requested

    def _select_kernel(self) -> Kernel:
        params = self.material.as_tuple()
        use_omp = self.openmp == OpenMP.ON
        no_omp = self.openmp == OpenMP.OFF

        if self.dim == DIMENSION_2D:
            if self.backend == Backend.FORTRAN:
                from cosserat_solver.dim2._integrator_core_wrapper import (  # noqa: PLC0415
                    IntegratorFortran,
                )

                integrator = IntegratorFortran(**self.material.as_dict())

                def kernel_2d_fortran(x: np.ndarray, omega: np.ndarray) -> np.ndarray:
                    return integrator.greens_x_omega_vectorized(
                        [float(x[0]), float(x[1])],
                        omega,
                        force_use_openmp=use_omp,
                        force_no_openmp=no_omp,
                    )

                return _per_point(kernel_2d_fortran, 3)

            from cosserat_solver.dim2.integrator import Integrator  # noqa: PLC0415

            integrator_mp = Integrator(
                **self.material.as_dict(), digits_precision=self._digits_precision
            )

            def kernel_2d_python(x: np.ndarray, omega: np.ndarray) -> np.ndarray:
                return np.array(
                    [integrator_mp.greens_x_omega(x, w) for w in omega],
                    dtype=np.complex128,
                ).reshape(len(omega), 3, 3)

            return _per_point(kernel_2d_python, 3)

        elastic = self.material.kind == MaterialType.ELASTIC
        if self.backend == Backend.FORTRAN:
            if elastic:
                import cosserat_solver.dim3._elastic_core_wrapper as core  # noqa: PLC0415
            else:
                import cosserat_solver.dim3._cosserat_core_wrapper as core  # noqa: PLC0415

            bits = int(self.precision)

            def kernel_3d_fortran(points: np.ndarray, omega: np.ndarray) -> np.ndarray:
                # One native call for the whole (points x frequencies) batch.
                return core.greens_mixed_force_points_vectorized(
                    points,
                    omega,
                    *params,
                    force_use_openmp=use_omp,
                    force_no_openmp=no_omp,
                    precision=bits,
                )

            return kernel_3d_fortran

        if elastic:
            import cosserat_solver.dim3.elastic as python_core  # noqa: PLC0415
        else:
            import cosserat_solver.dim3.cosserat as python_core  # noqa: PLC0415

        def kernel_3d_python(x: np.ndarray, omega: np.ndarray) -> np.ndarray:
            return np.array(
                [python_core.greens_mixed_force(x, w, *params) for w in omega],
                dtype=np.complex128,
            ).reshape(len(omega), 6, 6)

        return _per_point(kernel_3d_python, 6)

    # ------------------------------------------------------------------ evaluation

    def evaluate(self, points: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """
        Evaluate the Green's function at each point (offset from the Source) and
        angular frequency.

        Parameters
        ----------
        points : array_like, shape (n_points, dim)
            Offsets from the Source. For one point pass ``x[None, :]``.
        omega : array_like, shape (n_omega,)
            Angular frequencies.

        Returns
        -------
        np.ndarray
            Complex, shape (n_points, n_omega, c, c) with c = 6 in 3D
            (displacement then rotation; zero rotation rows/columns for an elastic
            Material) and c = 3 in 2D.
        """
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.dim:
            _fail(f"points must have shape (n_points, {self.dim}), got {points.shape}.")
        omega = np.asarray(omega, dtype=float)
        if omega.ndim != 1:
            _fail(f"omega must be a 1D array, got shape {omega.shape}.")

        if omega.shape[0] == 0 or points.shape[0] == 0:
            c = self.components
            return np.empty(
                (points.shape[0], omega.shape[0], c, c), dtype=np.complex128
            )
        return self._kernel(points, omega)

    def __repr__(self) -> str:
        precision = "mpmath" if self.precision is None else self.precision.name.lower()
        return (
            f"GreensFunction({self.material.kind.name.lower()}, {self.dim}D, "
            f"backend={self.backend.name.lower()}, precision={precision}, "
            f"openmp={self.openmp.name.lower()})"
        )
