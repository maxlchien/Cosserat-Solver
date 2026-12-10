"""
Deprecated: use :mod:`cosserat_solver.greens` (:class:`GreensFunction`) instead.

These functions are kept as thin shims over the Green's function module so that
existing callers keep working during the migration; they will be removed.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from loguru import logger

from cosserat_solver import consts
from cosserat_solver.consts import (
    DIMENSION_2D,
    DIMENSION_3D,
    MATERIAL_TYPE_COSSERAT,
    MATERIAL_TYPE_ELASTIC,
    Backend,
    MaterialType,
    OpenMP,
)
from cosserat_solver.greens import GreensFunction, fortran_available
from cosserat_solver.material import Material
from cosserat_solver.source import SourceSpectrum

FORTRAN_AVAILABLE = (
    fortran_available(DIMENSION_2D, MaterialType.COSSERAT)
    and fortran_available(DIMENSION_3D, MaterialType.COSSERAT)
    and fortran_available(DIMENSION_3D, MaterialType.ELASTIC)
)
if not FORTRAN_AVAILABLE:
    warnings.warn("Fortran backend not available, using Python fallback", stacklevel=2)


def _deprecated(name: str) -> None:
    warnings.warn(
        f"cosserat_solver.greens_wrapper.{name} is deprecated; "
        "use cosserat_solver.greens.GreensFunction instead.",
        DeprecationWarning,
        stacklevel=3,
    )


def get_material_tag(material_type: str) -> int:
    if material_type.lower() == "elastic":
        return MATERIAL_TYPE_ELASTIC
    if material_type.lower() == "cosserat":
        return MATERIAL_TYPE_COSSERAT

    msg = f"Unknown material type: {material_type}. Supported types are 'elastic' and 'cosserat'."
    logger.error(msg)
    raise ValueError(msg)


def _single_point(x: np.ndarray, dim: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.shape != (dim,):
        err = f"Spatial location x must have shape ({dim},) for dimension {dim}."
        logger.error(err)
        raise ValueError(err)
    return x[None, :]


def evaluate_greens_fortran(
    x: np.ndarray,
    dim: int,
    omega_array: np.ndarray,
    material_params: dict,
    material_type: int = MATERIAL_TYPE_COSSERAT,
    force_use_openmp: bool = False,
    force_no_openmp: bool = False,
) -> np.ndarray:
    """Deprecated. Green's function at one location over ``omega_array`` (Fortran)."""
    _deprecated("evaluate_greens_fortran")
    greens = GreensFunction(
        Material.from_dict(material_params, material_type),
        dim=dim,
        backend=Backend.FORTRAN,
        openmp=OpenMP.from_flags(force_use_openmp, force_no_openmp),
    )
    return greens.evaluate(_single_point(x, dim), omega_array)[0]


def evaluate_greens_points_fortran(
    points: np.ndarray,
    dim: int,
    omega_array: np.ndarray,
    material_params: dict,
    material_type: int = MATERIAL_TYPE_COSSERAT,
    force_use_openmp: bool = False,
    force_no_openmp: bool = False,
) -> np.ndarray:
    """Deprecated. Green's function over (points x frequencies), shape (n, m, 6, 6)."""
    _deprecated("evaluate_greens_points_fortran")
    if dim != DIMENSION_3D:
        err = f"Batched points evaluation supports dim == 3 only, got {dim}."
        logger.error(err)
        raise ValueError(err)
    openmp = OpenMP.from_flags(force_use_openmp, force_no_openmp)
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        err = "points must have shape (n_points, 3)."
        logger.error(err)
        raise ValueError(err)
    omega_array = np.asarray(omega_array, dtype=float)
    if omega_array.ndim == 1 and omega_array.shape[0] == 0:
        err = "omega must contain at least one frequency"
        logger.error(err)
        raise ValueError(err)
    greens = GreensFunction(
        Material.from_dict(material_params, material_type),
        dim=dim,
        backend=Backend.FORTRAN,
        openmp=openmp,
    )
    return greens.evaluate(points, omega_array)


def evaluate_greens_python(
    x: np.ndarray,
    dim: int,
    omega: float,
    material_params: dict,
    material_type: int = MATERIAL_TYPE_COSSERAT,
    digits_precision: int = consts.COMPUTE_PRECISION,
) -> np.ndarray:
    """Deprecated. Green's function at one location and one ``omega`` (Python)."""
    _deprecated("evaluate_greens_python")
    greens = GreensFunction(
        Material.from_dict(material_params, material_type),
        dim=dim,
        backend=Backend.PYTHON,
        digits_precision=digits_precision,
    )
    return greens.evaluate(_single_point(x, dim), np.array([omega]))[0, 0]


def get_greens_callback(
    x: np.ndarray,
    dim: int,
    material_params: dict,
    source: SourceSpectrum,
    use_fortran: bool,
    material_type: int,
    digits_precision: int = consts.COMPUTE_PRECISION,
    force_use_openmp: bool = False,
    force_no_openmp: bool = False,
) -> Callable:
    """
    Deprecated. Callback ``omega -> G(x, omega) * source.spectrum(omega)``.

    ``use_fortran=True`` prefers Fortran and falls back to Python if it is not
    built (``Backend.AUTO``); ``False`` forces Python. The callback accepts a scalar
    or a 1D array of angular frequencies for either backend.
    """
    _deprecated("get_greens_callback")
    greens = GreensFunction(
        Material.from_dict(material_params, material_type),
        dim=dim,
        backend=Backend.AUTO if use_fortran else Backend.PYTHON,
        openmp=OpenMP.from_flags(force_use_openmp, force_no_openmp),
        digits_precision=digits_precision,
    )
    point = _single_point(x, dim)

    def callback(omega: float | np.ndarray) -> np.ndarray:
        scalar = np.isscalar(omega)
        omega_array = np.atleast_1d(np.asarray(omega, dtype=float))
        spectrum = (
            greens.evaluate(point, omega_array)[0]
            * source.spectrum_vectorized(omega_array)[:, None, None]
        )
        return spectrum[0] if scalar else spectrum

    return callback
