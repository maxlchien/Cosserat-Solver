"""
Contract tests for the Green's function module (cosserat_solver.greens).

Everything goes through GreensFunction's interface: construction (policy
resolution and validation) and evaluate(points, omega).
"""

from __future__ import annotations

import numpy as np
import pytest

import cosserat_solver.greens as greens_module
from cosserat_solver import consts
from cosserat_solver.consts import Backend, MaterialType, OpenMP, Precision
from cosserat_solver.greens import GreensFunction, fortran_available
from cosserat_solver.material import Material

COSSERAT_PARAMS = {
    "rho": 1000.0,
    "lam": 850790.0,
    "mu": 2024605.0,
    "nu": 394.784,
    "J": 10.0,
    "lam_c": 43750.0,
    "mu_c": 28125.0,
    "nu_c": 28125.0,
}
POINTS_3D = np.array(
    [[50.0, 0.0, 0.0], [3.0, -4.0, 12.0], [0.5, 0.2, -0.1], [-100.0, 40.0, 7.0]]
)
# Includes frequencies below and above the cutoff w0 = sqrt(4 nu / J) ~ 12.6 rad/s.
OMEGA = np.array([0.1, 1.0, 12.0, 13.0, 100.0, 1000.0])

FORTRAN_3D = fortran_available(consts.DIMENSION_3D, MaterialType.COSSERAT)
needs_fortran = pytest.mark.skipif(not FORTRAN_3D, reason="Fortran not built")


def material(kind: MaterialType) -> Material:
    return Material.from_dict(COSSERAT_PARAMS, kind)


@pytest.fixture(
    params=[MaterialType.COSSERAT, MaterialType.ELASTIC], ids=lambda k: k.name.lower()
)
def kind(request):
    return request.param


# ---------------------------------------------------------------- evaluation


@needs_fortran
@pytest.mark.parametrize("precision", ["quad", "double"])
def test_fortran_matches_python_3d(kind, precision):
    """Both 3D adapters, at either Fortran precision, satisfy the interface and agree."""
    fortran = GreensFunction(material(kind), backend="fortran", precision=precision)
    python = GreensFunction(material(kind), backend="python")
    np.testing.assert_allclose(
        fortran.evaluate(POINTS_3D, OMEGA),
        python.evaluate(POINTS_3D, OMEGA),
        rtol=1e-10,
        atol=1e-12,
    )


# 2D: the Fortran integrator against the mpmath one, through the module. The
# per-integral comparisons live in dim2/test_integrator_core.py; this checks the
# assembled Green's function.
FORTRAN_2D = fortran_available(consts.DIMENSION_2D, MaterialType.COSSERAT)
POINTS_2D = np.array([[0.5, 0.3], [1.0, 0.0], [2.0, 1.5], [0.1, 0.2]])
OMEGA_2D = np.array([10.0, 50.0, 100.0, 500.0])


def greens_2d(material_parameters, backend: str) -> GreensFunction:
    return GreensFunction(
        Material.from_dict(material_parameters, MaterialType.COSSERAT),
        dim=2,
        backend=backend,
        digits_precision=consts.TEST_PRECISION,
    )


@pytest.mark.skipif(not FORTRAN_2D, reason="Fortran not built")
def test_fortran_matches_python_2d(material_parameters):
    fortran = greens_2d(material_parameters, "fortran").evaluate(POINTS_2D, OMEGA_2D)
    python = greens_2d(material_parameters, "python").evaluate(POINTS_2D, OMEGA_2D)
    assert fortran.shape == python.shape == (len(POINTS_2D), len(OMEGA_2D), 3, 3)
    # Double rounding plus integration error, as in the integrator tests.
    eps = np.finfo(np.float64).eps
    tolerance = 10 * np.maximum(
        1e3 * eps, 1e4 * eps * np.maximum(np.abs(fortran), np.abs(python))
    )
    mismatch = np.abs(fortran - python) > tolerance
    assert not mismatch.any(), (
        f"2D backends disagree at {np.argwhere(mismatch).tolist()}:\n"
        f"Fortran:\n{fortran[mismatch]}\nPython:\n{python[mismatch]}"
    )


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "fortran",
            marks=pytest.mark.skipif(not FORTRAN_2D, reason="Fortran not built"),
        ),
        "python",
    ],
)
def test_2d_is_finite_at_extreme_frequencies(material_parameters, backend):
    G = greens_2d(material_parameters, backend).evaluate(
        POINTS_2D, np.array([1e-6, 1e4])
    )
    assert G.dtype == np.complex128
    assert np.all(np.isfinite(G))


ADAPTERS = [
    pytest.param({"backend": "python"}, id="python"),
    pytest.param({"backend": "fortran"}, marks=needs_fortran, id="fortran-quad"),
    pytest.param(
        {"backend": "fortran", "precision": "double"},
        marks=needs_fortran,
        id="fortran-double",
    ),
]


@needs_fortran
def test_fortran_double_matches_quad(kind):
    quad = GreensFunction(material(kind), backend="fortran", precision="quad")
    double = GreensFunction(material(kind), backend="fortran", precision="double")
    np.testing.assert_allclose(
        double.evaluate(POINTS_3D, OMEGA),
        quad.evaluate(POINTS_3D, OMEGA),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_evaluate_shape_and_per_point_consistency(kind, adapter):
    greens = GreensFunction(material(kind), **adapter)
    G = greens.evaluate(POINTS_3D, OMEGA)
    assert G.shape == (len(POINTS_3D), len(OMEGA), 6, 6)
    assert G.dtype == np.complex128
    for i, x in enumerate(POINTS_3D):
        np.testing.assert_array_equal(G[i], greens.evaluate(x[None, :], OMEGA)[0])


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_elastic_has_no_rotation(adapter):
    G = GreensFunction(material(MaterialType.ELASTIC), **adapter).evaluate(
        POINTS_3D, OMEGA
    )
    assert np.all(G[..., 3:, :] == 0)
    assert np.all(G[..., :, 3:] == 0)
    assert np.any(G[..., :3, :3] != 0)


def test_elastic_ignores_cosserat_parameters():
    """An elastic Material is defined by rho, lam, mu alone."""
    a = Material.from_dict(COSSERAT_PARAMS, "elastic")
    b = Material.from_dict({"rho": 1000.0, "lam": 850790.0, "mu": 2024605.0}, "elastic")
    assert a == b
    np.testing.assert_array_equal(
        GreensFunction(a, backend="python").evaluate(POINTS_3D, OMEGA),
        GreensFunction(b, backend="python").evaluate(POINTS_3D, OMEGA),
    )


@needs_fortran
@pytest.mark.parametrize("precision", ["quad", "double"])
def test_openmp_policy_does_not_change_results(kind, precision):
    omega = np.linspace(0.1, 500.0, 2001)  # above the auto-parallel threshold
    results = [
        GreensFunction(
            material(kind), backend="fortran", openmp=policy, precision=precision
        ).evaluate(POINTS_3D[:1], omega)
        for policy in ("auto", "on", "off")
    ]
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])


def test_empty_omega():
    G = GreensFunction(material(MaterialType.COSSERAT), backend="python").evaluate(
        POINTS_3D, np.array([])
    )
    assert G.shape == (len(POINTS_3D), 0, 6, 6)


# ---------------------------------------------------------------- resolution


@needs_fortran
def test_auto_prefers_fortran_at_quad(kind):
    greens = GreensFunction(material(kind))
    assert greens.backend == Backend.FORTRAN
    assert greens.precision == Precision.QUAD
    assert greens.openmp == OpenMP.AUTO


@needs_fortran
def test_fortran_double_is_selectable(kind):
    greens = GreensFunction(material(kind), precision="double")
    assert greens.backend == Backend.FORTRAN
    assert greens.precision == Precision.DOUBLE


def test_python_backend_is_double(kind):
    assert (
        GreensFunction(material(kind), backend="python").precision == Precision.DOUBLE
    )


def test_auto_falls_back_to_python_when_fortran_missing(monkeypatch, kind):
    monkeypatch.setattr(greens_module, "fortran_available", lambda *_: False)
    greens = GreensFunction(material(kind))
    assert greens.backend == Backend.PYTHON
    assert greens.precision == Precision.DOUBLE


def test_auto_fallback_keeps_requested_double(monkeypatch):
    monkeypatch.setattr(greens_module, "fortran_available", lambda *_: False)
    greens = GreensFunction(material(MaterialType.COSSERAT), precision="double")
    assert greens.backend == Backend.PYTHON
    assert greens.precision == Precision.DOUBLE


def test_auto_fallback_never_lowers_requested_precision(monkeypatch):
    monkeypatch.setattr(greens_module, "fortran_available", lambda *_: False)
    with pytest.raises(RuntimeError, match="cannot provide quad"):
        GreensFunction(material(MaterialType.COSSERAT), precision="quad")


def test_explicit_fortran_missing_raises(monkeypatch):
    monkeypatch.setattr(greens_module, "fortran_available", lambda *_: False)
    with pytest.raises(RuntimeError, match="not available"):
        GreensFunction(material(MaterialType.COSSERAT), backend="fortran")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"backend": "python", "precision": "quad"}, "cannot evaluate at quad"),
        pytest.param(
            {"dim": 2, "backend": "fortran", "precision": "double"},
            "cannot evaluate at double",
            marks=needs_fortran,
            id="2d-fortran-double",
        ),
        ({"dim": 4}, "Invalid dimension"),
        ({"backend": "gpu"}, "Invalid Backend"),
        ({"openmp": "sometimes"}, "Invalid OpenMP"),
        ({"precision": "single"}, "Invalid Precision"),
    ],
)
def test_construction_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GreensFunction(material(MaterialType.COSSERAT), **kwargs)


def test_2d_elastic_is_rejected():
    with pytest.raises(ValueError, match="elastic is 3D only"):
        GreensFunction(material(MaterialType.ELASTIC), dim=2)


def test_2d_python_takes_digits_not_precision():
    with pytest.raises(ValueError, match="digits_precision"):
        GreensFunction(
            material(MaterialType.COSSERAT), dim=2, backend="python", precision="double"
        )


def test_requires_material_object():
    with pytest.raises(TypeError, match=r"Material\.from_dict"):
        GreensFunction(COSSERAT_PARAMS)


@pytest.mark.parametrize(
    ("points", "omega", "match"),
    [
        (np.zeros(3), OMEGA, "points must have shape"),
        (np.zeros((2, 2)), OMEGA, "points must have shape"),
        (POINTS_3D, OMEGA[None, :], "omega must be a 1D array"),
    ],
)
def test_evaluate_rejects_bad_shapes(points, omega, match):
    greens = GreensFunction(material(MaterialType.COSSERAT), backend="python")
    with pytest.raises(ValueError, match=match):
        greens.evaluate(points, omega)


# ---------------------------------------------------------------- policy values


def test_openmp_from_flags():
    assert OpenMP.from_flags(False, False) == OpenMP.AUTO
    assert OpenMP.from_flags(True, False) == OpenMP.ON
    assert OpenMP.from_flags(False, True) == OpenMP.OFF
    with pytest.raises(ValueError, match="mutually exclusive"):
        OpenMP.from_flags(True, True)


def test_enums_parse_names_values_and_members():
    assert Backend.parse("Fortran") is Backend.FORTRAN
    assert Backend.parse(consts.BACKEND_PYTHON) is Backend.PYTHON
    assert Precision.parse(Precision.QUAD) is Precision.QUAD
    assert MaterialType.parse(consts.MATERIAL_TYPE_ELASTIC) is MaterialType.ELASTIC
    with pytest.raises(ValueError, match="Invalid Backend"):
        Backend.parse(True)


def test_material_from_dict_missing_keys():
    with pytest.raises(ValueError, match="Missing material parameters"):
        Material.from_dict({"rho": 1.0, "lam": 1.0, "mu": 1.0}, "cosserat")
