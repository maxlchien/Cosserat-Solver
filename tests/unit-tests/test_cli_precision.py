"""
CLI precision selection: the optional YAML 'precision' key and the --precision flag.

Drives ``cli.main`` with a monkeypatched ``sys.argv`` on a tiny 3D Cosserat config
with one receiver.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from cosserat_solver import cli, consts
from cosserat_solver.greens import fortran_available

pytestmark = pytest.mark.skipif(
    not fortran_available(consts.DIMENSION_3D, consts.MATERIAL_TYPE_COSSERAT),
    reason="Fortran backend not available",
)


def tiny_config(precision: str | None = None) -> dict:
    config = {
        "dimension": 3,
        "material_type": "cosserat",
        "material_params": {
            "rho": 1000.0,
            "lam": 850790.0,
            "mu": 2024605.0,
            "nu": 394.784,
            "J": 10.0,
            "lam_c": 43750.0,
            "mu_c": 28125.0,
            "nu_c": 28125.0,
        },
        "sources": [
            {
                "type": "Ricker",
                "location": [0.0, 0.0, 0.0],
                "f0": 2.0,
                "f": [1.0, 0.5, 0.2],
                "fc": [0.0, 0.0, 1.0],
            }
        ],
        "simulation_params": {
            "dt": 0.01,
            "N": 200,
            "t0": -1.0,
            "refinement_factor": 1,
            "extension_factor": 2,
        },
        "receivers": {
            "network": "AA",
            "receiver_list": [{"location": [40.0, 10.0, -5.0], "name": "S1"}],
        },
    }
    if precision is not None:
        config["precision"] = precision
    return config


def run_cli(tmp_path, monkeypatch, name: str, config: dict, *flags: str):
    yaml_path = tmp_path / f"{name}.yaml"
    yaml_path.write_text(yaml.safe_dump(config))
    out_dir = tmp_path / name
    monkeypatch.setattr(
        "sys.argv",
        ["cosserat-solver", "--yaml", str(yaml_path), "--o", str(out_dir), *flags],
    )
    cli.main()
    traces = {
        p.name: np.loadtxt(p)
        for p in sorted(out_dir.iterdir())
        if p.suffix in (".semd", ".semr")
    }
    log = (out_dir / "cosserat_solver.log").read_text()
    return traces, log


def test_double_matches_quad_through_cli(tmp_path, monkeypatch):
    quad, quad_log = run_cli(tmp_path, monkeypatch, "quad", tiny_config())
    double, double_log = run_cli(
        tmp_path, monkeypatch, "double", tiny_config(), "--precision", "double"
    )
    assert "Precision: backend default (quad for Fortran)" in quad_log
    assert "Precision: double" in double_log
    assert quad.keys() == double.keys()
    assert len(quad) == 6
    for name in quad:
        scale = np.max(np.abs(quad[name][:, 1])) or 1.0
        # Trace files keep 7 significant digits.
        np.testing.assert_allclose(double[name], quad[name], rtol=0, atol=1e-6 * scale)


def test_flag_overrides_yaml(tmp_path, monkeypatch):
    _, log = run_cli(
        tmp_path, monkeypatch, "override", tiny_config("double"), "--precision", "quad"
    )
    assert "Precision: quad" in log
    assert "Using command line flag" in log


def test_yaml_precision_is_used(tmp_path, monkeypatch):
    _, log = run_cli(tmp_path, monkeypatch, "yaml", tiny_config("double"))
    assert "Precision: double" in log
