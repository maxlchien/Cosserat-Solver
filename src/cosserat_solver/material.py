"""
The Material a simulation runs in: its kind (elastic or Cosserat) and its parameters.

An elastic Material is a Material without Cosserat coupling, not a separate kind of
simulation: its Cosserat parameters are fixed at the neutral values the Green's
function kernels expect (nu=0, J=1, lam_c=mu_c=nu_c=0).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from loguru import logger

from cosserat_solver.consts import MaterialType

ELASTIC_KEYS = ("rho", "lam", "mu")
COSSERAT_KEYS = ("rho", "lam", "mu", "nu", "J", "lam_c", "mu_c", "nu_c")


@dataclass(frozen=True)
class Material:
    """
    A homogeneous elastic or Cosserat medium.

    Parameter values are stored as given (not coerced to float) so that arbitrary
    precision inputs, e.g. mpmath numbers for the 2D Python backend, survive.

    Build with :meth:`cosserat`, :meth:`elastic`, or :meth:`from_dict` rather than
    the constructor, so an elastic Material always carries the neutral Cosserat values.
    """

    kind: MaterialType
    rho: Any
    lam: Any
    mu: Any
    nu: Any = 0.0
    J: Any = 1.0
    lam_c: Any = 0.0
    mu_c: Any = 0.0
    nu_c: Any = 0.0

    @classmethod
    def cosserat(cls, rho, lam, mu, nu, J, lam_c, mu_c, nu_c) -> Material:
        """A Cosserat Material."""
        return cls(MaterialType.COSSERAT, rho, lam, mu, nu, J, lam_c, mu_c, nu_c)

    @classmethod
    def elastic(cls, rho, lam, mu) -> Material:
        """An elastic Material (no Cosserat coupling)."""
        return cls(MaterialType.ELASTIC, rho, lam, mu)

    @classmethod
    def from_dict(
        cls,
        params: Mapping[str, Any],
        kind: MaterialType | int | str = MaterialType.COSSERAT,
    ) -> Material:
        """
        Build a Material from the ``material_params`` dict used throughout the YAML
        and ``generate_trace`` interfaces.

        An elastic Material needs only ``rho``, ``lam``, ``mu``; any Cosserat keys
        present are ignored. A Cosserat Material needs all eight keys.

        Raises
        ------
        ValueError
            If ``kind`` is unknown or a required key is missing.
        """
        kind = MaterialType.parse(kind)
        required = ELASTIC_KEYS if kind == MaterialType.ELASTIC else COSSERAT_KEYS
        missing = [key for key in required if key not in params]
        if missing:
            err = f"Missing material parameters: {missing}"
            logger.error(err)
            raise ValueError(err)
        if kind == MaterialType.ELASTIC:
            return cls.elastic(params["rho"], params["lam"], params["mu"])
        return cls.cosserat(*(params[key] for key in COSSERAT_KEYS))

    def as_tuple(self) -> tuple:
        """``(rho, lam, mu, nu, J, lam_c, mu_c, nu_c)``, the order every kernel takes."""
        return (
            self.rho,
            self.lam,
            self.mu,
            self.nu,
            self.J,
            self.lam_c,
            self.mu_c,
            self.nu_c,
        )

    def as_dict(self) -> dict[str, Any]:
        """The eight parameters keyed by name."""
        return dict(zip(COSSERAT_KEYS, self.as_tuple(), strict=True))
