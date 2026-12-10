from __future__ import annotations

from enum import IntEnum
from typing import Self

from loguru import logger

PLUS_BRANCH = -1

COMPUTE_PRECISION = 30  # enough to accommodate e10 differences squared
TEST_PRECISION = 33  # use more precision for testing

# material type tags
MATERIAL_TYPE_ELASTIC = 0
MATERIAL_TYPE_COSSERAT = 1

# source type tags
SOURCE_TYPE_RICKER = 0

# seismogram type tags
SEISMOGRAM_TYPE_DISPLACEMENT = 0
SEISMOGRAM_TYPE_ROTATION = 1

# dimension tags
DIMENSION_2D = 2
DIMENSION_3D = 3

# backend tags
BACKEND_AUTO = 0
BACKEND_FORTRAN = 1
BACKEND_PYTHON = 2


class _ParsableIntEnum(IntEnum):
    """IntEnum that also parses from its lowercase name, e.g. ``Backend.parse("auto")``."""

    @classmethod
    def parse(cls, value: object) -> Self:
        """Return the member for an existing member, its integer value, or its name (any case)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls[value.strip().upper()]
            except KeyError:
                pass
        elif isinstance(value, int) and not isinstance(value, bool):
            try:
                return cls(value)
            except ValueError:
                pass
        choices = ", ".join(member.name.lower() for member in cls)
        err = f"Invalid {cls.__name__} {value!r}; expected one of: {choices}."
        logger.error(err)
        raise ValueError(err)


class MaterialType(_ParsableIntEnum):
    """Kind of Material. Values match MATERIAL_TYPE_* above."""

    ELASTIC = MATERIAL_TYPE_ELASTIC
    COSSERAT = MATERIAL_TYPE_COSSERAT


class Backend(_ParsableIntEnum):
    """Which implementation evaluates the Green's function. Values match BACKEND_* above."""

    AUTO = BACKEND_AUTO
    FORTRAN = BACKEND_FORTRAN
    PYTHON = BACKEND_PYTHON


class OpenMP(_ParsableIntEnum):
    """Whether vectorized Green's function evaluation parallelizes."""

    AUTO = 0
    ON = 1
    OFF = 2

    @classmethod
    def from_flags(cls, force_use_openmp: bool, force_no_openmp: bool) -> OpenMP:
        """Translate the legacy ``force_use_openmp`` / ``force_no_openmp`` pair."""
        if force_use_openmp and force_no_openmp:
            err = "force_use_openmp and force_no_openmp are mutually exclusive"
            logger.error(err)
            raise ValueError(err)
        if force_use_openmp:
            return cls.ON
        if force_no_openmp:
            return cls.OFF
        return cls.AUTO


class Precision(_ParsableIntEnum):
    """Floating-point precision of Green's function evaluation, in bits."""

    DOUBLE = 64
    QUAD = 128
