from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np
from loguru import logger

import cosserat_solver.read_yaml
import cosserat_solver.ricker
import cosserat_solver.spherical_wavefield
import cosserat_solver.trace_generator
from cosserat_solver import consts
from cosserat_solver.greens import fortran_available


def main() -> None:
    # set up argument parser
    parser = argparse.ArgumentParser(
        description="Cosserat Solver Command Line Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Backend Selection:
  By default, the Fortran backend is required for performance.
  Use --allow-python-backend to fallback to Python if Fortran is unavailable.
  Use --use-python-backend to explicitly use Python (slower, higher precision).
        """,
    )
    # --yaml <filename> argument. can be optional later if we add specfem_config reading
    parser.add_argument(
        "--yaml", type=str, required=True, help="Path to the YAML configuration file."
    )
    parser.add_argument(
        "--o",
        type=str,
        required=False,
        help="Output directory for generated traces. Default is 'OUTPUT_FILES'.",
    )
    parser.add_argument(
        "--allow-python-backend",
        action="store_true",
        help="Allow fallback to Python backend if Fortran is unavailable (with warning).",
    )
    parser.add_argument(
        "--use-python-backend",
        action="store_true",
        help="Explicitly use Python backend (slower, arbitrary precision). Disables Fortran.",
    )
    parser.add_argument(
        "--precision",
        choices=["quad", "double"],
        default=None,
        help="Green's function precision: quad (default for Fortran, the reference) or double "
        "(roughly 15-20x faster). Overrides the YAML 'precision' key.",
    )
    parser.add_argument(
        "--force-use-openmp",
        action="store_true",
        help="Force OpenMP parallelization even for small arrays (incompatible with --force-no-openmp).",
    )
    parser.add_argument(
        "--force-no-openmp",
        action="store_true",
        help="Disable OpenMP parallelization even for large arrays (incompatible with --force-use-openmp).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable info logging to stderr and debug logging to log file. Default is warning level to stderr and info level to log file.",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging to stderr and log file. Default is warning level to stderr and info level to log file.",
    )

    args = parser.parse_args()

    logfile = (
        args.o + "/cosserat_solver.log"
        if args.o
        else "OUTPUT_FILES/cosserat_solver.log"
    )
    # set up the logger
    logger.remove()
    if args.debug:
        logger.add(sys.stderr, format="{time} - {level} - {message}", level="DEBUG")
        logger.add(
            logfile, format="{time} - {level} - {message}", level="DEBUG", mode="w"
        )
    elif args.verbose:
        logger.add(sys.stderr, format="{time} - {level} - {message}", level="INFO")
        logger.add(
            logfile, format="{time} - {level} - {message}", level="DEBUG", mode="w"
        )
    else:
        logger.add(sys.stderr, format="{level} - {message}", level="WARNING")
        logger.add(logfile, format="{message}", level="INFO", mode="w")

    logger.info("Starting Cosserat Solver")
    logger.debug("Arguments: {args}", args=args)
    logger.info("Log file: {logfile}", logfile=logfile)

    logger.info(f"Reading configuration from YAML file: {args.yaml}")
    (
        dim,
        material_type,
        backend_from_yaml,
        material_params,
        sources,
        simulation_params,
        digits_precision,
        receivers,
        spherical_wavefield,
        full_yaml,
        precision_from_yaml,
    ) = cosserat_solver.read_yaml.read(args.yaml)
    logger.info("Configuration read successfully from YAML file.")
    logger.info("Parameters:")
    logger.info("=" * 40)

    if dim == consts.DIMENSION_2D:
        logger.info("Dimension: 2D")
    elif dim == consts.DIMENSION_3D:
        logger.info("Dimension: 3D")
    else:
        logger.error("Invalid dimension: {dim}", dim=dim)
        sys.exit(1)

    if material_type == consts.MATERIAL_TYPE_COSSERAT:
        logger.info("Material type: Cosserat")
    elif material_type == consts.MATERIAL_TYPE_ELASTIC:
        logger.info("Material type: Elastic")
    else:
        logger.error(
            "Invalid material type: {material_type}", material_type=material_type
        )
        sys.exit(1)

    backend = None
    if args.use_python_backend:
        backend_from_flag = consts.BACKEND_PYTHON
    elif args.allow_python_backend:
        backend_from_flag = consts.BACKEND_AUTO
    else:
        backend_from_flag = None  # No explicit backend flag provided
    if (
        "backend" in full_yaml
    ):  # if backend is specified by the file and as a flag, prefer the flag
        if backend_from_flag is not None and backend_from_flag != backend_from_yaml:
            logger.warning(
                "Backend specified in YAML ({backend_yaml}) and via command line flag ({backend_flag}) are different. Using command line flag.",
                backend_yaml=backend_from_yaml,
                backend_flag=backend_from_flag,
            )
            backend = backend_from_flag
        else:
            backend = backend_from_yaml
    else:
        if backend_from_flag is not None:
            backend = backend_from_flag
        else:
            backend = backend_from_yaml  # if no backend is specified in the yaml, this will be BACKEND_FORTRAN
    if backend == consts.BACKEND_FORTRAN:
        logger.info("Backend: Fortran")
    elif backend == consts.BACKEND_PYTHON:
        logger.info("Backend: Python")
    elif backend == consts.BACKEND_AUTO:
        logger.info("Backend: Auto (Fortran if available, otherwise Python)")
    else:
        logger.error("Invalid backend: {backend}", backend=backend)
        sys.exit(1)

    # Precision: a command line flag overrides the YAML key; None means the
    # backend's own precision (quad for Fortran).
    precision = precision_from_yaml
    if args.precision is not None:
        precision_from_flag = consts.Precision.parse(args.precision)
        if (
            precision_from_yaml is not None
            and precision_from_flag != precision_from_yaml
        ):
            logger.warning(
                "Precision specified in YAML ({yaml}) and via command line flag ({flag}) "
                "are different. Using command line flag.",
                yaml=precision_from_yaml.name.lower(),
                flag=precision_from_flag.name.lower(),
            )
        precision = precision_from_flag
    logger.info(
        "Precision: {precision}",
        precision="backend default (quad for Fortran)"
        if precision is None
        else precision.name.lower(),
    )

    # we intentionally use .get() with no default value since all of these should be present
    logger.info("Material parameters:")
    logger.info("   Rho: {rho}", rho=material_params.get("rho"))
    logger.info("   Lambda: {lam}", lam=material_params.get("lam"))
    logger.info("   Mu: {mu}", mu=material_params.get("mu"))
    if material_type == consts.MATERIAL_TYPE_COSSERAT:
        logger.info("   Nu: {nu}", nu=material_params.get("nu"))
        logger.info("   J: {J}", J=material_params.get("J"))
        logger.info("   Lambda (coupled): {lam_c}", lam_c=material_params.get("lam_c"))
        logger.info("   Mu (coupled): {mu_c}", mu_c=material_params.get("mu_c"))
        logger.info("   Nu (coupled): {nu_c}", nu_c=material_params.get("nu_c"))

    logger.info("Sources:")
    for i, source in enumerate(sources):
        logger.info("   Source {n}:", n=i + 1)
        logger.info("      Location: {location}", location=source.get("location"))
        source_type = source.get("type")
        if source_type == consts.SOURCE_TYPE_RICKER:
            logger.info("      Type: Ricker")
        else:
            err = f"Invalid source type: {source_type}. Must be 'Ricker'."
            logger.error(err)
            raise ValueError(err)
        logger.info("      Type: {type}", type=source.get("type"))
        logger.info(
            "      Central Frequency f0 (Hz): {f0}",
            f0=source.get("f0"),
        )
        logger.info(
            "      Factor: {factor}",
            factor=source.get("factor"),
        )
        logger.info(
            "      Tshift: {tshift}",
            tshift=source.get("tshift"),
        )
        logger.info("      f: {f}", f=source.get("f"))
        logger.info("      fc: {fc}", fc=source.get("fc"))
        if dim == consts.DIMENSION_2D:
            logger.info("      Angle: {angle}", angle=source.get("angle"))

    logger.info(
        "Digits precision: {digits_precision} (only relevant for 2D Python backend)",
        digits_precision=digits_precision,
    )

    logger.info("Receivers:")
    logger.info("   Network: {network}", network=receivers.get("network"))
    for i, receiver in enumerate(receivers.get("receiver_list")):
        logger.info("   Receiver {i}: {name}", i=i + 1, name=receiver.get("name"))
        logger.info("      Location: {location}", location=receiver.get("location"))
        logger.info("      Seismograms to output:")
        for seismogram_type in receiver.get("seismogram_type"):
            if seismogram_type == consts.SEISMOGRAM_TYPE_DISPLACEMENT:
                logger.info("         - Displacement")
            elif seismogram_type == consts.SEISMOGRAM_TYPE_ROTATION:
                logger.info("         - Rotation")
            else:
                err = f"Invalid seismogram type: {seismogram_type}. Must be 0 (Displacement) or 1 (Rotation)."
                logger.error(err)
                raise ValueError(err)

    if spherical_wavefield is not None:
        logger.info("Spherical wavefield output:")
        logger.info("   Center: {center}", center=spherical_wavefield.get("center"))
        logger.info(
            "   Radii: {num_radii} shells from {r_min} to {r_max}",
            num_radii=spherical_wavefield.get("num_radii"),
            r_min=spherical_wavefield.get("r_min"),
            r_max=spherical_wavefield.get("r_max"),
        )
        logger.info(
            "   Angular samples: {num_theta} theta x {num_phi} phi",
            num_theta=spherical_wavefield.get("num_theta"),
            num_phi=spherical_wavefield.get("num_phi"),
        )
        logger.info(
            "   Steps per snapshot: {steps_per_snapshot}",
            steps_per_snapshot=spherical_wavefield.get("steps_per_snapshot"),
        )
        logger.info(
            "   Directory: {directory}",
            directory=spherical_wavefield.get("directory")
            or "(default: <output-dir>/spherical_wavefield)",
        )

    # Handle backend selection
    fortran_built = fortran_available(dim, material_type)
    use_fortran = True
    if backend == consts.BACKEND_PYTHON:
        # Explicitly requested Python backend
        use_fortran = False
        logger.info("Using Python backend (as requested)")
    elif not fortran_built:
        # Fortran not available
        if backend == consts.BACKEND_AUTO:
            use_fortran = False
            warnings.warn(
                "Fortran backend not available. Falling back to Python backend. "
                "This will be significantly slower for 2D cases (~21x).",
                UserWarning,
                stacklevel=2,
            )
            logger.warning("WARNING: Using Python backend (Fortran unavailable)")
        else:
            logger.error("ERROR: Fortran backend is not available.")
            logger.error("       The Fortran backend is required for performance.")
            logger.error(
                "       Use --allow-python-backend or set backend: auto in params.yaml to fallback to Python (slower)."
            )
            logger.info(
                "       Use --use-python-backend or set backend: python in params.yaml to explicitly use Python."
            )
            sys.exit(1)
    else:
        # Fortran available and will be used
        logger.info("Using Fortran backend")

    # Fail fast on wavefield prerequisites before the (potentially long) trace loop.
    if spherical_wavefield is not None:
        if not (use_fortran and fortran_built):
            logger.error(
                "Spherical wavefield output requires the Fortran backend, but the "
                "Python backend is selected or Fortran is unavailable."
            )
            logger.error(
                "Remove --use-python-backend / 'backend: python', ensure the native "
                "extensions are built, or drop the 'spherical_wavefield' block."
            )
            sys.exit(1)
        try:
            import h5py  # noqa: F401, PLC0415  (probe availability before the trace loop)
        except ImportError:
            logger.error(
                "Spherical wavefield output requires h5py. Install it with "
                "`pip install cosserat_solver[wavefield]`."
            )
            sys.exit(1)

    source_objects = []
    earliest_start_time = float("inf")
    for source in sources:
        if source.get("type") == consts.SOURCE_TYPE_RICKER:
            if dim == consts.DIMENSION_2D:
                obj = cosserat_solver.ricker.Ricker2D(source)
            elif dim == consts.DIMENSION_3D:
                obj = cosserat_solver.ricker.Ricker3D(source)
            else:
                err = f"Invalid dimension: {dim}. Must be 2 or 3."
                logger.error(err)
                raise ValueError(err)
        if obj.start_time < earliest_start_time:
            earliest_start_time = obj.start_time
        source_objects.append(obj)
    if len(source_objects) == 0:
        err = (
            "No valid sources found. At least one source of type 'Ricker' is required."
        )
        logger.error(err)
        raise ValueError(err)

    logger.info("General simulation parameters:")
    logger.info("   dt: {dt}", dt=simulation_params.get("dt"))
    logger.info("   N: {N}", N=simulation_params.get("N"))
    if simulation_params.get("t0") is None:
        logger.info(
            "   t0: None (will be set to the earliest source start time: {earliest_start_time})",
            earliest_start_time=earliest_start_time,
        )
        simulation_params["t0"] = earliest_start_time
    else:
        logger.info("   t0: {t0}", t0=simulation_params.get("t0"))
    logger.info(
        "   Refinement factor: {refinement_factor}",
        refinement_factor=simulation_params.get("refinement_factor"),
    )
    logger.info(
        "   Extension factor: {extension_factor}",
        extension_factor=simulation_params.get("extension_factor"),
    )
    est_array_size = (
        simulation_params.get("N")
        * simulation_params.get("refinement_factor")
        * simulation_params.get("extension_factor")
    )
    logger.info(
        "   Estimated array size: {est_array_size} (N * refinement_factor * extension_factor)",
        est_array_size=est_array_size,
    )

    logger.info("Getting OpenMP information")
    # Validate mutually exclusive OpenMP flags
    if args.force_use_openmp and args.force_no_openmp:
        logger.error("--force-use-openmp and --force-no-openmp are mutually exclusive.")
        sys.exit(1)
    info = {}
    for libname in ("libgomp.so.1", "libomp.so", "libiomp5.so", "libomp.dylib"):
        try:
            lib = ctypes.CDLL(libname)
            info["available"] = True
            info["max_threads"] = lib.omp_get_max_threads()
            info["num_procs"] = lib.omp_get_num_procs()
            info["runtime_lib"] = libname
            break
        except OSError:
            continue
    if info:
        logger.info(
            "   OpenMP runtime library found: {runtime_lib}",
            runtime_lib=info["runtime_lib"],
        )
        logger.info(
            "   OpenMP max threads: {max_threads}", max_threads=info["max_threads"]
        )
        logger.info(
            "   OpenMP number of processors: {num_procs}", num_procs=info["num_procs"]
        )
        if est_array_size < 1000 and not args.force_use_openmp and use_fortran:
            logger.info(
                "   Fortran is being used, but the estimated array size is small (<1000). OpenMP parallelization will be skipped."
            )
    else:
        logger.info(
            "   No OpenMP runtime library found at libgomp.so.1, libomp.so, libiomp5.so, or libomp.dylib."
        )

    logger.info("=" * 40)
    logger.info("Beginning trace generation step at {time}", time=datetime.now())
    logger.info("=" * 40)
    trace_generation_start = time.perf_counter()

    for i, receiver in enumerate(receivers.get("receiver_list")):
        logger.debug("=" * 40)
        logger.info(
            "Generating traces for seismogram {name} at location {location} ({n} of {total})",
            name=receiver.get("name"),
            location=receiver.get("location"),
            n=i + 1,
            total=len(receivers.get("receiver_list")),
        )
        logger.debug("=" * 40)
        cosserat_solver.trace_generator.generate_trace(
            receiver,
            dim,
            material_type,
            material_params,
            source_objects,
            simulation_params,
            digits_precision,
            output_dir=args.o if args.o else "OUTPUT_FILES",
            trace_prefix=f"{receivers.get('network')}.{receiver.get('name')}.S{2 if dim == consts.DIMENSION_2D else 3}",
            save_to_file=True,
            use_fortran=use_fortran,
            force_use_openmp=args.force_use_openmp,
            force_no_openmp=args.force_no_openmp,
            precision=precision,
        )
    logger.info("=" * 40)
    logger.info("Finished trace generation step at {time}", time=datetime.now())
    logger.info(
        "Generated {n} traces in {duration:.2f} seconds",
        n=len(receivers.get("receiver_list")),
        duration=time.perf_counter() - trace_generation_start,
    )
    logger.info("=" * 40)

    if spherical_wavefield is not None:
        # t0 is already concrete in simulation_params (resolved above), so the
        # wavefield shares the traces' time grid.
        directory = spherical_wavefield["directory"] or os.path.join(
            args.o if args.o else "OUTPUT_FILES", "spherical_wavefield"
        )
        os.makedirs(directory, exist_ok=True)
        output_path = os.path.join(directory, "spherical_wavefield.h5")

        radii = np.linspace(
            spherical_wavefield["r_min"],
            spherical_wavefield["r_max"],
            spherical_wavefield["num_radii"],
        )
        theta = np.linspace(0.0, np.pi, spherical_wavefield["num_theta"])
        phi = np.linspace(
            0.0, 2.0 * np.pi, spherical_wavefield["num_phi"], endpoint=False
        )

        # steps_per_snapshot lives in the wavefield block; the API reads it from
        # simulation_params, so inject it into a copy scoped to this one call.
        wavefield_sim_params = dict(simulation_params)
        wavefield_sim_params["steps_per_snapshot"] = spherical_wavefield[
            "steps_per_snapshot"
        ]

        logger.info("=" * 40)
        logger.info("Beginning spherical wavefield step at {time}", time=datetime.now())
        logger.info("=" * 40)
        wavefield_start = time.perf_counter()

        meta = cosserat_solver.spherical_wavefield.write_spherical_wavefield(
            output_path,
            radii,
            theta,
            phi,
            dim,
            material_type,
            material_params,
            source_objects,
            wavefield_sim_params,
            use_fortran=use_fortran,
            force_use_openmp=args.force_use_openmp,
            force_no_openmp=args.force_no_openmp,
            precision=precision,
            radial_chunk_size=spherical_wavefield["radial_chunk_size"],
            compression=spherical_wavefield["compression"],
            write_xdmf=spherical_wavefield["write_xdmf"],
            center=spherical_wavefield["center"],
        )

        logger.info("=" * 40)
        logger.info("Finished spherical wavefield step at {time}", time=datetime.now())
        logger.info(
            "Wrote {n} snapshots (field shape {shape}) in {duration:.2f} seconds",
            n=meta["n_snapshots"],
            shape=meta["field_shape"],
            duration=time.perf_counter() - wavefield_start,
        )
        logger.info("   HDF5: {path}", path=meta["h5_path"])
        if meta["xdmf_path"] is not None:
            logger.info("   XDMF: {path}", path=meta["xdmf_path"])
        logger.info("=" * 40)
