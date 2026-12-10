# Cosserat Solver

Analytic simulation of wave propagation in an infinite homogeneous Cosserat
(micropolar) or elastic medium. The solver evaluates the Fourier-domain Green's
function exactly and inverse-transforms it to produce seismograms at receivers
or a wavefield on a spherical grid.

## Language

### Medium

**Material**:
The homogeneous medium a simulation runs in: its kind (Cosserat or elastic) and
its parameters (rho, lam, mu, nu, J, lam_c, mu_c, nu_c). An elastic Material is
a Material whose Cosserat coupling is absent, not a separate kind of simulation.
_Avoid_: material type, material params (as two separate things), medium

**Cutoff frequency**:
The angular frequency w0 below which the Cosserat rotational wave does not
propagate. Determined by the Material.

**Dispersion**:
The relation between angular frequency and the wavenumbers k1–k4 of the four
wave branches in a Cosserat Material, used inside the Green's function.

### Green's function

**Green's function**:
The 6×6 Fourier-domain response of a Material at an offset from a point force
and point couple: displacement and rotation (rows) due to force and couple
(columns). It depends only on the Material, the offset, and the angular
frequency; never on the Source.
_Avoid_: kernel, callback

**Green's function module**:
The one place that evaluates the Green's function. It owns the choice of
Backend, Precision and OpenMP policy and is constructed once per Material.
_Avoid_: greens wrapper, engine, core

**Backend**:
Which implementation evaluates the Green's function: Fortran, Python, or auto
(Fortran if built, otherwise Python).

**Precision**:
The floating-point precision the Green's function is evaluated at: quad or
double. Chosen explicitly by the caller; quad is the default and the reference.
_Avoid_: digits precision (that is the 2D Python setting, a count of decimal
digits, not this)

**OpenMP policy**:
Whether a vectorized Green's function evaluation parallelizes: auto, on, or off.
_Avoid_: force_use_openmp / force_no_openmp as a concept (they are one policy,
not two flags)

### Sources and receivers

**Source**:
A point excitation at a location with a force vector f, a couple vector fc, and
a spectrum in angular frequency. A Ricker source is the one kind currently
supported.

**Spectrum**:
The Source's amplitude as a function of angular frequency. Multiplied with the
Green's function during trace synthesis, outside the Green's function module.

**Receiver**:
A location at which seismograms are produced, named by network and station.
_Avoid_: station (alone), point

**Trace** / **Seismogram**:
A time series of one displacement or rotation component at a Receiver, summed
over all Sources. Written as a channel file (`.semd` displacement, `.semr`
rotation).

**Spherical wavefield**:
The displacement and rotation field sampled on concentric spherical shells
around a single Source, at snapshot times, written as HDF5/XDMF.
_Avoid_: radial wavefield

### Time grid

**Time grid**:
The output sampling: start time t0, step dt, and N samples.

**Extension factor**:
How many times longer than the Time grid the window used for the inverse
transform is, to suppress wrap-around.

**Refinement factor**:
How many times finer than dt the inverse transform samples, to suppress
aliasing.
