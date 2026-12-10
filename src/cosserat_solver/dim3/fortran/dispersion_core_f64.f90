! Double-precision instantiation of the 3D Cosserat dispersion relations.
! The implementation lives in dispersion_core.inc.
module dispersion_core_f64
  use iso_fortran_env, only: rk => real64
  implicit none
  include "dispersion_core.inc"
end module dispersion_core_f64
