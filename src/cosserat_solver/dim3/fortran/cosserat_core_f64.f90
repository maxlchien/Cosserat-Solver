! Double-precision instantiation of the 3D Cosserat Green's functions.
! The implementation lives in cosserat_core.inc.
module cosserat_core_f64
  use iso_fortran_env, only: rk => real64
  use dispersion_core_f64
  implicit none
  include "cosserat_core.inc"
end module cosserat_core_f64
