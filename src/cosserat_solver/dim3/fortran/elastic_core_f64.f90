! Double-precision instantiation of the 3D elastic Green's functions.
! The implementation lives in elastic_core.inc.
module elastic_core_f64
  use iso_fortran_env, only: rk => real64
  implicit none
  include "elastic_core.inc"
end module elastic_core_f64
