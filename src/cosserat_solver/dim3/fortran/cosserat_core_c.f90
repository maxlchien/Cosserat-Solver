! C-compatible wrapper module for Python interface
!=====================================================
module cosserat_core_c
  use iso_c_binding
  use cosserat_kinds, only: rk
  use cosserat_core
  use cosserat_core_f64, only: greens_mixed_force_points_vectorized_f64 => greens_mixed_force_points_vectorized
  use iso_fortran_env, only: real64
  implicit none
contains

  !---------------------------------------------
  ! Wrapper for greens_mixed_force
  !---------------------------------------------
  subroutine greens_mixed_force_wrapper(x, omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, result_real, result_imag) &
    bind(C, name="greens_mixed_force_wrapper")
    real(c_double), intent(in) :: x(3)
    real(c_double), intent(in), value :: omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    real(c_double), intent(out) :: result_real(6, 6)
    real(c_double), intent(out) :: result_imag(6, 6)
    complex(rk) :: result_quad(6, 6)
    real(rk) :: x_quad(3)
    real(rk) :: omega_q, rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q

    x_quad = real(x, rk)
    omega_q = real(omega, rk)
    rho_q = real(rho, rk)
    lam_q = real(lam, rk)
    mu_q = real(mu, rk)
    nu_q = real(nu, rk)
    J_q = real(J, rk)
    lam_c_q = real(lam_c, rk)
    mu_c_q = real(mu_c, rk)
    nu_c_q = real(nu_c, rk)

    result_quad = greens_mixed_force(x_quad, omega_q, rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q)
    result_real = real(real(result_quad), kind=c_double)
    result_imag = real(aimag(result_quad), kind=c_double)
  end subroutine greens_mixed_force_wrapper

  !---------------------------------------------
  ! Wrapper for greens_displacement_force
  !---------------------------------------------
  subroutine greens_displacement_force_wrapper(x, omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, result_real, result_imag) &
    bind(C, name="greens_displacement_force_wrapper")
    real(c_double), intent(in) :: x(3)
    real(c_double), intent(in), value :: omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    real(c_double), intent(out) :: result_real(6, 3)
    real(c_double), intent(out) :: result_imag(6, 3)
    complex(rk) :: result_quad(6, 3)
    real(rk) :: x_quad(3)
    real(rk) :: omega_q, rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q

    x_quad = real(x, rk)
    omega_q = real(omega, rk)
    rho_q = real(rho, rk)
    lam_q = real(lam, rk)
    mu_q = real(mu, rk)
    nu_q = real(nu, rk)
    J_q = real(J, rk)
    lam_c_q = real(lam_c, rk)
    mu_c_q = real(mu_c, rk)
    nu_c_q = real(nu_c, rk)

    result_quad = greens_displacement_force(x_quad, omega_q, rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q)
    result_real = real(real(result_quad), kind=c_double)
    result_imag = real(aimag(result_quad), kind=c_double)
  end subroutine greens_displacement_force_wrapper

  !---------------------------------------------
  ! Wrapper for greens_rotation_force
  !---------------------------------------------
  subroutine greens_rotation_force_wrapper(x, omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, result_real, result_imag) &
    bind(C, name="greens_rotation_force_wrapper")
    real(c_double), intent(in) :: x(3)
    real(c_double), intent(in), value :: omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    real(c_double), intent(out) :: result_real(6, 3)
    real(c_double), intent(out) :: result_imag(6, 3)
    complex(rk) :: result_quad(6, 3)
    real(rk) :: x_quad(3)
    real(rk) :: omega_q, rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q

    x_quad = real(x, rk)
    omega_q = real(omega, rk)
    rho_q = real(rho, rk)
    lam_q = real(lam, rk)
    mu_q = real(mu, rk)
    nu_q = real(nu, rk)
    J_q = real(J, rk)
    lam_c_q = real(lam_c, rk)
    mu_c_q = real(mu_c, rk)
    nu_c_q = real(nu_c, rk)

    result_quad = greens_rotation_force(x_quad, omega_q, rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q)
    result_real = real(real(result_quad), kind=c_double)
    result_imag = real(aimag(result_quad), kind=c_double)
  end subroutine greens_rotation_force_wrapper

  !---------------------------------------------
  ! Wrapper for greens_displacement_force_static
  !---------------------------------------------
  subroutine greens_displacement_force_static_wrapper(x, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, result_real, result_imag) &
    bind(C, name="greens_displacement_force_static_wrapper")
    real(c_double), intent(in) :: x(3)
    real(c_double), intent(in), value :: rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    real(c_double), intent(out) :: result_real(6, 3)
    real(c_double), intent(out) :: result_imag(6, 3)
    complex(rk) :: result_quad(6, 3)
    real(rk) :: x_quad(3)
    real(rk) :: rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q

    x_quad = real(x, rk)
    rho_q = real(rho, rk)
    lam_q = real(lam, rk)
    mu_q = real(mu, rk)
    nu_q = real(nu, rk)
    J_q = real(J, rk)
    lam_c_q = real(lam_c, rk)
    mu_c_q = real(mu_c, rk)
    nu_c_q = real(nu_c, rk)

    result_quad = greens_displacement_force_static(x_quad, rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q)
    result_real = real(real(result_quad), kind=c_double)
    result_imag = real(aimag(result_quad), kind=c_double)
  end subroutine greens_displacement_force_static_wrapper

  !---------------------------------------------
  ! Wrapper for greens_rotation_force_static
  !---------------------------------------------
  subroutine greens_rotation_force_static_wrapper(x, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, result_real, result_imag) &
    bind(C, name="greens_rotation_force_static_wrapper")
    real(c_double), intent(in) :: x(3)
    real(c_double), intent(in), value :: rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    real(c_double), intent(out) :: result_real(6, 3)
    real(c_double), intent(out) :: result_imag(6, 3)
    complex(rk) :: result_quad(6, 3)
    real(rk) :: x_quad(3)
    real(rk) :: rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q

    x_quad = real(x, rk)
    rho_q = real(rho, rk)
    lam_q = real(lam, rk)
    mu_q = real(mu, rk)
    nu_q = real(nu, rk)
    J_q = real(J, rk)
    lam_c_q = real(lam_c, rk)
    mu_c_q = real(mu_c, rk)
    nu_c_q = real(nu_c, rk)

    result_quad = greens_rotation_force_static(x_quad, rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q)
    result_real = real(real(result_quad), kind=c_double)
    result_imag = real(aimag(result_quad), kind=c_double)
  end subroutine greens_rotation_force_static_wrapper

  !---------------------------------------------
  ! Wrapper for vectorized Green's functions
  !---------------------------------------------

  subroutine greens_mixed_force_vectorized_wrapper(x, omega, n_omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, &
    force_use_openmp, force_no_openmp, result_real, result_imag) &
    bind(C, name="greens_mixed_force_vectorized_wrapper")
    real(c_double), intent(in) :: x(3)
    integer(c_int), intent(in), value :: n_omega
    real(c_double), intent(in) :: omega(n_omega)
    real(c_double), intent(in), value :: rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    logical(c_bool), intent(in), value :: force_use_openmp, force_no_openmp
    real(c_double), intent(out) :: result_real(n_omega, 6, 6)
    real(c_double), intent(out) :: result_imag(n_omega, 6, 6)

    real(rk), allocatable :: omega_q(:)
    complex(rk), allocatable :: result_quad(:,:,:)
    real(rk) :: x_quad(3)
    real(rk) :: rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q
    integer :: i
    logical :: force_use, force_no

    ! Allocate arrays
    allocate(omega_q(n_omega))
    allocate(result_quad(n_omega, 6, 6))

    ! Convert inputs to rk kind
    x_quad = real(x, rk)
    rho_q = real(rho, rk)
    lam_q = real(lam, rk)
    mu_q = real(mu, rk)
    nu_q = real(nu, rk)
    J_q = real(J, rk)
    lam_c_q = real(lam_c, rk)
    mu_c_q = real(mu_c, rk)
    nu_c_q = real(nu_c, rk)
    force_use = force_use_openmp
    force_no = force_no_openmp
    omega_q = real(omega, rk)

    ! Call vectorized Fortran function with conditional optional arguments
    if (force_use) then
      result_quad = greens_mixed_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q, force_use_openmp=.true.)
    else if (force_no) then
      result_quad = greens_mixed_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q, force_no_openmp=.true.)
    else
      result_quad = greens_mixed_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q)
    end if

    ! Convert results back to C-compatible arrays
    result_real = real(real(result_quad), kind=c_double)
    result_imag = real(aimag(result_quad), kind=c_double)

    ! Deallocate arrays
    deallocate(omega_q)
    deallocate(result_quad)
  end subroutine greens_mixed_force_vectorized_wrapper

  subroutine greens_mixed_force_points_vectorized_wrapper(points, n_points, omega, n_omega, &
    rho, lam, mu, nu, J, lam_c, mu_c, nu_c, &
    force_use_openmp, force_no_openmp, precision, result_real, result_imag) &
    bind(C, name="greens_mixed_force_points_vectorized_wrapper")
    integer(c_int), intent(in), value :: n_points, n_omega, precision
    real(c_double), intent(in) :: points(3, n_points)
    real(c_double), intent(in) :: omega(n_omega)
    real(c_double), intent(in), value :: rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    logical(c_bool), intent(in), value :: force_use_openmp, force_no_openmp
    real(c_double), intent(out) :: result_real(n_omega, 6, 6, n_points)
    real(c_double), intent(out) :: result_imag(n_omega, 6, 6, n_points)

    ! precision is the bit width: 128 (quad, the reference) or 64 (double).
    ! The Python wrapper validates it; anything else is a programming error.
    select case (precision)
    case (128)
      call mixed_points_f128(points, n_points, omega, n_omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, &
        force_use_openmp, force_no_openmp, result_real, result_imag)
    case (64)
      call mixed_points_f64(points, n_points, omega, n_omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, &
        force_use_openmp, force_no_openmp, result_real, result_imag)
    case default
      error stop "greens_mixed_force_points_vectorized_wrapper: precision must be 64 or 128"
    end select
  end subroutine greens_mixed_force_points_vectorized_wrapper

  subroutine mixed_points_f128(points, n_points, omega, n_omega, &
    rho, lam, mu, nu, J, lam_c, mu_c, nu_c, &
    force_use_openmp, force_no_openmp, result_real, result_imag)
    integer(c_int), intent(in), value :: n_points, n_omega
    real(c_double), intent(in) :: points(3, n_points)
    real(c_double), intent(in) :: omega(n_omega)
    real(c_double), intent(in), value :: rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    logical(c_bool), intent(in), value :: force_use_openmp, force_no_openmp
    real(c_double), intent(out) :: result_real(n_omega, 6, 6, n_points)
    real(c_double), intent(out) :: result_imag(n_omega, 6, 6, n_points)

    real(rk), allocatable :: omega_k(:)
    real(rk), allocatable :: points_k(:,:)
    complex(rk), allocatable :: result_k(:,:,:,:)
    real(rk) :: rho_k, lam_k, mu_k, nu_k, J_k, lam_c_k, mu_c_k, nu_c_k
    logical :: force_use, force_no

    ! Allocate arrays
    allocate(omega_k(n_omega))
    allocate(points_k(3, n_points))
    allocate(result_k(n_omega, 6, 6, n_points))

    ! Convert inputs to the working kind
    points_k = real(points, rk)
    rho_k = real(rho, rk)
    lam_k = real(lam, rk)
    mu_k = real(mu, rk)
    nu_k = real(nu, rk)
    J_k = real(J, rk)
    lam_c_k = real(lam_c, rk)
    mu_c_k = real(mu_c, rk)
    nu_c_k = real(nu_c, rk)
    force_use = force_use_openmp
    force_no = force_no_openmp
    omega_k = real(omega, rk)

    ! Call batched Fortran function with conditional optional arguments
    if (force_use) then
      result_k = greens_mixed_force_points_vectorized(points_k, n_points, omega_k, n_omega, &
                                      rho_k, lam_k, mu_k, nu_k, J_k, lam_c_k, mu_c_k, nu_c_k, force_use_openmp=.true.)
    else if (force_no) then
      result_k = greens_mixed_force_points_vectorized(points_k, n_points, omega_k, n_omega, &
                                      rho_k, lam_k, mu_k, nu_k, J_k, lam_c_k, mu_c_k, nu_c_k, force_no_openmp=.true.)
    else
      result_k = greens_mixed_force_points_vectorized(points_k, n_points, omega_k, n_omega, &
                                      rho_k, lam_k, mu_k, nu_k, J_k, lam_c_k, mu_c_k, nu_c_k)
    end if

    ! Convert results back to C-compatible arrays
    result_real = real(real(result_k), kind=c_double)
    result_imag = real(aimag(result_k), kind=c_double)

    ! Deallocate arrays
    deallocate(omega_k)
    deallocate(points_k)
    deallocate(result_k)
  end subroutine mixed_points_f128

  subroutine mixed_points_f64(points, n_points, omega, n_omega, &
    rho, lam, mu, nu, J, lam_c, mu_c, nu_c, &
    force_use_openmp, force_no_openmp, result_real, result_imag)
    integer(c_int), intent(in), value :: n_points, n_omega
    real(c_double), intent(in) :: points(3, n_points)
    real(c_double), intent(in) :: omega(n_omega)
    real(c_double), intent(in), value :: rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    logical(c_bool), intent(in), value :: force_use_openmp, force_no_openmp
    real(c_double), intent(out) :: result_real(n_omega, 6, 6, n_points)
    real(c_double), intent(out) :: result_imag(n_omega, 6, 6, n_points)

    real(real64), allocatable :: omega_k(:)
    real(real64), allocatable :: points_k(:,:)
    complex(real64), allocatable :: result_k(:,:,:,:)
    real(real64) :: rho_k, lam_k, mu_k, nu_k, J_k, lam_c_k, mu_c_k, nu_c_k
    logical :: force_use, force_no

    ! Allocate arrays
    allocate(omega_k(n_omega))
    allocate(points_k(3, n_points))
    allocate(result_k(n_omega, 6, 6, n_points))

    ! Convert inputs to the working kind
    points_k = real(points, real64)
    rho_k = real(rho, real64)
    lam_k = real(lam, real64)
    mu_k = real(mu, real64)
    nu_k = real(nu, real64)
    J_k = real(J, real64)
    lam_c_k = real(lam_c, real64)
    mu_c_k = real(mu_c, real64)
    nu_c_k = real(nu_c, real64)
    force_use = force_use_openmp
    force_no = force_no_openmp
    omega_k = real(omega, real64)

    ! Call batched Fortran function with conditional optional arguments
    if (force_use) then
      result_k = greens_mixed_force_points_vectorized_f64(points_k, n_points, omega_k, n_omega, &
                                      rho_k, lam_k, mu_k, nu_k, J_k, lam_c_k, mu_c_k, nu_c_k, force_use_openmp=.true.)
    else if (force_no) then
      result_k = greens_mixed_force_points_vectorized_f64(points_k, n_points, omega_k, n_omega, &
                                      rho_k, lam_k, mu_k, nu_k, J_k, lam_c_k, mu_c_k, nu_c_k, force_no_openmp=.true.)
    else
      result_k = greens_mixed_force_points_vectorized_f64(points_k, n_points, omega_k, n_omega, &
                                      rho_k, lam_k, mu_k, nu_k, J_k, lam_c_k, mu_c_k, nu_c_k)
    end if

    ! Convert results back to C-compatible arrays
    result_real = real(real(result_k), kind=c_double)
    result_imag = real(aimag(result_k), kind=c_double)

    ! Deallocate arrays
    deallocate(omega_k)
    deallocate(points_k)
    deallocate(result_k)
  end subroutine mixed_points_f64

  subroutine greens_displacement_force_vectorized_wrapper(x, omega, n_omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, &
    force_use_openmp, force_no_openmp, result_real, result_imag) &
    bind(C, name="greens_displacement_force_vectorized_wrapper")
    real(c_double), intent(in) :: x(3)
    integer(c_int), intent(in), value :: n_omega
    real(c_double), intent(in) :: omega(n_omega)
    real(c_double), intent(in), value :: rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    logical(c_bool), intent(in), value :: force_use_openmp, force_no_openmp
    real(c_double), intent(out) :: result_real(n_omega, 6, 3)
    real(c_double), intent(out) :: result_imag(n_omega, 6, 3)

    real(rk), allocatable :: omega_q(:)
    complex(rk), allocatable :: result_quad(:,:,:)
    real(rk) :: x_quad(3)
    real(rk) :: rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q
    integer :: i
    logical :: force_use, force_no

    ! Allocate arrays
    allocate(omega_q(n_omega))
    allocate(result_quad(n_omega, 6, 3))

    ! Convert inputs to rk kind
    x_quad = real(x, rk)
    rho_q = real(rho, rk)
    lam_q = real(lam, rk)
    mu_q = real(mu, rk)
    nu_q = real(nu, rk)
    J_q = real(J, rk)
    lam_c_q = real(lam_c, rk)
    mu_c_q = real(mu_c, rk)
    nu_c_q = real(nu_c, rk)
    force_use = force_use_openmp
    force_no = force_no_openmp
    omega_q = real(omega, rk)

    ! Call vectorized Fortran function with conditional optional arguments
    if (force_use) then
      result_quad = greens_displacement_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q, force_use_openmp=.true.)
    else if (force_no) then
      result_quad = greens_displacement_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q, force_no_openmp=.true.)
    else
      result_quad = greens_displacement_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q)
    end if

    ! Convert results back to C-compatible arrays
    result_real = real(real(result_quad), kind=c_double)
    result_imag = real(aimag(result_quad), kind=c_double)

    ! Deallocate arrays
    deallocate(omega_q)
    deallocate(result_quad)
  end subroutine greens_displacement_force_vectorized_wrapper

  subroutine greens_rotation_force_vectorized_wrapper(x, omega, n_omega, rho, lam, mu, nu, J, lam_c, mu_c, nu_c, &
    force_use_openmp, force_no_openmp, result_real, result_imag) &
    bind(C, name="greens_rotation_force_vectorized_wrapper")
    real(c_double), intent(in) :: x(3)
    integer(c_int), intent(in), value :: n_omega
    real(c_double), intent(in) :: omega(n_omega)
    real(c_double), intent(in), value :: rho, lam, mu, nu, J, lam_c, mu_c, nu_c
    logical(c_bool), intent(in), value :: force_use_openmp, force_no_openmp
    real(c_double), intent(out) :: result_real(n_omega, 6, 3)
    real(c_double), intent(out) :: result_imag(n_omega, 6, 3)

    real(rk), allocatable :: omega_q(:)
    complex(rk), allocatable :: result_quad(:,:,:)
    real(rk) :: x_quad(3)
    real(rk) :: rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q
    integer :: i
    logical :: force_use, force_no

    ! Allocate arrays
    allocate(omega_q(n_omega))
    allocate(result_quad(n_omega, 6, 3))

    ! Convert inputs to rk kind
    x_quad = real(x, rk)
    rho_q = real(rho, rk)
    lam_q = real(lam, rk)
    mu_q = real(mu, rk)
    nu_q = real(nu, rk)
    J_q = real(J, rk)
    lam_c_q = real(lam_c, rk)
    mu_c_q = real(mu_c, rk)
    nu_c_q = real(nu_c, rk)
    force_use = force_use_openmp
    force_no = force_no_openmp
    omega_q = real(omega, rk)

    ! Call vectorized Fortran function with conditional optional arguments
    if (force_use) then
      result_quad = greens_rotation_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q, force_use_openmp=.true.)
    else if (force_no) then
      result_quad = greens_rotation_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q, force_no_openmp=.true.)
    else
      result_quad = greens_rotation_force_vectorized(x_quad, omega_q, n_omega, &
                                      rho_q, lam_q, mu_q, nu_q, J_q, lam_c_q, mu_c_q, nu_c_q)
    end if

    ! Convert results back to C-compatible arrays
    result_real = real(real(result_quad), kind=c_double)
    result_imag = real(aimag(result_quad), kind=c_double)

    ! Deallocate arrays
    deallocate(omega_q)
    deallocate(result_quad)
  end subroutine greens_rotation_force_vectorized_wrapper

end module cosserat_core_c
