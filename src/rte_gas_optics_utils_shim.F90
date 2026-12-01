! This code is part of the CUDA kernels for RTE+RRTMGP.
!
! In rte/kernels/api/mo_gas_optics_utils.F90, get_layer_number and
!   interp_tlev_from_tlay are declared as plain Fortran external procedures
!   (no bind(C)). get_layer_number also depends on m_dry and grav, which the
!   user can change at run time via init_constants(). These shims provide the
!   external symbols and forward to the CUDA implementation together with the
!   current values of the constants.
! -------------------------------------------------------------------------------------------------
subroutine get_layer_number(ncol, nlay, vmr_h2o, plev, col_dry)
  use mo_rte_kind,             only: wp
  use mo_gas_optics_constants, only: m_dry, grav
  implicit none
  integer,                           intent(in ) :: ncol, nlay
  real(wp), dimension(ncol, nlay  ), intent(in ) :: vmr_h2o
  real(wp), dimension(ncol, nlay+1), intent(in ) :: plev
  real(wp), dimension(ncol, nlay  ), intent(out) :: col_dry

  interface
    subroutine get_layer_number_cuda(ncol, nlay, vmr_h2o, plev, col_dry, m_dry, grav) &
        bind(C, name="rte_rrtmgp_cuda_get_layer_number")
      use mo_rte_kind, only: wp
      integer,                           intent(in ) :: ncol, nlay
      real(wp), dimension(ncol, nlay  ), intent(in ) :: vmr_h2o
      real(wp), dimension(ncol, nlay+1), intent(in ) :: plev
      real(wp), dimension(ncol, nlay  ), intent(out) :: col_dry
      real(wp),                          intent(in ) :: m_dry, grav
    end subroutine get_layer_number_cuda
  end interface

  call get_layer_number_cuda(ncol, nlay, vmr_h2o, plev, col_dry, m_dry, grav)
end subroutine get_layer_number
! -------------------------------------------------------------------------------------------------
subroutine interp_tlev_from_tlay(ncol, nlay, tlay, play, plev, tlev)
  use mo_rte_kind, only: wp
  implicit none
  integer,                           intent(in ) :: ncol, nlay
  real(wp), dimension(ncol, nlay  ), intent(in ) :: tlay, play
  real(wp), dimension(ncol, nlay+1), intent(in ) :: plev
  real(wp), dimension(ncol, nlay+1), intent(out) :: tlev

  interface
    subroutine interp_tlev_from_tlay_cuda(ncol, nlay, tlay, play, plev, tlev) &
        bind(C, name="rte_rrtmgp_cuda_interp_tlev_from_tlay")
      use mo_rte_kind, only: wp
      integer,                           intent(in ) :: ncol, nlay
      real(wp), dimension(ncol, nlay  ), intent(in ) :: tlay, play
      real(wp), dimension(ncol, nlay+1), intent(in ) :: plev
      real(wp), dimension(ncol, nlay+1), intent(out) :: tlev
    end subroutine interp_tlev_from_tlay_cuda
  end interface

  call interp_tlev_from_tlay_cuda(ncol, nlay, tlay, play, plev, tlev)
end subroutine interp_tlev_from_tlay
