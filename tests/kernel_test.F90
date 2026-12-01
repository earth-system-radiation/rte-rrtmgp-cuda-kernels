! This code is part of the CUDA kernels for RTE+RRTMGP.
!
! Differential test of the kernel API. The same program is built twice:
!   - against rte-rrtmgp's Fortran CPU kernels:  "kernel_test write <file>"
!     stores the results of every call as the reference;
!   - against the CUDA kernels:                  "kernel_test compare <file>"
!     repeats the calls and compares with the reference.
! The calls cover the options that rte-rrtmgp's own tests exercise little or not
! at all: multi-angle and rescaled longwave transport, Jacobians, broadband
! integration, diffuse boundary conditions, both vertical orientations,
! sun-below-horizon columns, n-stream increments, subsets, and run-time
! physical constants.
!
! The kernels are called with plain host arrays, so the CUDA build also
! exercises the copy-in/copy-out path of the device mapping.
! -------------------------------------------------------------------------------------------------
module mo_kernel_test_utils
  use mo_rte_kind, only: wp, wl
  implicit none
  private
  public :: uniform, record, finish, init

  integer, parameter :: i8 = selected_int_kind(18)
  integer(i8)        :: state = 88172645463325252_i8

  character(len=8)   :: mode
  integer            :: unit
  logical            :: failed = .false.
  integer            :: nsections = 0
  real(wp)           :: tolerance

  interface uniform
    module procedure uniform_1d, uniform_2d, uniform_3d, uniform_4d
  end interface
  interface record
    module procedure record_1d, record_2d, record_3d, record_4d
  end interface
contains
  ! ---------------------------------------------------------------------------
  ! Portable pseudo-random numbers in [lo, hi): xorshift64
  real(wp) function next(lo, hi)
    real(wp), intent(in) :: lo, hi
    state = ieor(state, ishft(state,  13))
    state = ieor(state, ishft(state,  -7))
    state = ieor(state, ishft(state,  17))
    next = lo + (hi - lo) * real(ishft(state, -11), wp) / 9007199254740992._wp
  end function next

  subroutine uniform_1d(a, lo, hi)
    real(wp), intent(out) :: a(:)
    real(wp), intent(in)  :: lo, hi
    integer :: i
    do i = 1, size(a)
      a(i) = next(lo, hi)
    end do
  end subroutine uniform_1d

  subroutine uniform_2d(a, lo, hi)
    real(wp), intent(out) :: a(:,:)
    real(wp), intent(in)  :: lo, hi
    integer :: j
    do j = 1, size(a,2)
      call uniform_1d(a(:,j), lo, hi)
    end do
  end subroutine uniform_2d

  subroutine uniform_3d(a, lo, hi)
    real(wp), intent(out) :: a(:,:,:)
    real(wp), intent(in)  :: lo, hi
    integer :: k
    do k = 1, size(a,3)
      call uniform_2d(a(:,:,k), lo, hi)
    end do
  end subroutine uniform_3d

  subroutine uniform_4d(a, lo, hi)
    real(wp), intent(out) :: a(:,:,:,:)
    real(wp), intent(in)  :: lo, hi
    integer :: l
    do l = 1, size(a,4)
      call uniform_3d(a(:,:,:,l), lo, hi)
    end do
  end subroutine uniform_4d
  ! ---------------------------------------------------------------------------
  subroutine init(file)
    character(len=*), intent(in) :: file
    character(len=256) :: arg
    call get_command_argument(1, arg)
    mode = trim(arg)
    ! Differences come from the order of operations and from the GPU's math
    ! library; they are a few ulps per operation, amplified in the solvers.
    tolerance = 1.e4_wp * epsilon(1._wp)
    select case(mode)
      case("write")
        open(newunit=unit, file=file, access="stream", form="unformatted", status="replace")
      case("compare")
        open(newunit=unit, file=file, access="stream", form="unformatted", status="old")
      case default
        print *, "usage: kernel_test write|compare <file>"
        error stop 2
    end select
  end subroutine init

  subroutine record_1d(name, a)
    character(len=*), intent(in) :: name
    real(wp),         intent(in) :: a(:)
    character(len=48) :: ref_name
    integer :: n
    real(wp), allocatable :: ref(:)
    real(wp) :: scale, err

    nsections = nsections + 1
    if(mode == "write") then
      ref_name = name
      write(unit) ref_name, size(a), a
    else
      read(unit) ref_name, n
      if(ref_name /= name .or. n /= size(a)) then
        print '(a)', "Reference file does not match this test: " // trim(name) // " vs " // trim(ref_name)
        error stop 1
      end if
      allocate(ref(n))
      read(unit) ref
      if(any(ref /= ref) .or. any(a /= a)) then
        err = huge(err)
      else
        scale = max(maxval(abs(ref)), tiny(scale))
        err = maxval(abs(a - ref)) / scale
      end if
      if(err > tolerance) then
        failed = .true.
        print '(a,a48,es10.2,a)', "FAIL ", name, err, "  (max abs difference relative to max abs value)"
      else
        print '(a,a48,es10.2)',   "ok   ", name, err
      end if
    end if
  end subroutine record_1d

  subroutine record_2d(name, a)
    character(len=*), intent(in) :: name
    real(wp),         intent(in) :: a(:,:)
    call record_1d(name, reshape(a, [size(a)]))
  end subroutine record_2d

  subroutine record_3d(name, a)
    character(len=*), intent(in) :: name
    real(wp),         intent(in) :: a(:,:,:)
    call record_1d(name, reshape(a, [size(a)]))
  end subroutine record_3d

  subroutine record_4d(name, a)
    character(len=*), intent(in) :: name
    real(wp),         intent(in) :: a(:,:,:,:)
    call record_1d(name, reshape(a, [size(a)]))
  end subroutine record_4d

  subroutine finish()
    close(unit)
    if(mode == "compare") then
      print '(i0,a,es9.2)', nsections, " sections compared, tolerance ", tolerance
      if(failed) error stop 1
    end if
  end subroutine finish
end module mo_kernel_test_utils
! -------------------------------------------------------------------------------------------------
program kernel_test
  use mo_rte_kind,                    only: wp, wl
  use mo_kernel_test_utils,           only: uniform, record, finish, init
  use mo_rte_solver_kernels,          only: lw_solver_noscat, lw_solver_2stream, &
                                            sw_solver_noscat, sw_solver_2stream
  use mo_optical_props_kernels
  use mo_fluxes_broadband_kernels,    only: sum_broadband, net_broadband
  use mo_rte_util_array,              only: zero_array, set_to_scalar
  use mo_gas_optics_constants,        only: init_constants
  use mo_gas_optics_utils,            only: compute_Planck_source, get_layer_number, interp_tlev_from_tlay
  use mo_cloud_optics_rrtmgp_kernels, only: compute_cld_from_table
  implicit none

  ! Odd sizes, so nothing lines up with warps or blocks by accident.
  integer, parameter :: ncol = 37, nlay = 23, ngpt = 19, nbnd = 4, nmom1 = 4, nmom2 = 3
  integer, parameter :: nlev = nlay + 1

  real(wp), dimension(ncol, nlay, ngpt) :: tau, ssa, g, lay_src, f
  real(wp), dimension(ncol, nlev, ngpt) :: lev_src, flux_up, flux_dn, flux_dir
  real(wp), dimension(ncol,       ngpt) :: sfc_emis, sfc_src, sfc_srcJac, inc_flux, inc_flux_dif, &
                                           sfc_alb_dir, sfc_alb_dif
  real(wp), dimension(ncol, nlev)       :: bb_up, bb_dn, bb_dir, jac
  real(wp), dimension(ncol, nlay)       :: mu0
  real(wp), allocatable                 :: Ds(:,:,:), weights(:)
  ! Optical properties being incremented
  real(wp), dimension(ncol, nlay, ngpt)        :: t1, s1, g1
  real(wp), dimension(nmom1, ncol, nlay, ngpt) :: p1
  integer,  dimension(2, nbnd)          :: gpt_lims = reshape([1, 5, 6, 9, 10, 16, 17, 19], [2, nbnd])

  character(len=256) :: file
  integer  :: nmus, i, j, k
  logical  :: top_at_1, broadband, rescaling, dif_bc
  character(len=48) :: label

  call get_command_argument(2, file)
  call init(trim(file))

  ! ---------------------------------------------------------------------------
  ! Inputs. Optical depths span the series-expansion threshold of the LW source.
  call uniform(tau, 0._wp, 1._wp)
  tau = 3._wp * tau**4
  call uniform(ssa, 0._wp, 0.999_wp)
  call uniform(g,   0._wp, 0.9_wp)
  call uniform(f,   0._wp, 0.5_wp)
  call uniform(lay_src, 50._wp, 150._wp)
  call uniform(lev_src, 50._wp, 150._wp)
  call uniform(sfc_emis, 0.8_wp, 1._wp)
  call uniform(sfc_src, 100._wp, 200._wp)
  call uniform(sfc_srcJac, 0.5_wp, 2._wp)
  call uniform(inc_flux, 0._wp, 10._wp)
  call uniform(inc_flux_dif, 0._wp, 20._wp)
  call uniform(sfc_alb_dir, 0._wp, 0.6_wp)
  call uniform(sfc_alb_dif, 0._wp, 0.6_wp)
  call uniform(mu0, 0.05_wp, 1._wp)
  ! Sun below the horizon in some columns, including one where the surface
  ! layer is dark and the top layer is not (spherical geometry).
  mu0(1, :) = -0.2_wp
  mu0(2, :) =  0._wp
  mu0(3, nlay/2:) = -0.1_wp

  ! ---------------------------------------------------------------------------
  ! Longwave, no scattering
  do k = 0, 15
    top_at_1  = btest(k, 0)
    nmus      = merge(3, 1, btest(k, 1))
    rescaling = btest(k, 2)
    broadband = btest(k, 3)
    allocate(Ds(ncol, ngpt, nmus), weights(nmus))
    call uniform(Ds, 1._wp, 2.5_wp)
    call uniform(weights, 0.1_wp, 0.5_wp)
    write(label, '(a,l1,a,i1,a,l1,a,l1)') "lw_noscat t1=", top_at_1, " mu=", nmus, " rs=", rescaling, " bb=", broadband
    call lw_solver_noscat(ncol, nlay, ngpt, logical(top_at_1, wl), nmus, Ds, weights, tau, &
                          lay_src, lev_src, sfc_emis, sfc_src, inc_flux, flux_up, flux_dn, &
                          logical(broadband, wl), bb_up, bb_dn, &
                          logical(.true., wl), sfc_srcJac, jac, &
                          logical(rescaling, wl), ssa, g)
    if(broadband) then
      call record(trim(label) // " up", bb_up)
      call record(trim(label) // " dn", bb_dn)
    else
      call record(trim(label) // " up", flux_up)
      call record(trim(label) // " dn", flux_dn)
    end if
    call record(trim(label) // " jac", jac)
    deallocate(Ds, weights)
  end do

  ! Longwave two-stream. Its source function (Toon et al. 1989) cancels terms of
  ! size (delta source)/tau for nearly transparent layers, so any two correct
  ! implementations differ by ~epsilon/tau there (1e-8 relative for tau = 1e-8,
  ! in rte-rrtmgp's CPU and GPU kernels alike). Compare where that is small.
  do k = 0, 1
    top_at_1 = btest(k, 0)
    write(label, '(a,l1)') "lw_2stream t1=", top_at_1
    call lw_solver_2stream(ncol, nlay, ngpt, logical(top_at_1, wl), tau + 1.e-3_wp, ssa, g, &
                           lay_src, lev_src, sfc_emis, sfc_src, inc_flux, flux_up, flux_dn)
    call record(trim(label) // " up", flux_up)
    call record(trim(label) // " dn", flux_dn)
  end do

  ! ---------------------------------------------------------------------------
  ! Shortwave
  block
    real(wp), dimension(ncol, nlay) :: mu0_pos
    mu0_pos = abs(mu0) + 0.05_wp
    do k = 0, 1
      top_at_1 = btest(k, 0)
      write(label, '(a,l1)') "sw_noscat t1=", top_at_1
      call sw_solver_noscat(ncol, nlay, ngpt, logical(top_at_1, wl), tau, mu0_pos, inc_flux, flux_dir)
      call record(trim(label) // " dir", flux_dir)
    end do
  end block

  do k = 0, 7
    top_at_1  = btest(k, 0)
    dif_bc    = btest(k, 1)
    broadband = btest(k, 2)
    write(label, '(a,l1,a,l1,a,l1)') "sw_2stream t1=", top_at_1, " bc=", dif_bc, " bb=", broadband
    call sw_solver_2stream(ncol, nlay, ngpt, logical(top_at_1, wl), tau, ssa, g, mu0, &
                           sfc_alb_dir, sfc_alb_dif, inc_flux, flux_up, flux_dn, flux_dir, &
                           logical(dif_bc, wl), inc_flux_dif, &
                           logical(broadband, wl), bb_up, bb_dn, bb_dir)
    if(broadband) then
      call record(trim(label) // " up",  bb_up)
      call record(trim(label) // " dn",  bb_dn)
      call record(trim(label) // " dir", bb_dir)
    else
      call record(trim(label) // " up",  flux_up)
      call record(trim(label) // " dn",  flux_dn)
      call record(trim(label) // " dir", flux_dir)
    end if
  end do

  ! ---------------------------------------------------------------------------
  ! Broadband reductions and array utilities
  call uniform(flux_up, 0._wp, 100._wp)
  call uniform(flux_dn, 0._wp, 100._wp)
  call sum_broadband(ncol, nlev, ngpt, flux_up, bb_up)
  call record("sum_broadband", bb_up)
  call net_broadband(ncol, nlev, ngpt, flux_dn, flux_up, bb_dn)
  call record("net_broadband_full", bb_dn)
  call net_broadband(ncol, nlev, bb_dn, bb_up, bb_dir)
  call record("net_broadband_precalc", bb_dir)
  call set_to_scalar(ncol, nlev, ngpt, flux_up, 3.25_wp)
  call record("set_to_scalar_3D", flux_up)
  call zero_array(ncol, nlev, bb_up)
  call record("zero_array_2D", bb_up)

  ! ---------------------------------------------------------------------------
  ! Optical properties
  call optical_props_tests()

  ! ---------------------------------------------------------------------------
  ! Gas optics utilities; non-default constants test the run-time values.
  call init_constants(gravity = 9.81_wp, mol_weight_dry_air = 0.0289_wp)
  block
    integer, parameter :: nnu = 11
    real(wp) :: nus(nnu), dnus(nnu), T(ncol, nlay), src2(ncol, nlay, nnu), src1(ncol, nnu)
    real(wp) :: vmr_h2o(ncol, nlay), plev(ncol, nlev), play(ncol, nlay), col_dry(ncol, nlay), tlev(ncol, nlev)
    call uniform(nus, 10._wp, 3000._wp)
    call uniform(dnus, 1._wp, 10._wp)
    call uniform(T, 180._wp, 320._wp)
    call compute_Planck_source(ncol, nlay, nnu, nus, dnus, T, src2)
    call record("Planck_source_2D", src2)
    call compute_Planck_source(ncol, nnu, nus, dnus, T(:,1), src1)
    call record("Planck_source_1D", src1)

    call uniform(vmr_h2o, 0._wp, 0.03_wp)
    do i = 1, nlev
      do j = 1, ncol
        plev(j, i) = 100000._wp * exp(-real(i-1, wp)/real(nlay, wp) * 4._wp) + real(j, wp)
      end do
    end do
    play = 0.5_wp * (plev(:, 1:nlay) + plev(:, 2:nlev))
    call get_layer_number(ncol, nlay, vmr_h2o, plev, col_dry)
    call record("get_layer_number", col_dry)
    call interp_tlev_from_tlay(ncol, nlay, T, play, plev, tlev)
    call record("interp_tlev_from_tlay", tlev)
  end block

  ! Cloud optics look-up tables
  block
    integer, parameter :: nsteps = 9
    logical(wl) :: mask(ncol, nlay)
    real(wp)    :: lwp(ncol, nlay), re(ncol, nlay), rnd(ncol, nlay)
    real(wp)    :: tau_t(nsteps, ngpt), ssa_t(nsteps, ngpt), asy_t(nsteps, ngpt)
    real(wp), dimension(ncol, nlay, ngpt) :: ctau, ctaussa, ctaussag
    call uniform(rnd, 0._wp, 1._wp)
    mask = rnd > 0.4_wp
    call uniform(lwp, 0._wp, 200._wp)
    call uniform(re, 2.5_wp, 21._wp)
    call uniform(tau_t, 0._wp, 0.2_wp)
    call uniform(ssa_t, 0.5_wp, 1._wp)
    call uniform(asy_t, 0.6_wp, 0.9_wp)
    ! The reference kernel expects its arrays on the device (default(present));
    ! for the CUDA kernels this exercises the already-present path.
    !$acc data copyin(mask, lwp, re, tau_t, ssa_t, asy_t) copyout(ctau, ctaussa, ctaussag)
    call compute_cld_from_table(ncol, nlay, ngpt, mask, lwp, re, nsteps, 2.5_wp, 2._wp, &
                                tau_t, ssa_t, asy_t, ctau, ctaussa, ctaussag)
    !$acc end data
    call record("cld_from_table tau",     ctau)
    call record("cld_from_table taussa",  ctaussa)
    call record("cld_from_table taussag", ctaussag)
  end block

  call finish()

contains
  ! ---------------------------------------------------------------------------
  subroutine optical_props_tests()
    real(wp), dimension(ncol, nlay, ngpt) :: t2, s2, g2
    real(wp), dimension(ncol, nlay, nbnd) :: tb, sb, gb
    real(wp), dimension(nmom2, ncol, nlay, ngpt) :: p2
    real(wp), dimension(nmom2, ncol, nlay, nbnd) :: pb
    real(wp), dimension(5, nlay, ngpt)           :: sub3
    real(wp), dimension(nmom1, 5, nlay, ngpt)    :: sub4

    call uniform(t2, 0._wp, 2._wp); call uniform(s2, 0._wp, 1._wp); call uniform(g2, 0._wp, 0.9_wp)
    call uniform(tb, 0._wp, 2._wp); call uniform(sb, 0._wp, 1._wp); call uniform(gb, 0._wp, 0.9_wp)
    call uniform(p2, 0._wp, 0.5_wp); call uniform(pb, 0._wp, 0.5_wp)

    call reset(); call delta_scale_2str_k(ncol, nlay, ngpt, t1, s1, g1)
    call record3("delta_scale_2str_k")
    call reset(); call delta_scale_2str_f_k(ncol, nlay, ngpt, t1, s1, g1, f)
    call record3("delta_scale_2str_f_k")

    call reset(); call increment_1scalar_by_1scalar(ncol, nlay, ngpt, t1, t2)
    call record("increment_1scalar_by_1scalar", t1)
    call reset(); call increment_1scalar_by_2stream(ncol, nlay, ngpt, t1, t2, s2)
    call record("increment_1scalar_by_2stream", t1)
    call reset(); call increment_1scalar_by_nstream(ncol, nlay, ngpt, t1, t2, s2)
    call record("increment_1scalar_by_nstream", t1)
    call reset(); call increment_2stream_by_1scalar(ncol, nlay, ngpt, t1, s1, t2)
    call record3("increment_2stream_by_1scalar")
    call reset(); call increment_2stream_by_2stream(ncol, nlay, ngpt, t1, s1, g1, t2, s2, g2)
    call record3("increment_2stream_by_2stream")
    call reset(); call increment_2stream_by_nstream(ncol, nlay, ngpt, nmom2, t1, s1, g1, t2, s2, p2)
    call record3("increment_2stream_by_nstream")
    call reset(); call increment_nstream_by_1scalar(ncol, nlay, ngpt, t1, s1, t2)
    call record3("increment_nstream_by_1scalar")
    call reset(); call increment_nstream_by_2stream(ncol, nlay, ngpt, nmom1, t1, s1, p1, t2, s2, g2)
    call record3("increment_nstream_by_2stream"); call record("increment_nstream_by_2stream p", p1)
    call reset(); call increment_nstream_by_nstream(ncol, nlay, ngpt, nmom1, nmom2, t1, s1, p1, t2, s2, p2)
    call record3("increment_nstream_by_nstream"); call record("increment_nstream_by_nstream p", p1)

    call reset(); call inc_1scalar_by_1scalar_bybnd(ncol, nlay, ngpt, t1, tb, nbnd, gpt_lims)
    call record("inc_1scalar_by_1scalar_bybnd", t1)
    call reset(); call inc_1scalar_by_2stream_bybnd(ncol, nlay, ngpt, t1, tb, sb, nbnd, gpt_lims)
    call record("inc_1scalar_by_2stream_bybnd", t1)
    call reset(); call inc_1scalar_by_nstream_bybnd(ncol, nlay, ngpt, t1, tb, sb, nbnd, gpt_lims)
    call record("inc_1scalar_by_nstream_bybnd", t1)
    call reset(); call inc_2stream_by_1scalar_bybnd(ncol, nlay, ngpt, t1, s1, tb, nbnd, gpt_lims)
    call record3("inc_2stream_by_1scalar_bybnd")
    call reset(); call inc_2stream_by_2stream_bybnd(ncol, nlay, ngpt, t1, s1, g1, tb, sb, gb, nbnd, gpt_lims)
    call record3("inc_2stream_by_2stream_bybnd")
    call reset(); call inc_2stream_by_nstream_bybnd(ncol, nlay, ngpt, nmom2, t1, s1, g1, tb, sb, pb, nbnd, gpt_lims)
    call record3("inc_2stream_by_nstream_bybnd")
    call reset(); call inc_nstream_by_1scalar_bybnd(ncol, nlay, ngpt, t1, s1, tb, nbnd, gpt_lims)
    call record3("inc_nstream_by_1scalar_bybnd")
    call reset(); call inc_nstream_by_2stream_bybnd(ncol, nlay, ngpt, nmom1, t1, s1, p1, tb, sb, gb, nbnd, gpt_lims)
    call record3("inc_nstream_by_2stream_bybnd"); call record("inc_nstream_by_2stream_bybnd p", p1)
    call reset(); call inc_nstream_by_nstream_bybnd(ncol, nlay, ngpt, nmom1, nmom2, t1, s1, p1, tb, sb, pb, nbnd, gpt_lims)
    call record3("inc_nstream_by_nstream_bybnd"); call record("inc_nstream_by_nstream_bybnd p", p1)

    call reset()
    call extract_subset_dim1_3d(ncol, nlay, ngpt, t1, 9, 13, sub3)
    call record("extract_subset_dim1_3d", sub3)
    call extract_subset_dim2_4d(nmom1, ncol, nlay, ngpt, p1, 9, 13, sub4)
    call record("extract_subset_dim2_4d", sub4)
    call extract_subset_absorption_tau(ncol, nlay, ngpt, t1, s1, 9, 13, sub3)
    call record("extract_subset_absorption_tau", sub3)
  end subroutine optical_props_tests
  ! ---------------------------------------------------------------------------
  subroutine reset()
    t1 = tau; s1 = ssa; g1 = g
    call uniform(p1, 0._wp, 0.5_wp)
  end subroutine reset

  subroutine record3(name)
    character(len=*), intent(in) :: name
    call record(name // " tau", t1)
    call record(name // " ssa", s1)
    call record(name // " g",   g1)
  end subroutine record3
end program kernel_test
