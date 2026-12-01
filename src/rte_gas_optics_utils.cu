// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Gas optics utilities: implements rte/kernels/api/mo_gas_optics_utils.F90
//   rte_compute_Planck_source_1D, rte_compute_Planck_source_2D
// and the CUDA side of get_layer_number and interp_tlev_from_tlay. Those two
// have no C binding in the API (they are called as plain Fortran externals) and
// depend on run-time constants in mo_gas_optics_constants, so a thin Fortran
// shim (rte_gas_optics_utils_shim.F90) forwards them here.
#include "rte_rrtmgp_cuda.h"

namespace
{
    using rrc::sz;

    // mo_gas_optics_constants
    constexpr Float boltzmann_k = Float(1.380649e-23);
    constexpr Float planck_h    = Float(6.626075540e-34);
    constexpr Float lightspeed  = Float(2.99792458e8);
    constexpr Float m_h2o       = Float(0.018016);
    constexpr Float avogad      = Float(6.02214076e23);

    // Planck function at wavenumber nu [cm-1]; same operation order as B_nu.
    __device__ __forceinline__ Float B_nu(const Float T, const Float nu)
    {
        const Float nu_m = nu*Float(100);
        return Float(100)*Float(2)*planck_h*(nu_m*nu_m*nu_m)*(lightspeed*lightspeed) /
               (exp((planck_h*lightspeed*nu_m) / (boltzmann_k*T)) - Float(1));
    }

    // source(icol, inu) for a flattened (ncol*nlay) temperature field.
    __global__ void planck_source_kernel(
            const int ncell, const int nnu,
            const Float* __restrict__ nus, const Float* __restrict__ dnus,
            const Float* __restrict__ T, Float* __restrict__ source)
    {
        RRC_FOR_2D(icell, ncell, inu, nnu)
            source[icell + std::size_t(ncell)*inu] = B_nu(T[icell], nus[inu])*dnus[inu];
    }

    void planck_source(const std::size_t ncell, const int nnu,
                       const Float* nus, const Float* dnus, const Float* T, Float* source)
    {
        const std::size_t n = ncell*sz(nnu);
        if (n == 0)
            return;
        auto nus_d  = rrc::in(nus,  sz(nnu));
        auto dnus_d = rrc::in(dnus, sz(nnu));
        auto T_d    = rrc::in(T,    ncell);
        auto src_d  = rrc::out(source, n);
        planck_source_kernel<<<RRC_LAUNCH_2D(int(ncell), nnu), 0, rrc::stream()>>>(
                int(ncell), nnu, nus_d, dnus_d, T_d, src_d);
        RRC_CHECK_LAUNCH();
    }

    __global__ void layer_number_kernel(
            const int ncol, const int nlay,
            const Float* __restrict__ vmr_h2o, const Float* __restrict__ plev,
            const Float m_dry, const Float grav, Float* __restrict__ col_dry)
    {
        const std::size_t n = std::size_t(ncol)*nlay;
        RRC_FOR_EACH(i, n)
        {
            const Float delta_plev = fabs(plev[i] - plev[i + ncol]);
            const Float fact = Float(1) / (Float(1) + vmr_h2o[i]);
            const Float m_air = (m_dry + m_h2o*vmr_h2o[i])*fact;
            col_dry[i] = delta_plev/grav*avogad*fact/m_air;
        }
    }

    __global__ void interp_tlev_kernel(
            const int ncol, const int nlay,
            const Float* __restrict__ tlay, const Float* __restrict__ play,
            const Float* __restrict__ plev, Float* __restrict__ tlev)
    {
        // Thread per (icol, ilev), ilev in 0..nlay.
        RRC_FOR_2D(icol, ncol, ilev, nlay+1)
        {
            const std::size_t i = icol + std::size_t(ncol)*ilev;
            auto L = [=](const int ilay) { return icol + std::size_t(ilay)*ncol; };

            if (ilev == 0)
                tlev[i] = tlay[L(0)] + (plev[L(0)] - play[L(0)])*(tlay[L(1)] - tlay[L(0)])
                                                             / (play[L(1)] - play[L(0)]);
            else if (ilev == nlay)
                tlev[i] = tlay[L(nlay-1)] + (plev[L(nlay)] - play[L(nlay-1)])*(tlay[L(nlay-1)] - tlay[L(nlay-2)])
                                                                           / (play[L(nlay-1)] - play[L(nlay-2)]);
            else
                tlev[i] = (play[L(ilev-1)]*tlay[L(ilev-1)]*(plev[L(ilev)] - play[L(ilev)])
                         + play[L(ilev  )]*tlay[L(ilev  )]*(play[L(ilev-1)] - plev[L(ilev)])) /
                          (plev[L(ilev)]*(play[L(ilev-1)] - play[L(ilev)]));
        }
    }
}

extern "C"
{
    void rte_compute_Planck_source_2D(
            const int& ncol, const int& nlay, const int& nnu,
            const Float* nus, const Float* dnus, const Float* T, Float* source)
    {
        planck_source(sz(ncol)*sz(nlay), nnu, nus, dnus, T, source);
    }

    void rte_compute_Planck_source_1D(
            const int& ncol, const int& nnu,
            const Float* nus, const Float* dnus, const Float* T, Float* source)
    {
        planck_source(sz(ncol), nnu, nus, dnus, T, source);
    }

    // Called from the Fortran shim with the run-time values of m_dry and grav.
    void rte_rrtmgp_cuda_get_layer_number(
            const int& ncol, const int& nlay,
            const Float* vmr_h2o, const Float* plev, Float* col_dry,
            const Float& m_dry, const Float& grav)
    {
        const std::size_t n = sz(ncol)*sz(nlay);
        if (n == 0)
            return;
        auto vmr_d  = rrc::in(vmr_h2o, n);
        auto plev_d = rrc::in(plev, sz(ncol)*sz(nlay+1));
        auto col_d  = rrc::out(col_dry, n);
        layer_number_kernel<<<rrc::grid_1d(n), rrc::block_1d, 0, rrc::stream()>>>(
                ncol, nlay, vmr_d, plev_d, m_dry, grav, col_d);
        RRC_CHECK_LAUNCH();
    }

    void rte_rrtmgp_cuda_interp_tlev_from_tlay(
            const int& ncol, const int& nlay,
            const Float* tlay, const Float* play, const Float* plev, Float* tlev)
    {
        if (ncol < 1 || nlay < 2)
            return;
        const std::size_t n = sz(ncol)*sz(nlay);
        auto tlay_d = rrc::in(tlay, n);
        auto play_d = rrc::in(play, n);
        auto plev_d = rrc::in(plev, sz(ncol)*sz(nlay+1));
        auto tlev_d = rrc::out(tlev, sz(ncol)*sz(nlay+1));
        interp_tlev_kernel<<<RRC_LAUNCH_2D(ncol, nlay+1), 0, rrc::stream()>>>(
                ncol, nlay, tlay_d, play_d, plev_d, tlev_d);
        RRC_CHECK_LAUNCH();
    }
}
