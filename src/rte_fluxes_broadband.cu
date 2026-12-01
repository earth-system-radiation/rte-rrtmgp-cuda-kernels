// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Spectral reductions: implements rte/kernels/api/mo_fluxes_broadband_kernels.F90
//   rte_sum_broadband, rte_net_broadband_full, rte_net_broadband_precalc
//
// The sums over g-points run sequentially per (column, level), in the same order
// as the Fortran reference, with compensated summation; results are
// deterministic.
#include "rte_rrtmgp_cuda.h"

namespace
{
    __global__ void sum_broadband_kernel(
            const int ncol, const int nlev, const int ngpt,
            const Float* __restrict__ spectral_flux, Float* __restrict__ broadband_flux)
    {
        const std::size_t n = std::size_t(ncol)*nlev;
        RRC_FOR_EACH(i, n)
        {
            rrc::Kahan_sum sum;
            for (int igpt=0; igpt<ngpt; ++igpt)
                sum += spectral_flux[i + igpt*n];
            broadband_flux[i] = sum.value();
        }
    }

    __global__ void net_broadband_full_kernel(
            const int ncol, const int nlev, const int ngpt,
            const Float* __restrict__ flux_dn, const Float* __restrict__ flux_up,
            Float* __restrict__ flux_net)
    {
        const std::size_t n = std::size_t(ncol)*nlev;
        RRC_FOR_EACH(i, n)
        {
            rrc::Kahan_sum sum(flux_dn[i] - flux_up[i]);
            for (int igpt=1; igpt<ngpt; ++igpt)
                sum += flux_dn[i + igpt*n] - flux_up[i + igpt*n];
            flux_net[i] = sum.value();
        }
    }

    __global__ void net_broadband_precalc_kernel(
            const std::size_t n,
            const Float* __restrict__ flux_dn, const Float* __restrict__ flux_up,
            Float* __restrict__ flux_net)
    {
        RRC_FOR_EACH(i, n)
            flux_net[i] = flux_dn[i] - flux_up[i];
    }

    using rrc::sz;
}

extern "C"
{
    void rte_sum_broadband(
            const int& ncol, const int& nlev, const int& ngpt,
            const Float* spectral_flux, Float* broadband_flux)
    {
        const std::size_t n = sz(ncol)*sz(nlev);
        if (n == 0)
            return;
        auto sf = rrc::in(spectral_flux, n*sz(ngpt));
        auto bb = rrc::out(broadband_flux, n);
        sum_broadband_kernel<<<rrc::grid_1d(n), rrc::block_1d, 0, rrc::stream()>>>(
                ncol, nlev, ngpt, sf, bb);
        RRC_CHECK_LAUNCH();
    }

    void rte_net_broadband_full(
            const int& ncol, const int& nlev, const int& ngpt,
            const Float* spectral_flux_dn, const Float* spectral_flux_up,
            Float* broadband_flux_net)
    {
        const std::size_t n = sz(ncol)*sz(nlev);
        if (n == 0 || ngpt < 1)
            return;
        auto dn  = rrc::in(spectral_flux_dn, n*sz(ngpt));
        auto up  = rrc::in(spectral_flux_up, n*sz(ngpt));
        auto net = rrc::out(broadband_flux_net, n);
        net_broadband_full_kernel<<<rrc::grid_1d(n), rrc::block_1d, 0, rrc::stream()>>>(
                ncol, nlev, ngpt, dn, up, net);
        RRC_CHECK_LAUNCH();
    }

    void rte_net_broadband_precalc(
            const int& ncol, const int& nlev,
            const Float* flux_dn, const Float* flux_up,
            Float* broadband_flux_net)
    {
        const std::size_t n = sz(ncol)*sz(nlev);
        if (n == 0)
            return;
        auto dn  = rrc::in(flux_dn, n);
        auto up  = rrc::in(flux_up, n);
        auto net = rrc::out(broadband_flux_net, n);
        net_broadband_precalc_kernel<<<rrc::grid_1d(n), rrc::block_1d, 0, rrc::stream()>>>(
                n, dn, up, net);
        RRC_CHECK_LAUNCH();
    }
}
