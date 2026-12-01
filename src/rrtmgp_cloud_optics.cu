// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Cloud optics: implements rrtmgp/kernels/api/mo_cloud_optics_rrtmgp_kernels.F90
//   rrtmgp_compute_cld_from_table
#include "rte_rrtmgp_cuda.h"

namespace
{
    using rrc::sz;

    __global__ void cld_from_table_kernel(
            const int ncol, const int nlay, const int ngpt, const int nsteps,
            const Bool* __restrict__ mask,
            const Float* __restrict__ lwp, const Float* __restrict__ re,
            const Float step_size, const Float offset,
            const Float* __restrict__ tau_table, const Float* __restrict__ ssa_table,
            const Float* __restrict__ asy_table,
            Float* __restrict__ tau, Float* __restrict__ taussa, Float* __restrict__ taussag)
    {
        const int ncell = ncol*nlay;
        RRC_FOR_2D(icell, ncell, igpt, ngpt)
        {
            const std::size_t i = icell + std::size_t(ncell)*igpt;

            if (is_true(mask[icell]))
            {
                const Float pos = (re[icell] - offset) / step_size;
                // Fortran: index = min(floor(pos)+1, nsteps-1) (1-based)
                const int index = min(int(floor(pos)), nsteps-2);
                const Float fint = pos - Float(index);
                const std::size_t k = index + std::size_t(igpt)*nsteps;

                const Float t  = lwp[icell] *
                                 (tau_table[k] + fint*(tau_table[k+1] - tau_table[k]));
                const Float ts = t *
                                 (ssa_table[k] + fint*(ssa_table[k+1] - ssa_table[k]));
                taussag[i] = ts *
                             (asy_table[k] + fint*(asy_table[k+1] - asy_table[k]));
                taussa[i] = ts;
                tau[i]    = t;
            }
            else
            {
                tau[i]     = Float(0);
                taussa[i]  = Float(0);
                taussag[i] = Float(0);
            }
        }
    }
}

extern "C"
{
    void rrtmgp_compute_cld_from_table(
            const int& ncol, const int& nlay, const int& ngpt,
            const Bool* mask, const Float* lwp, const Float* re,
            const int& nsteps, const Float& step_size, const Float& offset,
            const Float* tau_table, const Float* ssa_table, const Float* asy_table,
            Float* tau, Float* taussa, Float* taussag)
    {
        const std::size_t ncell = sz(ncol)*sz(nlay);
        const std::size_t n = ncell*sz(ngpt);
        if (n == 0)
            return;
        const std::size_t ntab = sz(nsteps)*sz(ngpt);
        auto mask_d = rrc::in(mask, ncell);
        auto lwp_d  = rrc::in(lwp,  ncell);
        auto re_d   = rrc::in(re,   ncell);
        auto tt_d   = rrc::in(tau_table, ntab);
        auto st_d   = rrc::in(ssa_table, ntab);
        auto at_d   = rrc::in(asy_table, ntab);
        auto tau_d  = rrc::out(tau,     n);
        auto ts_d   = rrc::out(taussa,  n);
        auto tsg_d  = rrc::out(taussag, n);
        cld_from_table_kernel<<<RRC_LAUNCH_2D(ncol*nlay, ngpt), 0, rrc::stream()>>>(
                ncol, nlay, ngpt, nsteps, mask_d, lwp_d, re_d, step_size, offset,
                tt_d, st_d, at_d, tau_d, ts_d, tsg_d);
        RRC_CHECK_LAUNCH();
    }
}
