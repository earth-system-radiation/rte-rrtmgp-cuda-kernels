// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Optical properties: implements rte/kernels/api/mo_optical_props_kernels.F90
//   - delta scaling of two-stream properties
//   - incrementing one set of properties by another (same spectral resolution,
//     and by-band onto g-points)
//   - extracting column subsets
//
// All kernels are element-wise over (col, lay, gpt) with the column index
// fastest, so memory access is fully coalesced.
#include "rte_rrtmgp_cuda.h"

namespace
{
    using rrc::sz;

    // eps = 3.0_wp*tiny(1.0_wp) in the Fortran reference.
    constexpr Float eps = Float(3)*rrc::tiny;

    // Element-wise loop over (cell, g-point), cell = column + ncol*layer (or any
    // other flattening of the leading dimensions). f(i, icell, igpt) with i the
    // flat index icell + ncell*igpt.
    template<typename F> __global__
    void for_each_kernel(const int ncell, const int ngpt, F f)
    {
        RRC_FOR_2D(icell, ncell, igpt, ngpt)
            f(icell + std::size_t(ncell)*igpt, icell, igpt);
    }

    template<typename F>
    void for_each(const int ncell, const int ngpt, F f)
    {
        if (ncell < 1 || ngpt < 1)
            return;
        for_each_kernel<<<RRC_LAUNCH_2D(ncell, ngpt), 0, rrc::stream()>>>(ncell, ngpt, f);
        RRC_CHECK_LAUNCH();
    }

    // Band index (0-based) of the 0-based g-point igpt, or -1 if no band claims it.
    // gpt_lims is the Fortran (2,nbnd) array of 1-based start and end g-points.
    __device__ __forceinline__ int band_of_gpt(const int igpt, const int nbnd, const int* __restrict__ gpt_lims)
    {
        for (int ibnd=0; ibnd<nbnd; ++ibnd)
            if (igpt+1 >= gpt_lims[2*ibnd] && igpt+1 <= gpt_lims[2*ibnd+1])
                return ibnd;
        return -1;
    }

    // Common pieces of the increment formulas. All use the *old* values of tau1
    // and ssa1 on the right-hand side, as the Fortran does.
    struct Two_stream_sum
    {
        Float tau12, tauscat12;
        __device__ Two_stream_sum(const Float tau1, const Float ssa1, const Float tau2, const Float ssa2) :
            tau12(tau1 + tau2), tauscat12(tau1*ssa1 + tau2*ssa2) {}
    };
}

extern "C"
{
    // ---------------------------------------------------------------------
    // Delta scaling
    // ---------------------------------------------------------------------
    void rte_delta_scale_2str_f_k(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau, Float* ssa, Float* g, const Float* f)
    {
        const std::size_t n = sz(ncol)*sz(nlay)*sz(ngpt);
        auto tau_d = rrc::inout(tau, n);
        auto ssa_d = rrc::inout(ssa, n);
        auto g_d   = rrc::inout(g,   n);
        auto f_d   = rrc::in(f, n);
        Float* t = tau_d; Float* s = ssa_d; Float* gg = g_d; const Float* ff = f_d;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const Float wf = s[i]*ff[i];
            t[i]  = (Float(1) - wf)*t[i];
            s[i]  = (s[i] - wf) / fmax(eps, Float(1) - wf);
            gg[i] = (gg[i] - ff[i]) / fmax(eps, Float(1) - ff[i]);
        });
    }

    void rte_delta_scale_2str_k(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau, Float* ssa, Float* g)
    {
        const std::size_t n = sz(ncol)*sz(nlay)*sz(ngpt);
        auto tau_d = rrc::inout(tau, n);
        auto ssa_d = rrc::inout(ssa, n);
        auto g_d   = rrc::inout(g,   n);
        Float* t = tau_d; Float* s = ssa_d; Float* gg = g_d;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const Float f  = gg[i]*gg[i];
            const Float wf = s[i]*f;
            t[i]  = (Float(1) - wf)*t[i];
            s[i]  = (s[i] - wf) / fmax(eps, Float(1) - wf);
            gg[i] = (gg[i] - f) / fmax(eps, Float(1) - f);
        });
    }

    // ---------------------------------------------------------------------
    // Increments at the same spectral resolution
    // ---------------------------------------------------------------------
    void rte_increment_1scalar_by_1scalar(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, const Float* tau2)
    {
        const std::size_t n = sz(ncol)*sz(nlay)*sz(ngpt);
        auto t1d = rrc::inout(tau1, n);
        auto t2d = rrc::in(tau2, n);
        Float* t1 = t1d; const Float* t2 = t2d;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt) { t1[i] += t2[i]; });
    }

    // _by_2stream and _by_nstream are identical for a scalar target.
    static void increment_1scalar_by_xstream(
            const int ncol, const int nlay, const int ngpt,
            Float* tau1, const Float* tau2, const Float* ssa2)
    {
        const std::size_t n = sz(ncol)*sz(nlay)*sz(ngpt);
        auto t1d = rrc::inout(tau1, n);
        auto t2d = rrc::in(tau2, n);
        auto s2d = rrc::in(ssa2, n);
        Float* t1 = t1d; const Float* t2 = t2d; const Float* s2 = s2d;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt) { t1[i] += t2[i]*(Float(1) - s2[i]); });
    }

    void rte_increment_1scalar_by_2stream(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, const Float* tau2, const Float* ssa2)
    { increment_1scalar_by_xstream(ncol, nlay, ngpt, tau1, tau2, ssa2); }

    void rte_increment_1scalar_by_nstream(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, const Float* tau2, const Float* ssa2)
    { increment_1scalar_by_xstream(ncol, nlay, ngpt, tau1, tau2, ssa2); }

    // 2stream_by_1scalar and nstream_by_1scalar are identical.
    static void increment_xstream_by_1scalar(
            const int ncol, const int nlay, const int ngpt,
            Float* tau1, Float* ssa1, const Float* tau2)
    {
        const std::size_t n = sz(ncol)*sz(nlay)*sz(ngpt);
        auto t1d = rrc::inout(tau1, n);
        auto s1d = rrc::inout(ssa1, n);
        auto t2d = rrc::in(tau2, n);
        Float* t1 = t1d; Float* s1 = s1d; const Float* t2 = t2d;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const Float tau12 = t1[i] + t2[i];
            s1[i] = t1[i]*s1[i] / fmax(eps, tau12);
            t1[i] = tau12;
        });
    }

    void rte_increment_2stream_by_1scalar(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, Float* ssa1, const Float* tau2)
    { increment_xstream_by_1scalar(ncol, nlay, ngpt, tau1, ssa1, tau2); }

    void rte_increment_nstream_by_1scalar(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, Float* ssa1, const Float* tau2)
    { increment_xstream_by_1scalar(ncol, nlay, ngpt, tau1, ssa1, tau2); }

    // g2 is either the asymmetry parameter (2stream) or the first phase function
    // moment of an nstream set (stride nmom2).
    static void increment_2stream_by_xstream(
            const int ncol, const int nlay, const int ngpt,
            Float* tau1, Float* ssa1, Float* g1,
            const Float* tau2, const Float* ssa2, const Float* g2, const int nmom2)
    {
        const std::size_t n = sz(ncol)*sz(nlay)*sz(ngpt);
        auto t1d = rrc::inout(tau1, n);
        auto s1d = rrc::inout(ssa1, n);
        auto g1d = rrc::inout(g1,   n);
        auto t2d = rrc::in(tau2, n);
        auto s2d = rrc::in(ssa2, n);
        auto g2d = rrc::in(g2, n*sz(nmom2));
        Float* t1 = t1d; Float* s1 = s1d; Float* gg1 = g1d;
        const Float* t2 = t2d; const Float* s2 = s2d; const Float* gg2 = g2d;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const Two_stream_sum ts(t1[i], s1[i], t2[i], s2[i]);
            gg1[i] = (t1[i]*s1[i]*gg1[i] + t2[i]*s2[i]*gg2[i*nmom2]) / fmax(eps, ts.tauscat12);
            s1[i]  = ts.tauscat12 / fmax(eps, ts.tau12);
            t1[i]  = ts.tau12;
        });
    }

    void rte_increment_2stream_by_2stream(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, Float* ssa1, Float* g1,
            const Float* tau2, const Float* ssa2, const Float* g2)
    { increment_2stream_by_xstream(ncol, nlay, ngpt, tau1, ssa1, g1, tau2, ssa2, g2, 1); }

    void rte_increment_2stream_by_nstream(
            const int& ncol, const int& nlay, const int& ngpt, const int& nmom2,
            Float* tau1, Float* ssa1, Float* g1,
            const Float* tau2, const Float* ssa2, const Float* p2)
    { increment_2stream_by_xstream(ncol, nlay, ngpt, tau1, ssa1, g1, tau2, ssa2, p2, nmom2); }

    void rte_increment_nstream_by_2stream(
            const int& ncol, const int& nlay, const int& ngpt, const int& nmom1,
            Float* tau1, Float* ssa1, Float* p1,
            const Float* tau2, const Float* ssa2, const Float* g2)
    {
        const std::size_t n = sz(ncol)*sz(nlay)*sz(ngpt);
        const int nm = nmom1;
        auto t1d = rrc::inout(tau1, n);
        auto s1d = rrc::inout(ssa1, n);
        auto p1d = rrc::inout(p1, n*sz(nmom1));
        auto t2d = rrc::in(tau2, n);
        auto s2d = rrc::in(ssa2, n);
        auto g2d = rrc::in(g2,   n);
        Float* t1 = t1d; Float* s1 = s1d; Float* pp1 = p1d;
        const Float* t2 = t2d; const Float* s2 = s2d; const Float* gg2 = g2d;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const Two_stream_sum ts(t1[i], s1[i], t2[i], s2[i]);
            const Float w1 = t1[i]*s1[i];
            const Float w2 = t2[i]*s2[i];
            const Float denom = fmax(eps, ts.tauscat12);
            Float mom = gg2[i]; // g**imom, Henyey-Greenstein moments
            for (int imom=0; imom<nm; ++imom)
            {
                pp1[imom + i*nm] = (w1*pp1[imom + i*nm] + w2*mom) / denom;
                mom *= gg2[i];
            }
            s1[i] = ts.tauscat12 / fmax(eps, ts.tau12);
            t1[i] = ts.tau12;
        });
    }

    void rte_increment_nstream_by_nstream(
            const int& ncol, const int& nlay, const int& ngpt, const int& nmom1, const int& nmom2,
            Float* tau1, Float* ssa1, Float* p1,
            const Float* tau2, const Float* ssa2, const Float* p2)
    {
        const std::size_t n = sz(ncol)*sz(nlay)*sz(ngpt);
        const int nm1 = nmom1, nm2 = nmom2;
        const int mom_lim = nmom1 < nmom2 ? nmom1 : nmom2;
        auto t1d = rrc::inout(tau1, n);
        auto s1d = rrc::inout(ssa1, n);
        auto p1d = rrc::inout(p1, n*sz(nmom1));
        auto t2d = rrc::in(tau2, n);
        auto s2d = rrc::in(ssa2, n);
        auto p2d = rrc::in(p2, n*sz(nmom2));
        Float* t1 = t1d; Float* s1 = s1d; Float* pp1 = p1d;
        const Float* t2 = t2d; const Float* s2 = s2d; const Float* pp2 = p2d;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const Two_stream_sum ts(t1[i], s1[i], t2[i], s2[i]);
            const Float w1 = t1[i]*s1[i];
            const Float w2 = t2[i]*s2[i];
            const Float denom = fmax(eps, ts.tauscat12);
            for (int imom=0; imom<mom_lim; ++imom)
                pp1[imom + i*nm1] = (w1*pp1[imom + i*nm1] + w2*pp2[imom + i*nm2]) / denom;
            s1[i] = ts.tauscat12 / fmax(eps, ts.tau12);
            t1[i] = ts.tau12;
        });
    }

    // ---------------------------------------------------------------------
    // Increments of g-point properties by band properties
    // ---------------------------------------------------------------------
    static void inc_1scalar_by_xstream_bybnd(
            const int ncol, const int nlay, const int ngpt,
            Float* tau1, const Float* tau2, const Float* ssa2,
            const int nbnd, const int* gpt_lims)
    {
        const std::size_t nlev = sz(ncol)*sz(nlay);
        const std::size_t n = nlev*sz(ngpt);
        auto t1d = rrc::inout(tau1, n);
        auto t2d = rrc::in(tau2, nlev*sz(nbnd));
        auto s2d = rrc::in(ssa2, nlev*sz(nbnd), ssa2 != nullptr);
        auto lim = rrc::in(gpt_lims, 2*sz(nbnd));
        Float* t1 = t1d; const Float* t2 = t2d; const Float* s2 = s2d; const int* lims = lim;
        const int nb = nbnd;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const int ibnd = band_of_gpt(igpt, nb, lims);
            if (ibnd < 0) return;
            const std::size_t j = icell + ibnd*nlev;
            t1[i] += s2 ? t2[j]*(Float(1) - s2[j]) : t2[j];
        });
    }

    void rte_inc_1scalar_by_1scalar_bybnd(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, const Float* tau2,
            const int& nbnd, const int* gpt_lims)
    { inc_1scalar_by_xstream_bybnd(ncol, nlay, ngpt, tau1, tau2, nullptr, nbnd, gpt_lims); }

    void rte_inc_1scalar_by_2stream_bybnd(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, const Float* tau2, const Float* ssa2,
            const int& nbnd, const int* gpt_lims)
    { inc_1scalar_by_xstream_bybnd(ncol, nlay, ngpt, tau1, tau2, ssa2, nbnd, gpt_lims); }

    void rte_inc_1scalar_by_nstream_bybnd(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, const Float* tau2, const Float* ssa2,
            const int& nbnd, const int* gpt_lims)
    { inc_1scalar_by_xstream_bybnd(ncol, nlay, ngpt, tau1, tau2, ssa2, nbnd, gpt_lims); }

    static void inc_xstream_by_1scalar_bybnd(
            const int ncol, const int nlay, const int ngpt,
            Float* tau1, Float* ssa1, const Float* tau2,
            const int nbnd, const int* gpt_lims)
    {
        const std::size_t nlev = sz(ncol)*sz(nlay);
        const std::size_t n = nlev*sz(ngpt);
        auto t1d = rrc::inout(tau1, n);
        auto s1d = rrc::inout(ssa1, n);
        auto t2d = rrc::in(tau2, nlev*sz(nbnd));
        auto lim = rrc::in(gpt_lims, 2*sz(nbnd));
        Float* t1 = t1d; Float* s1 = s1d; const Float* t2 = t2d; const int* lims = lim;
        const int nb = nbnd;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const int ibnd = band_of_gpt(igpt, nb, lims);
            if (ibnd < 0) return;
            const std::size_t j = icell + ibnd*nlev;
            const Float tau12 = t1[i] + t2[j];
            s1[i] = t1[i]*s1[i] / fmax(eps, tau12);
            t1[i] = tau12;
        });
    }

    void rte_inc_2stream_by_1scalar_bybnd(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, Float* ssa1, const Float* tau2,
            const int& nbnd, const int* gpt_lims)
    { inc_xstream_by_1scalar_bybnd(ncol, nlay, ngpt, tau1, ssa1, tau2, nbnd, gpt_lims); }

    void rte_inc_nstream_by_1scalar_bybnd(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, Float* ssa1, const Float* tau2,
            const int& nbnd, const int* gpt_lims)
    { inc_xstream_by_1scalar_bybnd(ncol, nlay, ngpt, tau1, ssa1, tau2, nbnd, gpt_lims); }

    static void inc_2stream_by_xstream_bybnd(
            const int ncol, const int nlay, const int ngpt,
            Float* tau1, Float* ssa1, Float* g1,
            const Float* tau2, const Float* ssa2, const Float* g2, const int nmom2,
            const int nbnd, const int* gpt_lims)
    {
        const std::size_t nlev = sz(ncol)*sz(nlay);
        const std::size_t n = nlev*sz(ngpt);
        auto t1d = rrc::inout(tau1, n);
        auto s1d = rrc::inout(ssa1, n);
        auto g1d = rrc::inout(g1,   n);
        auto t2d = rrc::in(tau2, nlev*sz(nbnd));
        auto s2d = rrc::in(ssa2, nlev*sz(nbnd));
        auto g2d = rrc::in(g2,   nlev*sz(nbnd)*sz(nmom2));
        auto lim = rrc::in(gpt_lims, 2*sz(nbnd));
        Float* t1 = t1d; Float* s1 = s1d; Float* gg1 = g1d;
        const Float* t2 = t2d; const Float* s2 = s2d; const Float* gg2 = g2d; const int* lims = lim;
        const int nb = nbnd;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const int ibnd = band_of_gpt(igpt, nb, lims);
            if (ibnd < 0) return;
            const std::size_t j = icell + ibnd*nlev;
            const Two_stream_sum ts(t1[i], s1[i], t2[j], s2[j]);
            gg1[i] = (t1[i]*s1[i]*gg1[i] + t2[j]*s2[j]*gg2[j*nmom2]) / fmax(eps, ts.tauscat12);
            s1[i]  = ts.tauscat12 / fmax(eps, ts.tau12);
            t1[i]  = ts.tau12;
        });
    }

    void rte_inc_2stream_by_2stream_bybnd(
            const int& ncol, const int& nlay, const int& ngpt,
            Float* tau1, Float* ssa1, Float* g1,
            const Float* tau2, const Float* ssa2, const Float* g2,
            const int& nbnd, const int* gpt_lims)
    { inc_2stream_by_xstream_bybnd(ncol, nlay, ngpt, tau1, ssa1, g1, tau2, ssa2, g2, 1, nbnd, gpt_lims); }

    void rte_inc_2stream_by_nstream_bybnd(
            const int& ncol, const int& nlay, const int& ngpt, const int& nmom2,
            Float* tau1, Float* ssa1, Float* g1,
            const Float* tau2, const Float* ssa2, const Float* p2,
            const int& nbnd, const int* gpt_lims)
    { inc_2stream_by_xstream_bybnd(ncol, nlay, ngpt, tau1, ssa1, g1, tau2, ssa2, p2, nmom2, nbnd, gpt_lims); }

    void rte_inc_nstream_by_2stream_bybnd(
            const int& ncol, const int& nlay, const int& ngpt, const int& nmom1,
            Float* tau1, Float* ssa1, Float* p1,
            const Float* tau2, const Float* ssa2, const Float* g2,
            const int& nbnd, const int* gpt_lims)
    {
        const std::size_t nlev = sz(ncol)*sz(nlay);
        const std::size_t n = nlev*sz(ngpt);
        const int nm = nmom1;
        auto t1d = rrc::inout(tau1, n);
        auto s1d = rrc::inout(ssa1, n);
        auto p1d = rrc::inout(p1, n*sz(nmom1));
        auto t2d = rrc::in(tau2, nlev*sz(nbnd));
        auto s2d = rrc::in(ssa2, nlev*sz(nbnd));
        auto g2d = rrc::in(g2,   nlev*sz(nbnd));
        auto lim = rrc::in(gpt_lims, 2*sz(nbnd));
        Float* t1 = t1d; Float* s1 = s1d; Float* pp1 = p1d;
        const Float* t2 = t2d; const Float* s2 = s2d; const Float* gg2 = g2d; const int* lims = lim;
        const int nb = nbnd;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const int ibnd = band_of_gpt(igpt, nb, lims);
            if (ibnd < 0) return;
            const std::size_t j = icell + ibnd*nlev;
            const Two_stream_sum ts(t1[i], s1[i], t2[j], s2[j]);
            const Float w1 = t1[i]*s1[i];
            const Float w2 = t2[j]*s2[j];
            const Float denom = fmax(eps, ts.tauscat12);
            Float mom = gg2[j];
            for (int imom=0; imom<nm; ++imom)
            {
                pp1[imom + i*nm] = (w1*pp1[imom + i*nm] + w2*mom) / denom;
                mom *= gg2[j];
            }
            s1[i] = ts.tauscat12 / fmax(eps, ts.tau12);
            t1[i] = ts.tau12;
        });
    }

    void rte_inc_nstream_by_nstream_bybnd(
            const int& ncol, const int& nlay, const int& ngpt, const int& nmom1, const int& nmom2,
            Float* tau1, Float* ssa1, Float* p1,
            const Float* tau2, const Float* ssa2, const Float* p2,
            const int& nbnd, const int* gpt_lims)
    {
        const std::size_t nlev = sz(ncol)*sz(nlay);
        const std::size_t n = nlev*sz(ngpt);
        const int nm1 = nmom1, nm2 = nmom2;
        const int mom_lim = nmom1 < nmom2 ? nmom1 : nmom2;
        auto t1d = rrc::inout(tau1, n);
        auto s1d = rrc::inout(ssa1, n);
        auto p1d = rrc::inout(p1, n*sz(nmom1));
        auto t2d = rrc::in(tau2, nlev*sz(nbnd));
        auto s2d = rrc::in(ssa2, nlev*sz(nbnd));
        auto p2d = rrc::in(p2,   nlev*sz(nbnd)*sz(nmom2));
        auto lim = rrc::in(gpt_lims, 2*sz(nbnd));
        Float* t1 = t1d; Float* s1 = s1d; Float* pp1 = p1d;
        const Float* t2 = t2d; const Float* s2 = s2d; const Float* pp2 = p2d; const int* lims = lim;
        const int nb = nbnd;
        for_each(ncol*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const int ibnd = band_of_gpt(igpt, nb, lims);
            if (ibnd < 0) return;
            const std::size_t j = icell + ibnd*nlev;
            const Two_stream_sum ts(t1[i], s1[i], t2[j], s2[j]);
            const Float w1 = t1[i]*s1[i];
            const Float w2 = t2[j]*s2[j];
            const Float denom = fmax(eps, ts.tauscat12);
            for (int imom=0; imom<mom_lim; ++imom)
                pp1[imom + i*nm1] = (w1*pp1[imom + i*nm1] + w2*pp2[imom + j*nm2]) / denom;
            s1[i] = ts.tauscat12 / fmax(eps, ts.tau12);
            t1[i] = ts.tau12;
        });
    }

    // ---------------------------------------------------------------------
    // Subsets along the column dimension. colS and colE are 1-based.
    // ---------------------------------------------------------------------
    void rte_extract_subset_dim1_3d(
            const int& ncol, const int& nlay, const int& ngpt,
            const Float* array_in, const int& colS, const int& colE, Float* array_out)
    {
        const int ncol_out = colE - colS + 1;
        auto ind = rrc::in(array_in, sz(ncol)*sz(nlay)*sz(ngpt));
        auto otd = rrc::out(array_out, sz(ncol_out)*sz(nlay)*sz(ngpt));
        const Float* ai = ind; Float* ao = otd;
        const int nc = ncol, nco = ncol_out, c0 = colS - 1;
        // cell = (column, layer) of the output; the same layer and g-point in the input.
        for_each(ncol_out*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const int ilay = icell / nco;
            const int icol = icell - ilay*nco;
            ao[i] = ai[c0 + icol + std::size_t(nc)*(ilay + std::size_t(nlay)*igpt)];
        });
    }

    void rte_extract_subset_dim2_4d(
            const int& nmom, const int& ncol, const int& nlay, const int& ngpt,
            const Float* array_in, const int& colS, const int& colE, Float* array_out)
    {
        const int ncol_out = colE - colS + 1;
        auto ind = rrc::in(array_in, sz(nmom)*sz(ncol)*sz(nlay)*sz(ngpt));
        auto otd = rrc::out(array_out, sz(nmom)*sz(ncol_out)*sz(nlay)*sz(ngpt));
        const Float* ai = ind; Float* ao = otd;
        const int nm = nmom, nc = ncol, c0 = colS - 1;
        // cell = (moment, column) of the output; y = (layer, g-point).
        for_each(nmom*ncol_out, nlay*ngpt, [=] __device__ (std::size_t i, int icell, int ilg)
        {
            const int icol = icell / nm;
            const int imom = icell - icol*nm;
            ao[i] = ai[imom + std::size_t(nm)*(c0 + icol) + std::size_t(nm)*nc*ilg];
        });
    }

    void rte_extract_subset_absorption_tau(
            const int& ncol, const int& nlay, const int& ngpt,
            const Float* tau_in, const Float* ssa_in,
            const int& colS, const int& colE, Float* tau_out)
    {
        const int ncol_out = colE - colS + 1;
        const std::size_t nin = sz(ncol)*sz(nlay)*sz(ngpt);
        auto tid = rrc::in(tau_in, nin);
        auto sid = rrc::in(ssa_in, nin);
        auto tod = rrc::out(tau_out, sz(ncol_out)*sz(nlay)*sz(ngpt));
        const Float* ti = tid; const Float* si = sid; Float* to = tod;
        const int nc = ncol, nco = ncol_out, c0 = colS - 1;
        for_each(ncol_out*nlay, ngpt, [=] __device__ (std::size_t i, int icell, int igpt)
        {
            const int ilay = icell / nco;
            const int icol = icell - ilay*nco;
            const std::size_t j = c0 + icol + std::size_t(nc)*(ilay + std::size_t(nlay)*igpt);
            to[i] = ti[j]*(Float(1) - si[j]);
        });
    }
}
