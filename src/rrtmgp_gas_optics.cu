// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Gas optics: implements rrtmgp/kernels/api/mo_gas_optics_rrtmgp_kernels.F90
//   rrtmgp_interpolation
//   rrtmgp_compute_tau_absorption   (major + minor species, fused)
//   rrtmgp_compute_tau_rayleigh
//   rrtmgp_compute_Planck_source
//
// All tables are used in their Fortran layout, e.g. kmajor(ntemp,neta,npres+1,ngpt).
// Index values exchanged with Fortran (jtemp, jpress, jeta, flavors, g-point
// limits) are 1-based and are stored that way; the accessors below convert.
//
// Parallelization: one thread per (column, layer[, g-point]) with the column
// index fastest. Neighbouring threads then share layer and g-point, so their
// table look-ups hit nearby addresses and their writes are coalesced.
#include "rte_rrtmgp_cuda.h"

namespace
{
    using rrc::sz;

    // Interpolation state of one (column, layer, flavor), as produced by
    // interpolation(): all arrays of shape (..., ncol, nlay, nflav).
    struct Flavor_point
    {
        const Float* fmajor; // 8 values: (eta, press, temp)
        const Float* fminor; // 4 values: (eta, temp)
        int jeta1, jeta2;    // 1-based
        Float col_mix1, col_mix2;

        __device__ Flavor_point(
                const std::size_t icell, const std::size_t ncell, const int iflav, // iflav 1-based
                const Float* __restrict__ fmajor_all, const Float* __restrict__ fminor_all,
                const int* __restrict__ jeta, const Float* __restrict__ col_mix)
        {
            const std::size_t base = icell + ncell*(iflav-1);
            fmajor = fmajor_all ? fmajor_all + 8*base : nullptr;
            fminor = fminor_all ? fminor_all + 4*base : nullptr;
            jeta1 = jeta[2*base];
            jeta2 = jeta[2*base+1];
            col_mix1 = col_mix ? col_mix[2*base]   : Float(1);
            col_mix2 = col_mix ? col_mix[2*base+1] : Float(1);
        }
    };

    // interpolate3D_byflav for one g-point. k has shape (ntemp,neta,npres+1,ngpt);
    // jtemp, jpress are 1-based and jpress already includes the tropo offset.
    __device__ __forceinline__ Float interpolate3D(
            const Float scaling1, const Float scaling2, const Float* __restrict__ f,
            const Float* __restrict__ k, const int ntemp, const int neta, const int npres,
            const int jeta1, const int jeta2, const int jtemp, const int jpress, const int igpt)
    {
        // Element (t,e,p,g), all 1-based except igpt.
        const std::size_t sp = std::size_t(ntemp)*neta;
        const std::size_t sg = sp*(npres+1);
        const Float* kg = k + sg*igpt;
        auto K = [=](const int t, const int e, const int p)
        {
            return kg[(t-1) + std::size_t(ntemp)*(e-1) + sp*(p-1)];
        };

        return scaling1 *
                 ( f[0]*K(jtemp, jeta1  , jpress-1)
                 + f[1]*K(jtemp, jeta1+1, jpress-1)
                 + f[2]*K(jtemp, jeta1  , jpress  )
                 + f[3]*K(jtemp, jeta1+1, jpress  ) )
             + scaling2 *
                 ( f[4]*K(jtemp+1, jeta2  , jpress-1)
                 + f[5]*K(jtemp+1, jeta2+1, jpress-1)
                 + f[6]*K(jtemp+1, jeta2  , jpress  )
                 + f[7]*K(jtemp+1, jeta2+1, jpress  ) );
    }

    // interpolate2D_byflav for one table entry: k has shape (ntemp,neta,*);
    // ik is the 0-based index along the last dimension.
    __device__ __forceinline__ Float interpolate2D(
            const Float* __restrict__ f, const Float* __restrict__ k,
            const int ntemp, const int neta,
            const int jeta1, const int jeta2, const int jtemp, const std::size_t ik)
    {
        const Float* kk = k + std::size_t(ntemp)*neta*ik;
        auto K = [=](const int t, const int e) { return kk[(t-1) + std::size_t(ntemp)*(e-1)]; };
        return f[0]*K(jtemp  , jeta1  )
             + f[1]*K(jtemp  , jeta1+1)
             + f[2]*K(jtemp+1, jeta2  )
             + f[3]*K(jtemp+1, jeta2+1);
    }

    // interpolate1D on column ibnd of table(n, nbnd).
    __device__ __forceinline__ Float interpolate1D(
            const Float val, const Float offset, const Float delta_r,
            const Float* __restrict__ table, const int n, const int ibnd)
    {
        const Float val0 = (val - offset)*delta_r;
        const int index = min(n-1, max(1, int(val0)+1)); // 1-based
        // Fraction relative to the clamped index, so values outside the table
        // are extrapolated (rte-rrtmgp v1.10).
        const Float frac = val0 - Float(index-1);
        const Float* t = table + std::size_t(n)*ibnd;
        return t[index-1] + frac*(t[index] - t[index-1]);
    }

    // ---------------------------------------------------------------------
    // interpolation: one thread per (cell, flavor); cell = column + ncol*layer.
    // ---------------------------------------------------------------------
    __global__ void interpolation_kernel(
            const int ncol, const int nlay, const int ngas, const int nflav, const int neta,
            const int npres, const int ntemp,
            const int* __restrict__ flavor,
            const Float* __restrict__ press_ref_log, const Float* __restrict__ temp_ref,
            const Float press_ref_log_delta_inv, const Float temp_ref_min,
            const Float temp_ref_delta, const Float temp_ref_delta_inv, const Float press_ref_trop,
            const Float* __restrict__ vmr_ref,
            const Float* __restrict__ play, const Float* __restrict__ tlay,
            const Float* __restrict__ col_gas,
            int* __restrict__ jtemp, Float* __restrict__ fmajor, Float* __restrict__ fminor,
            Float* __restrict__ col_mix, Bool* __restrict__ tropo,
            int* __restrict__ jeta, int* __restrict__ jpress)
    {
        const int ncell = ncol*nlay;
        RRC_FOR_2D(icell, ncell, iflav, nflav)
        {
            const Float t = tlay[icell];
            const Float p = play[icell];

            // Temperature and pressure interpolation (1-based indices).
            const int jtemp_raw = int((t - (temp_ref_min - temp_ref_delta))*temp_ref_delta_inv);
            const int jt = min(ntemp-1, max(1, jtemp_raw));
            // The clamped index keeps out-of-range temperatures in bounds (accel version).
            const Float ftemp = (t - temp_ref[jt-1])*temp_ref_delta_inv;

            const Float locpress = Float(1) + (log(p) - press_ref_log[0])*press_ref_log_delta_inv;
            const Float jpress_aint = fmin(Float(npres-1), fmax(Float(1), trunc(locpress)));
            const Float fpress = locpress - jpress_aint;
            const bool is_tropo = p > press_ref_trop;

            if (iflav == 0)
            {
                jtemp[icell]  = jt;
                jpress[icell] = int(jpress_aint);
                tropo[icell]  = fortran_logical(is_tropo);
            }

            const int igas1 = flavor[2*iflav];
            const int igas2 = flavor[2*iflav+1];
            const int itropo = is_tropo ? 0 : 1; // 0-based
            const Float cg1 = col_gas[icell + std::size_t(ncell)*igas1];
            const Float cg2 = col_gas[icell + std::size_t(ncell)*igas2];
            const std::size_t base = icell + std::size_t(ncell)*iflav;

            #pragma unroll
            for (int itemp=0; itemp<2; ++itemp)
            {
                // vmr_ref(2, 0:ngas, ntemp)
                const int vt = 2*(ngas+1)*(jt-1+itemp);
                const Float ratio_eta_half = vmr_ref[itropo + 2*igas1 + vt] / vmr_ref[itropo + 2*igas2 + vt];
                const Float cm = cg1 + ratio_eta_half*cg2;
                col_mix[itemp + 2*base] = cm;

                const Float eta = (cm > Float(2)*rrc::tiny) ? cg1/cm : Float(0.5);
                const Float loceta = eta*Float(neta-1);
                const int je = min(int(loceta)+1, neta-1);
                jeta[itemp + 2*base] = je;
                // Fraction relative to the clamped index (rte-rrtmgp v1.10): 1 at eta = 1.
                const Float feta = loceta - Float(je-1);

                const Float ftemp_term = (itemp == 0) ? Float(1) - ftemp : ftemp;
                const Float fmin1 = (Float(1) - feta)*ftemp_term;
                const Float fmin2 =             feta *ftemp_term;
                fminor[0 + 2*itemp + 4*base] = fmin1;
                fminor[1 + 2*itemp + 4*base] = fmin2;
                fmajor[0 + 4*itemp + 8*base] = (Float(1) - fpress)*fmin1;
                fmajor[1 + 4*itemp + 8*base] = (Float(1) - fpress)*fmin2;
                fmajor[2 + 4*itemp + 8*base] =             fpress *fmin1;
                fmajor[3 + 4*itemp + 8*base] =             fpress *fmin2;
            }
        }
    }

    // ---------------------------------------------------------------------
    // Absorption by major and minor species: one thread per (cell, band),
    // looping over the band's g-points, like the Fortran. Interpolation weights
    // and the minor-species scaling are computed once per band instead of once
    // per g-point.
    //
    // The Fortran applies the minor species over contiguous layer ranges
    // (lower/upper atmosphere); with pressure monotonic in the vertical that is
    // the same as choosing the lower or upper set per layer with "tropo". A
    // minor species is handled by every band its g-point range intersects, so
    // no assumption about band alignment is needed. Each tau element receives
    // its contributions in the Fortran order: major, then minors by index.
    // ---------------------------------------------------------------------
    struct Minor_set
    {
        int nminor;
        const Float* kminor;
        const int*  limits_gpt;
        const Bool* scales_with_density;
        const Bool* scale_by_complement;
        const int*  idx_minor;
        const int*  idx_minor_scaling;
        const int*  kminor_start;
    };

    __global__ void tau_absorption_kernel(
            const int ncol, const int nlay, const int nbnd,
            const int neta, const int npres, const int ntemp, const int idx_h2o,
            const int* __restrict__ gpoint_flavor, const int* __restrict__ band_lims_gpt,
            const Float* __restrict__ kmajor,
            const Minor_set lower, const Minor_set upper,
            const Bool* __restrict__ tropo,
            const Float* __restrict__ col_mix, const Float* __restrict__ fmajor,
            const Float* __restrict__ fminor,
            const Float* __restrict__ play, const Float* __restrict__ tlay,
            const Float* __restrict__ col_gas,
            const int* __restrict__ jeta, const int* __restrict__ jtemp,
            const int* __restrict__ jpress,
            Float* __restrict__ tau)
    {
        constexpr Float PaTohPa = Float(0.01);
        const int ncell = ncol*nlay;
        const std::size_t sc = ncell;
        RRC_FOR_2D(icell, ncell, ibnd, nbnd)
        {
            const int gptS = band_lims_gpt[2*ibnd];   // 1-based
            const int gptE = band_lims_gpt[2*ibnd+1];

            const bool is_tropo = is_true(tropo[icell]);
            const int itropo = is_tropo ? 1 : 2;      // Fortran convention
            const int jt = jtemp[icell];
            const int jp = jpress[icell] + itropo;

            // Major species, with the flavor of the band's first g-point.
            {
                const int iflav = gpoint_flavor[(itropo-1) + 2*(gptS-1)];
                const Flavor_point fp(icell, ncell, iflav, fmajor, nullptr, jeta, col_mix);
                Float f[8];
                #pragma unroll
                for (int k=0; k<8; ++k)
                    f[k] = fp.fmajor[k];
                for (int igpt=gptS-1; igpt<gptE; ++igpt)
                    tau[icell + sc*igpt] += interpolate3D(fp.col_mix1, fp.col_mix2, f, kmajor, ntemp, neta, npres,
                                                          fp.jeta1, fp.jeta2, jt, jp, igpt);
            }

            // Minor species of the lower or upper atmosphere.
            const Minor_set& ms = is_tropo ? lower : upper;
            for (int imnr=0; imnr<ms.nminor; ++imnr)
            {
                const int mS = ms.limits_gpt[2*imnr];
                const int mE = ms.limits_gpt[2*imnr+1];
                const int lo = max(mS, gptS);
                const int hi = min(mE, gptE);
                if (lo > hi)
                    continue;

                Float scaling = col_gas[icell + sc*ms.idx_minor[imnr]];
                if (is_true(ms.scales_with_density[imnr]))
                {
                    scaling *= PaTohPa*play[icell]/tlay[icell];
                    const int iscal = ms.idx_minor_scaling[imnr];
                    if (iscal > 0)
                    {
                        const Float vmr_fact = Float(1)/col_gas[icell];
                        const Float dry_fact = Float(1)/(Float(1) + col_gas[icell + sc*idx_h2o]*vmr_fact);
                        if (is_true(ms.scale_by_complement[imnr]))
                            scaling *= (Float(1) - col_gas[icell + sc*iscal]*vmr_fact*dry_fact);
                        else
                            scaling *=             (col_gas[icell + sc*iscal]*vmr_fact*dry_fact);
                    }
                }

                const int iflav = gpoint_flavor[(itropo-1) + 2*(mS-1)];
                const Flavor_point fm(icell, ncell, iflav, nullptr, fminor, jeta, nullptr);
                Float f[4];
                #pragma unroll
                for (int k=0; k<4; ++k)
                    f[k] = fm.fminor[k];
                const int kstart = ms.kminor_start[imnr] - 1 - mS; // + 1-based g-point
                for (int g=lo; g<=hi; ++g)
                    tau[icell + sc*(g-1)] += scaling*interpolate2D(f, ms.kminor, ntemp, neta,
                                                                   fm.jeta1, fm.jeta2, jt, kstart + g);
            }
        }
    }

    // ---------------------------------------------------------------------
    // Rayleigh scattering: one thread per (cell, band).
    // ---------------------------------------------------------------------
    __global__ void tau_rayleigh_kernel(
            const int ncol, const int nlay, const int nbnd, const int ngpt,
            const int neta, const int ntemp, const int idx_h2o,
            const int* __restrict__ gpoint_flavor, const int* __restrict__ band_lims_gpt,
            const Float* __restrict__ krayl,
            const Float* __restrict__ col_dry, const Float* __restrict__ col_gas,
            const Float* __restrict__ fminor, const int* __restrict__ jeta,
            const Bool* __restrict__ tropo, const int* __restrict__ jtemp,
            Float* __restrict__ tau_rayleigh)
    {
        const int ncell = ncol*nlay;
        const std::size_t sc = ncell;
        RRC_FOR_2D(icell, ncell, ibnd, nbnd)
        {
            const int gptS = band_lims_gpt[2*ibnd];
            const int gptE = band_lims_gpt[2*ibnd+1];
            const int itropo = is_true(tropo[icell]) ? 1 : 2;
            const int iflav = gpoint_flavor[(itropo-1) + 2*(gptS-1)];
            const Flavor_point fp(icell, ncell, iflav, nullptr, fminor, jeta, nullptr);
            Float f[4];
            #pragma unroll
            for (int k=0; k<4; ++k)
                f[k] = fp.fminor[k];
            const int jt = jtemp[icell];
            const Float col = col_gas[icell + sc*idx_h2o] + col_dry[icell];

            // krayl(ntemp, neta, ngpt, 2)
            const int ik0 = ngpt*(itropo-1);
            for (int igpt=gptS-1; igpt<gptE; ++igpt)
                tau_rayleigh[icell + sc*igpt] =
                    interpolate2D(f, krayl, ntemp, neta, fp.jeta1, fp.jeta2, jt, ik0 + igpt)*col;
        }
    }

    // ---------------------------------------------------------------------
    // Planck source: one thread per (column, layer, band). The Planck function
    // is interpolated once per band; the level source needs the Planck
    // fraction of the layer below the level as well, which is recomputed
    // rather than stored.
    // ---------------------------------------------------------------------
    __global__ void planck_source_kernel(
            const int ncol, const int nlay, const int nbnd, const int ngpt,
            const int neta, const int npres, const int ntemp, const int nPlanckTemp,
            const Float* __restrict__ tlay, const Float* __restrict__ tlev,
            const Float* __restrict__ tsfc, const int sfc_lay,
            const Float* __restrict__ fmajor, const int* __restrict__ jeta,
            const Bool* __restrict__ tropo, const int* __restrict__ jtemp,
            const int* __restrict__ jpress,
            const int* __restrict__ band_lims_gpt, const Float* __restrict__ pfracin,
            const Float temp_ref_min, const Float totplnk_delta_r,
            const Float* __restrict__ totplnk, const int* __restrict__ gpoint_flavor,
            Float* __restrict__ sfc_src, Float* __restrict__ lay_src,
            Float* __restrict__ lev_src, Float* __restrict__ sfc_source_jac)
    {
        constexpr Float delta_Tsurf = Float(1);
        const int ncell = ncol*nlay;
        const std::size_t sc = ncell;
        const std::size_t sl = std::size_t(ncol)*(nlay+1);
        RRC_FOR_3D(icol, ncol, ilay, nlay, ibnd, nbnd)
        {
            const int icell = icol + ncol*ilay;
            const int gptS = band_lims_gpt[2*ibnd];
            const int gptE = band_lims_gpt[2*ibnd+1];

            auto planck = [&](const Float T)
            {
                return interpolate1D(T, temp_ref_min, totplnk_delta_r, totplnk, nPlanckTemp, ibnd);
            };

            // Interpolation state of a cell for this band's flavor.
            struct Pfrac_state
            {
                Float f[8];
                int jeta1, jeta2, jt, jp;
            };
            auto state_of = [&](const int jcell)
            {
                Pfrac_state st;
                const int itropo = is_true(tropo[jcell]) ? 1 : 2;
                const int iflav = gpoint_flavor[(itropo-1) + 2*(gptS-1)];
                const Flavor_point fp(jcell, ncell, iflav, fmajor, nullptr, jeta, nullptr);
                #pragma unroll
                for (int k=0; k<8; ++k)
                    st.f[k] = fp.fmajor[k];
                st.jeta1 = fp.jeta1;
                st.jeta2 = fp.jeta2;
                st.jt = jtemp[jcell];
                st.jp = jpress[jcell] + itropo;
                return st;
            };
            auto pfrac = [&](const Pfrac_state& st, const int igpt)
            {
                return interpolate3D(Float(1), Float(1), st.f, pfracin, ntemp, neta, npres,
                                     st.jeta1, st.jeta2, st.jt, st.jp, igpt);
            };

            const Pfrac_state here = state_of(icell);
            const bool has_below = ilay > 0;
            const Pfrac_state below = state_of(has_below ? icell - ncol : icell);

            const Float planck_lay = planck(tlay[icell]);
            const Float planck_lev = planck(tlev[icol + std::size_t(ncol)*ilay]);
            const bool last = ilay == nlay-1;
            const Float planck_lev_last = last ? planck(tlev[icol + std::size_t(ncol)*nlay]) : Float(0);
            const bool sfc = ilay == sfc_lay-1;
            const Float planck_sfc1 = sfc ? planck(tsfc[icol]) : Float(0);
            const Float planck_sfc2 = sfc ? planck(tsfc[icol] + delta_Tsurf) : Float(0);

            for (int igpt=gptS-1; igpt<gptE; ++igpt)
            {
                const Float pf = pfrac(here, igpt);
                lay_src[icell + sc*igpt] = pf*planck_lay;

                const std::size_t ilev = icol + std::size_t(ncol)*ilay + sl*igpt;
                lev_src[ilev] = has_below ? sqrt(pfrac(below, igpt)*pf)*planck_lev : pf*planck_lev;
                if (last)
                    lev_src[ilev + ncol] = pf*planck_lev_last;
                if (sfc)
                {
                    sfc_src       [icol + std::size_t(ncol)*igpt] = pf*planck_sfc1;
                    sfc_source_jac[icol + std::size_t(ncol)*igpt] = pf*(planck_sfc2 - planck_sfc1);
                }
            }
        }
    }
}

extern "C"
{
    void rrtmgp_interpolation(
            const int& ncol, const int& nlay,
            const int& ngas, const int& nflav, const int& neta, const int& npres, const int& ntemp,
            const int* flavor,
            const Float* press_ref_log, const Float* temp_ref,
            const Float& press_ref_log_delta, const Float& temp_ref_min,
            const Float& temp_ref_delta, const Float& press_ref_trop_log,
            const Float* vmr_ref,
            const Float* play, const Float* tlay, const Float* col_gas,
            int* jtemp, Float* fmajor, Float* fminor, Float* col_mix,
            Bool* tropo, int* jeta, int* jpress)
    {
        const std::size_t ncell = sz(ncol)*sz(nlay);
        const std::size_t nf = ncell*sz(nflav);
        if (ncell == 0)
            return;

        auto flavor_d = rrc::in(flavor, 2*sz(nflav));
        auto prl_d    = rrc::in(press_ref_log, sz(npres));
        auto tr_d     = rrc::in(temp_ref, sz(ntemp));
        auto vmr_d    = rrc::in(vmr_ref, 2*sz(ngas+1)*sz(ntemp));
        auto play_d   = rrc::in(play, ncell);
        auto tlay_d   = rrc::in(tlay, ncell);
        auto cg_d     = rrc::in(col_gas, ncell*sz(ngas+1));
        auto jtemp_d  = rrc::out(jtemp,  ncell);
        auto jpress_d = rrc::out(jpress, ncell);
        auto tropo_d  = rrc::out(tropo,  ncell);
        auto fmaj_d   = rrc::out(fmajor, 8*nf);
        auto fmin_d   = rrc::out(fminor, 4*nf);
        auto cm_d     = rrc::out(col_mix, 2*nf);
        auto jeta_d   = rrc::out(jeta,   2*nf);

        // nflav == 0 would leave jtemp etc. unset; launch at least one flavor slot.
        if (nflav < 1)
            return;

        interpolation_kernel<<<RRC_LAUNCH_2D(ncol*nlay, nflav), 0, rrc::stream()>>>(
                ncol, nlay, ngas, nflav, neta, npres, ntemp,
                flavor_d, prl_d, tr_d,
                Float(1)/press_ref_log_delta, temp_ref_min,
                temp_ref_delta, Float(1)/temp_ref_delta, exp(press_ref_trop_log),
                vmr_d, play_d, tlay_d, cg_d,
                jtemp_d, fmaj_d, fmin_d, cm_d, tropo_d, jeta_d, jpress_d);
        RRC_CHECK_LAUNCH();
    }

    void rrtmgp_compute_tau_absorption(
            const int& ncol, const int& nlay, const int& nbnd, const int& ngpt,
            const int& ngas, const int& nflav, const int& neta, const int& npres, const int& ntemp,
            const int& nminorlower, const int& nminorklower,
            const int& nminorupper, const int& nminorkupper,
            const int& idx_h2o,
            const int* gpoint_flavor, const int* band_lims_gpt,
            const Float* kmajor, const Float* kminor_lower, const Float* kminor_upper,
            const int* minor_limits_gpt_lower, const int* minor_limits_gpt_upper,
            const Bool* minor_scales_with_density_lower, const Bool* minor_scales_with_density_upper,
            const Bool* scale_by_complement_lower, const Bool* scale_by_complement_upper,
            const int* idx_minor_lower, const int* idx_minor_upper,
            const int* idx_minor_scaling_lower, const int* idx_minor_scaling_upper,
            const int* kminor_start_lower, const int* kminor_start_upper,
            const Bool* tropo,
            const Float* col_mix, const Float* fmajor, const Float* fminor,
            const Float* play, const Float* tlay, const Float* col_gas,
            const int* jeta, const int* jtemp, const int* jpress,
            Float* tau)
    {
        const std::size_t ncell = sz(ncol)*sz(nlay);
        const std::size_t n = ncell*sz(ngpt);
        if (n == 0)
            return;
        const std::size_t nf = ncell*sz(nflav);
        const std::size_t ntab = sz(ntemp)*sz(neta);
        const std::size_t nlo = sz(nminorlower), nup = sz(nminorupper);

        auto gf_d   = rrc::in(gpoint_flavor, 2*sz(ngpt));
        auto bl_d   = rrc::in(band_lims_gpt, 2*sz(nbnd));
        auto kmaj_d = rrc::in(kmajor, ntab*sz(npres+1)*sz(ngpt));
        auto klo_d  = rrc::in(kminor_lower, ntab*sz(nminorklower));
        auto kup_d  = rrc::in(kminor_upper, ntab*sz(nminorkupper));
        auto mllo_d = rrc::in(minor_limits_gpt_lower, 2*nlo);
        auto mlup_d = rrc::in(minor_limits_gpt_upper, 2*nup);
        auto swdlo_d = rrc::in(minor_scales_with_density_lower, nlo);
        auto swdup_d = rrc::in(minor_scales_with_density_upper, nup);
        auto sbclo_d = rrc::in(scale_by_complement_lower, nlo);
        auto sbcup_d = rrc::in(scale_by_complement_upper, nup);
        auto imlo_d  = rrc::in(idx_minor_lower, nlo);
        auto imup_d  = rrc::in(idx_minor_upper, nup);
        auto islo_d  = rrc::in(idx_minor_scaling_lower, nlo);
        auto isup_d  = rrc::in(idx_minor_scaling_upper, nup);
        auto kslo_d  = rrc::in(kminor_start_lower, nlo);
        auto ksup_d  = rrc::in(kminor_start_upper, nup);
        auto tropo_d = rrc::in(tropo, ncell);
        auto cm_d    = rrc::in(col_mix, 2*nf);
        auto fmaj_d  = rrc::in(fmajor, 8*nf);
        auto fmin_d  = rrc::in(fminor, 4*nf);
        auto play_d  = rrc::in(play, ncell);
        auto tlay_d  = rrc::in(tlay, ncell);
        auto cg_d    = rrc::in(col_gas, ncell*sz(ngas+1));
        auto jeta_d  = rrc::in(jeta, 2*nf);
        auto jtemp_d = rrc::in(jtemp, ncell);
        auto jpress_d = rrc::in(jpress, ncell);
        auto tau_d   = rrc::inout(tau, n);

        const Minor_set lower{nminorlower, klo_d, mllo_d, swdlo_d, sbclo_d, imlo_d, islo_d, kslo_d};
        const Minor_set upper{nminorupper, kup_d, mlup_d, swdup_d, sbcup_d, imup_d, isup_d, ksup_d};

        tau_absorption_kernel<<<RRC_LAUNCH_2D(ncol*nlay, nbnd), 0, rrc::stream()>>>(
                ncol, nlay, nbnd, neta, npres, ntemp, idx_h2o,
                gf_d, bl_d, kmaj_d, lower, upper,
                tropo_d, cm_d, fmaj_d, fmin_d, play_d, tlay_d, cg_d,
                jeta_d, jtemp_d, jpress_d, tau_d);
        RRC_CHECK_LAUNCH();
    }

    void rrtmgp_compute_tau_rayleigh(
            const int& ncol, const int& nlay, const int& nbnd, const int& ngpt,
            const int& ngas, const int& nflav, const int& neta, const int& npres, const int& ntemp,
            const int* gpoint_flavor, const int* band_lims_gpt,
            const Float* krayl,
            const int& idx_h2o, const Float* col_dry, const Float* col_gas,
            const Float* fminor, const int* jeta, const Bool* tropo, const int* jtemp,
            Float* tau_rayleigh)
    {
        const std::size_t ncell = sz(ncol)*sz(nlay);
        const std::size_t n = ncell*sz(ngpt);
        if (n == 0)
            return;
        const std::size_t nf = ncell*sz(nflav);

        auto gf_d    = rrc::in(gpoint_flavor, 2*sz(ngpt));
        auto bl_d    = rrc::in(band_lims_gpt, 2*sz(nbnd));
        auto krayl_d = rrc::in(krayl, sz(ntemp)*sz(neta)*sz(ngpt)*2);
        auto cd_d    = rrc::in(col_dry, ncell);
        auto cg_d    = rrc::in(col_gas, ncell*sz(ngas+1));
        auto fmin_d  = rrc::in(fminor, 4*nf);
        auto jeta_d  = rrc::in(jeta, 2*nf);
        auto tropo_d = rrc::in(tropo, ncell);
        auto jtemp_d = rrc::in(jtemp, ncell);
        auto tau_d   = rrc::out(tau_rayleigh, n);

        tau_rayleigh_kernel<<<RRC_LAUNCH_2D(ncol*nlay, nbnd), 0, rrc::stream()>>>(
                ncol, nlay, nbnd, ngpt, neta, ntemp, idx_h2o,
                gf_d, bl_d, krayl_d, cd_d, cg_d, fmin_d, jeta_d, tropo_d, jtemp_d, tau_d);
        RRC_CHECK_LAUNCH();
        (void)npres;
    }

    void rrtmgp_compute_Planck_source(
            const int& ncol, const int& nlay, const int& nbnd, const int& ngpt,
            const int& nflav, const int& neta, const int& npres, const int& ntemp,
            const int& nPlanckTemp,
            const Float* tlay, const Float* tlev, const Float* tsfc, const int& sfc_lay,
            const Float* fmajor, const int* jeta, const Bool* tropo,
            const int* jtemp, const int* jpress,
            const int* gpoint_bands, const int* band_lims_gpt,
            const Float* pfracin, const Float& temp_ref_min, const Float& totplnk_delta,
            const Float* totplnk, const int* gpoint_flavor,
            Float* sfc_src, Float* lay_src, Float* lev_src, Float* sfc_source_Jac)
    {
        const std::size_t ncell = sz(ncol)*sz(nlay);
        const std::size_t n = ncell*sz(ngpt);
        if (n == 0)
            return;
        const std::size_t nf = ncell*sz(nflav);
        (void)gpoint_bands; // the band is derived from band_lims_gpt, as in the Fortran

        auto tlay_d  = rrc::in(tlay, ncell);
        auto tlev_d  = rrc::in(tlev, sz(ncol)*sz(nlay+1));
        auto tsfc_d  = rrc::in(tsfc, sz(ncol));
        auto fmaj_d  = rrc::in(fmajor, 8*nf);
        auto jeta_d  = rrc::in(jeta, 2*nf);
        auto tropo_d = rrc::in(tropo, ncell);
        auto jtemp_d = rrc::in(jtemp, ncell);
        auto jpress_d = rrc::in(jpress, ncell);
        auto bl_d    = rrc::in(band_lims_gpt, 2*sz(nbnd));
        auto pf_d    = rrc::in(pfracin, sz(ntemp)*sz(neta)*sz(npres+1)*sz(ngpt));
        auto tp_d    = rrc::in(totplnk, sz(nPlanckTemp)*sz(nbnd));
        auto gf_d    = rrc::in(gpoint_flavor, 2*sz(ngpt));
        auto sfc_d   = rrc::out(sfc_src, sz(ncol)*sz(ngpt));
        auto lay_d   = rrc::out(lay_src, n);
        auto lev_d   = rrc::out(lev_src, sz(ncol)*sz(nlay+1)*sz(ngpt));
        auto jac_d   = rrc::out(sfc_source_Jac, sz(ncol)*sz(ngpt));

        planck_source_kernel<<<RRC_LAUNCH_3D(ncol, nlay, nbnd), 0, rrc::stream()>>>(
                ncol, nlay, nbnd, ngpt, neta, npres, ntemp, nPlanckTemp,
                tlay_d, tlev_d, tsfc_d, sfc_lay,
                fmaj_d, jeta_d, tropo_d, jtemp_d, jpress_d,
                bl_d, pf_d, temp_ref_min, Float(1)/totplnk_delta, tp_d, gf_d,
                sfc_d, lay_d, lev_d, jac_d);
        RRC_CHECK_LAUNCH();
    }
}
