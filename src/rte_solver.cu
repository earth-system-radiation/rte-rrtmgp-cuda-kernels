// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Radiative transfer solvers: implements rte/kernels/api/mo_rte_solver_kernels.F90
//   rte_lw_solver_noscat   (multi-angle, optional broadband / Jacobian / rescaling)
//   rte_lw_solver_2stream
//   rte_sw_solver_noscat
//   rte_sw_solver_2stream  (optional diffuse boundary condition / broadband)
//
// Design
//   - One thread per (column, g-point) sweeps through the vertical. The column
//     index is fastest, so every load and store is coalesced.
//   - Vertical orientation is handled once: layer k (0 = top of domain) maps to
//     array index lay(k); a layer's upper/lower level is lev_top/lev_bot. The
//     equations are then written once for both orientations.
//   - Longwave: per-layer quantities are recomputed in each sweep instead of
//     stored, so the default path (one angle, spectral fluxes) needs no scratch.
//   - Shortwave 2-stream: layer reflectance/transmittance and direct-beam sources
//     are expensive and needed in two sweeps, so they go to scratch. The adding
//     method's albedo and source fields are kept in the flux output arrays until
//     the final sweep overwrites them with fluxes.
//   - Broadband (and Jacobian) outputs: spectral fluxes for a chunk of g-points
//     go to scratch and are then summed over g-points sequentially, in the same
//     order as the Fortran, so results are deterministic (no atomics). Chunks
//     bound the scratch memory; see rrc::scratch_budget().
#include "rte_rrtmgp_cuda.h"

namespace
{
    using rrc::sz;
    using rrc::pi;

    // ---------------------------------------------------------------------
    // Geometry helpers
    // ---------------------------------------------------------------------
    struct Vertical
    {
        int nlay;
        bool top_at_1;
        __device__ int lay(const int k) const { return top_at_1 ? k : nlay-1-k; } // k=0: top layer
        __device__ int lev_top(const int ilay) const { return top_at_1 ? ilay : ilay+1; }
        __device__ int lev_bot(const int ilay) const { return top_at_1 ? ilay+1 : ilay; }
        __device__ int top_level() const { return top_at_1 ? 0 : nlay; }
        __device__ int sfc_level() const { return top_at_1 ? nlay : 0; }
        __device__ int top_layer() const { return top_at_1 ? 0 : nlay-1; }
        __device__ int sfc_layer() const { return top_at_1 ? nlay-1 : 0; }
    };

    // A (ncol, nz, g) field of which this kernel launch sees the g-points
    // [goff, goff+ng). For caller arrays goff = 0; for chunk scratch goff is the
    // first g-point of the chunk.
    template<typename T>
    struct Field
    {
        T* p;
        int ncol, nz, goff;
        __device__ T& operator()(const int icol, const int iz, const int igpt) const
        {
            return p[icol + std::size_t(ncol)*(iz + std::size_t(nz)*(igpt - goff))];
        }
    };

    template<typename T>
    Field<T> field(T* p, const int ncol, const int nz, const int goff=0) { return Field<T>{p, ncol, nz, goff}; }

    // Store helper for outputs that are either set (first contribution) or
    // incremented (later quadrature angles).
    __device__ __forceinline__ void put(Float& dst, const Float v, const bool accumulate)
    {
        dst = accumulate ? dst + v : v;
    }

    // dst(icol,ilev) (+)= sum over the ng g-points of src(icol,ilev,g), in g order,
    // with compensated summation (see rrc::Kahan_sum).
    __global__ void gpt_sum_kernel(
            const std::size_t n, const int ng, const Float* __restrict__ src,
            Float* __restrict__ dst, const bool accumulate)
    {
        RRC_FOR_EACH(i, n)
        {
            rrc::Kahan_sum sum(accumulate ? dst[i] : Float(0));
            for (int g=0; g<ng; ++g)
                sum += src[i + g*n];
            dst[i] = sum.value();
        }
    }

    void gpt_sum(const std::size_t n, const int ng, const Float* src, Float* dst, const bool accumulate)
    {
        gpt_sum_kernel<<<rrc::grid_1d(n), rrc::block_1d, 0, rrc::stream()>>>(n, ng, src, dst, accumulate);
        RRC_CHECK_LAUNCH();
    }

    // =====================================================================
    // Longwave, no scattering
    // =====================================================================
    // Linear-in-tau source for one layer along a path with optical depth tau_loc
    // (Clough et al., 1992, doi:10.1029/92JD01419, Eq 13).
    struct Lw_layer_noscat
    {
        Float trans, src_up, src_dn;
        Float An, Cn; // rescaling coefficients (Tang et al. 2018), only if requested

        // known_trans: if >= 0, the transmittance exp(-tau*D) computed in an
        // earlier sweep (no rescaling only), which saves the exponential.
        __device__ Lw_layer_noscat(
                const Float tau, const Float D, const bool do_rescaling, const Float ssa, const Float g,
                const Float lay_src, const Float lev_src_top, const Float lev_src_bot,
                const Float known_trans=Float(-1))
        {
            Float tau_loc;
            if (known_trans >= Float(0))
            {
                Cn = An = Float(0);
                tau_loc = tau*D;
                trans = known_trans;
            }
            else if (do_rescaling)
            {
                const Float wb = ssa*(Float(1) - g)*Float(0.5);
                const Float scaleTau = Float(1) - ssa + wb;
                Cn = Float(0.4)*wb/scaleTau;
                tau_loc = tau*D*scaleTau;
                trans = exp(-tau_loc);
                An = Float(1) - trans*trans;
            }
            else
            {
                Cn = An = Float(0);
                tau_loc = tau*D;
                trans = exp(-tau_loc);
            }

            // Third-order series where rounding error ~tau^2 is of order epsilon.
            const Float tau_thresh = sqrt(sqrt(rrc::epsilon));
            Float fact;
            if (tau_loc > tau_thresh)
                fact = (Float(1) - trans)/tau_loc - trans;
            else
                fact = tau_loc*(Float(0.5) + tau_loc*(-Float(1)/Float(3) + tau_loc*Float(1)/Float(8)));

            // Down: emitted at the bottom of the layer; up: at the top.
            src_dn = (Float(1) - trans)*lev_src_bot + Float(2)*fact*(lay_src - lev_src_bot);
            src_up = (Float(1) - trans)*lev_src_top + Float(2)*fact*(lay_src - lev_src_top);
        }
    };

    struct Lw_noscat_args
    {
        int ncol, nlay, nmus;
        bool top_at_1, do_rescaling, do_jacobians;
        bool stash_trans; // keep exp(-tau*D) from the downward sweep (FP64-weak GPUs)
        const Float* Ds;      // (ncol, ngpt, nmus)
        const Float* weights; // (nmus)
        Field<const Float> tau, lay_source, lev_source, ssa, g; // ssa, g only if do_rescaling
        Field<const Float> sfc_emis, sfc_src, inc_flux, sfc_srcJac;
        Field<Float> flux_up, flux_dn;     // output fluxes (caller arrays or chunk scratch)
        Field<Float> radn_up, radn_dn;     // per-angle radiance work space for angles > 1
        Field<Float> jac;                  // per-g-point Jacobian (chunk scratch)
        int ngpt;                          // total g-points (for Ds)
    };

    // One angle for one (column, g-point). radn_* hold this angle's radiances;
    // they may alias flux_* when accumulate is false.
    __device__ void lw_noscat_one_angle(
            const Lw_noscat_args& a, const int icol, const int igpt, const int imu,
            const Field<Float>& radn_up, const Field<Float>& radn_dn, const bool accumulate)
    {
        const Vertical v{a.nlay, a.top_at_1};
        const Float D = a.Ds[icol + std::size_t(a.ncol)*(igpt + std::size_t(a.ngpt)*imu)];
        const Float weight = a.weights[imu];
        const Float s = pi*weight; // radiance -> flux

        auto layer = [&](const int ilay, const Float known_trans=Float(-1))
        {
            const Float ssa = a.do_rescaling ? a.ssa(icol, ilay, igpt) : Float(0);
            const Float g   = a.do_rescaling ? a.g  (icol, ilay, igpt) : Float(0);
            return Lw_layer_noscat(a.tau(icol, ilay, igpt), D, a.do_rescaling, ssa, g,
                                   a.lay_source(icol, ilay, igpt),
                                   a.lev_source(icol, v.lev_top(ilay), igpt),
                                   a.lev_source(icol, v.lev_bot(ilay), igpt),
                                   known_trans);
        };
        // Without rescaling, radn_up is free until the upward sweep, so the
        // downward sweep can leave each layer's transmittance at its top level.
        const bool stash = a.stash_trans && !a.do_rescaling;

        // Downward transport, intensity boundary condition at the top.
        Float dn = a.inc_flux(icol, 0, igpt)/s;
        radn_dn(icol, v.top_level(), igpt) = dn;
        for (int k=0; k<a.nlay; ++k)
        {
            const int ilay = v.lay(k);
            const Lw_layer_noscat L = layer(ilay);
            dn = L.trans*dn + L.src_dn;
            radn_dn(icol, v.lev_bot(ilay), igpt) = dn;
            if (stash)
                radn_up(icol, v.lev_top(ilay), igpt) = L.trans;
        }

        // Surface reflection and emission.
        const int isfc = v.sfc_level();
        const Float emis = a.sfc_emis(icol, 0, igpt);
        Float up = dn*(Float(1) - emis) + emis*a.sfc_src(icol, 0, igpt);
        Float jac = a.do_jacobians ? emis*a.sfc_srcJac(icol, 0, igpt) : Float(0);

        if (!a.do_rescaling)
        {
            // Upward transport; each level is final once passed, so convert to
            // flux on the way (dn values were stored as radiances above).
            put(a.flux_up(icol, isfc, igpt), s*up, accumulate);
            put(a.flux_dn(icol, isfc, igpt), s*dn, accumulate);
            if (a.do_jacobians)
                put(a.jac(icol, isfc, igpt), s*jac, accumulate);

            for (int k=a.nlay-1; k>=0; --k)
            {
                const int ilay = v.lay(k);
                const int ilev = v.lev_top(ilay);
                // Read the stashed transmittance before flux_up (which may be
                // the same array) is overwritten at this level.
                const Lw_layer_noscat L = layer(ilay, stash ? radn_up(icol, ilev, igpt) : Float(-1));
                up = L.trans*up + L.src_up;
                put(a.flux_up(icol, ilev, igpt), s*up, accumulate);
                put(a.flux_dn(icol, ilev, igpt), s*radn_dn(icol, ilev, igpt), accumulate);
                if (a.do_jacobians)
                {
                    jac = L.trans*jac;
                    put(a.jac(icol, ilev, igpt), s*jac, accumulate);
                }
            }
            return;
        }

        // Rescaled transport (Tang et al. 2018): upward with adjustment...
        radn_up(icol, isfc, igpt) = up;
        if (a.do_jacobians)
            put(a.jac(icol, isfc, igpt), s*jac, accumulate);
        for (int k=a.nlay-1; k>=0; --k)
        {
            const int ilay = v.lay(k);
            const int ilev = v.lev_top(ilay);
            const Lw_layer_noscat L = layer(ilay);
            const Float adj = L.Cn*(L.An*radn_dn(icol, ilev, igpt) - L.trans*L.src_dn - L.src_up);
            up = L.trans*up + L.src_up + adj;
            radn_up(icol, ilev, igpt) = up;
            if (a.do_jacobians)
            {
                jac = L.trans*jac;
                put(a.jac(icol, ilev, igpt), s*jac, accumulate);
            }
        }

        // ... and downward again with adjustment. Note: like the Fortran
        // reference (both CPU and accel versions), the adjustment uses
        // radn_up at level index == layer index, i.e. the top of the layer
        // when top_at_1 and the bottom of the layer otherwise.
        dn = radn_dn(icol, v.top_level(), igpt);
        for (int k=0; k<a.nlay; ++k)
        {
            const int ilay = v.lay(k);
            const Lw_layer_noscat L = layer(ilay);
            const Float adj = L.Cn*(L.An*radn_up(icol, ilay, igpt) - L.trans*L.src_up - L.src_dn);
            dn = L.trans*dn + L.src_dn + adj;
            radn_dn(icol, v.lev_bot(ilay), igpt) = dn;
        }

        // Radiance to flux.
        for (int ilev=0; ilev<=a.nlay; ++ilev)
        {
            const Float ru = radn_up(icol, ilev, igpt);
            const Float rd = radn_dn(icol, ilev, igpt);
            put(a.flux_up(icol, ilev, igpt), s*ru, accumulate);
            put(a.flux_dn(icol, ilev, igpt), s*rd, accumulate);
        }
    }

    __global__ void lw_solver_noscat_kernel(const Lw_noscat_args a, const int g0, const int ng)
    {
        RRC_FOR_2D(icol, a.ncol, jg, ng)
        {
            const int igpt = g0 + jg;

            // First angle: write the outputs directly, using them as work space.
            lw_noscat_one_angle(a, icol, igpt, 0, a.flux_up, a.flux_dn, false);
            // Further angles: work space in scratch, accumulate into the outputs.
            for (int imu=1; imu<a.nmus; ++imu)
                lw_noscat_one_angle(a, icol, igpt, imu, a.radn_up, a.radn_dn, true);
        }
    }

    // =====================================================================
    // Two-stream layer properties
    // =====================================================================
    struct Lw_two_stream
    {
        Float gamma1, gamma2, Rdif, Tdif;
        __device__ Lw_two_stream(const Float tau, const Float w0, const Float g)
        {
            // 1.66 is a default-kind (single precision) literal in the Fortran.
            const Float LW_diff_sec = Float(1.66f);
            gamma1 = LW_diff_sec*(Float(1) - Float(0.5)*w0*(Float(1) + g));
            gamma2 = LW_diff_sec*            Float(0.5)*w0*(Float(1) - g);
            const Float k = sqrt(fmax((gamma1 - gamma2)*(gamma1 + gamma2), Float(1.e-12)));
            const Float e  = exp(-tau*k);
            const Float e2 = e*e;
            const Float RT_term = Float(1)/(k*(Float(1) + e2) + gamma1*(Float(1) - e2));
            Rdif = RT_term*gamma2*(Float(1) - e2);
            Tdif = RT_term*Float(2)*k*e;
        }
    };

    // lw_source_2str for one layer.
    struct Lw_layer_2str
    {
        Float Rdif, Tdif, src_up, src_dn;
        __device__ Lw_layer_2str(const Float tau, const Float w0, const Float g,
                                 const Float lev_src_top, const Float lev_src_bot)
        {
            const Lw_two_stream ts(tau, w0, g);
            Rdif = ts.Rdif;
            Tdif = ts.Tdif;
            if (tau > Float(1.0e-8))
            {
                // Toon et al. (JGR 1989) Eqs 26-27
                const Float Z = (lev_src_bot - lev_src_top)/(tau*(ts.gamma1 + ts.gamma2));
                const Float Zup_top    =  Z + lev_src_top;
                const Float Zup_bottom =  Z + lev_src_bot;
                const Float Zdn_top    = -Z + lev_src_top;
                const Float Zdn_bottom = -Z + lev_src_bot;
                src_up = pi*(Zup_top    - Rdif*Zdn_top    - Tdif*Zup_bottom);
                src_dn = pi*(Zdn_bottom - Rdif*Zup_bottom - Tdif*Zdn_top);
            }
            else
            {
                src_up = Float(0);
                src_dn = Float(0);
            }
        }
    };

    struct Lw_2str_args
    {
        int ncol, nlay;
        bool top_at_1;
        Field<const Float> tau, ssa, g, lev_source, sfc_emis, sfc_src, inc_flux;
        Field<Float> flux_up, flux_dn;
    };

    __global__ void lw_solver_2stream_kernel(const Lw_2str_args a, const int ngpt)
    {
        const Vertical v{a.nlay, a.top_at_1};
        RRC_FOR_2D(icol, a.ncol, igpt, ngpt)
        {
            auto layer = [&](const int ilay)
            {
                return Lw_layer_2str(a.tau(icol, ilay, igpt), a.ssa(icol, ilay, igpt), a.g(icol, ilay, igpt),
                                     a.lev_source(icol, v.lev_top(ilay), igpt),
                                     a.lev_source(icol, v.lev_bot(ilay), igpt));
            };

            // Adding (Shonk and Hogan 2008), bottom to top: albedo and source of
            // upward radiation, stored in flux_up and flux_dn for now.
            const int isfc = v.sfc_level();
            const Float emis = a.sfc_emis(icol, 0, igpt);
            Float albedo = Float(1) - emis;
            Float src    = pi*emis*a.sfc_src(icol, 0, igpt);
            a.flux_up(icol, isfc, igpt) = albedo;
            a.flux_dn(icol, isfc, igpt) = src;
            for (int k=a.nlay-1; k>=0; --k)
            {
                const int ilay = v.lay(k);
                const Lw_layer_2str L = layer(ilay);
                const Float denom = Float(1)/(Float(1) - L.Rdif*albedo);              // Eq 10
                src    = L.src_up + L.Tdif*denom*(src + albedo*L.src_dn);              // Eq 11
                albedo = L.Rdif + L.Tdif*L.Tdif*albedo*denom;                          // Eq 9
                a.flux_up(icol, v.lev_top(ilay), igpt) = albedo;
                a.flux_dn(icol, v.lev_top(ilay), igpt) = src;
            }

            // Top to bottom: fluxes.
            const int itop = v.top_level();
            Float dn = a.inc_flux(icol, 0, igpt);
            a.flux_dn(icol, itop, igpt) = dn;
            a.flux_up(icol, itop, igpt) = dn*albedo + src;                            // Eq 12
            for (int k=0; k<a.nlay; ++k)
            {
                const int ilay = v.lay(k);
                const int ilev = v.lev_bot(ilay);
                const Float albedo_bot = a.flux_up(icol, ilev, igpt);
                const Float src_bot    = a.flux_dn(icol, ilev, igpt);
                const Lw_layer_2str L = layer(ilay);
                const Float denom = Float(1)/(Float(1) - L.Rdif*albedo_bot);
                dn = (L.Tdif*dn + L.Rdif*src_bot + L.src_dn)*denom;                     // Eq 13
                a.flux_dn(icol, ilev, igpt) = dn;
                a.flux_up(icol, ilev, igpt) = dn*albedo_bot + src_bot;                  // Eq 12
            }
        }
    }

    // =====================================================================
    // Shortwave
    // =====================================================================
    __global__ void sw_solver_noscat_kernel(
            const int ncol, const int nlay, const int ngpt, const bool top_at_1,
            const Field<const Float> tau, const Float* __restrict__ mu0,
            const Field<const Float> inc_flux_dir, const Field<Float> flux_dir)
    {
        const Vertical v{nlay, top_at_1};
        RRC_FOR_2D(icol, ncol, igpt, ngpt)
        {
            // Beam for unit incident flux, scaled once per level, so the result
            // is linear in the incident flux to within one rounding.
            const Float inc = inc_flux_dir(icol, 0, igpt);
            Float dir = mu0[icol + std::size_t(ncol)*v.top_layer()];
            flux_dir(icol, v.top_level(), igpt) = inc*dir;
            for (int k=0; k<nlay; ++k)
            {
                const int ilay = v.lay(k);
                dir *= exp(-tau(icol, ilay, igpt)/mu0[icol + std::size_t(ncol)*ilay]);
                flux_dir(icol, v.lev_bot(ilay), igpt) = inc*dir;
            }
        }
    }

    // sw_dif_and_source for one layer: diffuse R/T (Meador and Weaver 1980, with
    // the PIFM coefficients of Zdunkowski et al. 1980) and the direct-beam
    // reflectance/transmittance per unit incident direct flux.
    struct Sw_layer
    {
        Float Rdif, Tdif, Rdir, Tdir, Tnoscat;
        __device__ Sw_layer(const Float tau, const Float w0, const Float g, const Float mu0)
        {
            const Float min_k   = Float(1.e4)*rrc::epsilon;
            const Float min_mu0 = sqrt(rrc::epsilon);

            const Float gamma1 = (Float(8) - w0*(Float(5) + Float(3)*g))*Float(.25);
            const Float gamma2 =  Float(3)*(w0*(Float(1) - g))*Float(.25);

            const Float k  = sqrt(fmax((gamma1 - gamma2)*(gamma1 + gamma2), min_k));
            const Float e  = exp(-tau*k);
            const Float e2 = e*e;

            Float RT_term = Float(1)/(k*(Float(1) + e2) + gamma1*(Float(1) - e2));
            Rdif = RT_term*gamma2*(Float(1) - e2);                // Eq 25
            Tdif = RT_term*Float(2)*k*e;                          // Eq 26

            // Nominal values where mu0 <= 0; the caller masks the sources.
            const Float mu0_s = fmax(min_mu0, mu0);
            const Float k_mu  = k*mu0_s;
            const Float one_minus_kmu2 = Float(1) - k_mu*k_mu;
            RT_term = w0*RT_term/(fabs(one_minus_kmu2) >= rrc::epsilon ? one_minus_kmu2 : rrc::epsilon);

            const Float gamma3 = (Float(2) - Float(3)*mu0_s*g)*Float(.25);
            const Float gamma4 = Float(1) - gamma3;
            const Float alpha1 = gamma1*gamma4 + gamma2*gamma3;   // Eq 16
            const Float alpha2 = gamma1*gamma3 + gamma2*gamma4;   // Eq 17

            const Float k_gamma3 = k*gamma3;
            const Float k_gamma4 = k*gamma4;
            Tnoscat = exp(-tau/mu0_s);
            Float rdir = RT_term *
                ((Float(1) - k_mu)*(alpha2 + k_gamma3)
               - (Float(1) + k_mu)*(alpha2 - k_gamma3)*e2
               - Float(2)*(k_gamma3 - alpha2*k_mu)*e*Tnoscat);
            Float tdir = -RT_term *
                ((Float(1) + k_mu)*(alpha1 + k_gamma4)*Tnoscat
               - (Float(1) - k_mu)*(alpha1 - k_gamma4)*e2*Tnoscat
               - Float(2)*(k_gamma4 + alpha1*k_mu)*e);
            // Energy conservation safeguards (Hogan, Ukkonen).
            Rdir = fmax(Float(0), fmin(rdir, Float(1) - Tnoscat));
            Tdir = fmax(Float(0), fmin(tdir, Float(1) - Tnoscat - Rdir));
        }
    };

    struct Sw_2str_args
    {
        int ncol, nlay;
        bool top_at_1, has_dif_bc;
        Field<const Float> tau, ssa, g;
        const Float* mu0;                                  // (ncol, nlay)
        Field<const Float> sfc_alb_dir, sfc_alb_dif, inc_flux_dir, inc_flux_dif;
        Field<Float> flux_up, flux_dn, flux_dir;           // caller arrays or chunk scratch
        Field<Float> Rdif, Tdif, src_dn, src_up;           // chunk scratch (ncol, nlay, chunk)
    };

    __global__ void sw_solver_2stream_kernel(const Sw_2str_args a, const int g0, const int ng)
    {
        const Vertical v{a.nlay, a.top_at_1};
        RRC_FOR_2D(icol, a.ncol, jg, ng)
        {
            const int igpt = g0 + jg;
            auto mu0 = [&](const int ilay) { return a.mu0[icol + std::size_t(a.ncol)*ilay]; };

            // The solution is computed for unit incident direct flux and scaled
            // by the actual incident flux in the final sweep, so fluxes are
            // linear in the incident flux to within one rounding (rte-rrtmgp
            // tests this by changing the TSI). A diffuse boundary condition is
            // carried as a separate linear term.
            const Float inc_dir = a.inc_flux_dir(icol, 0, igpt);

            // 1. Top to bottom: direct beam (stored unscaled in flux_dir for
            //    now) and layer properties.
            Float dir = mu0(v.top_layer());
            a.flux_dir(icol, v.top_level(), igpt) = dir;
            for (int k=0; k<a.nlay; ++k)
            {
                const int ilay = v.lay(k);
                const Float mu0_l = mu0(ilay);
                const Sw_layer L(a.tau(icol, ilay, igpt), a.ssa(icol, ilay, igpt), a.g(icol, ilay, igpt), mu0_l);
                a.Rdif(icol, ilay, igpt) = L.Rdif;
                a.Tdif(icol, ilay, igpt) = L.Tdif;
                // No direct beam, hence no source, where the sun is below the horizon.
                a.src_up(icol, ilay, igpt) = mu0_l > Float(0) ? L.Rdir*dir : Float(0);
                a.src_dn(icol, ilay, igpt) = mu0_l > Float(0) ? L.Tdir*dir : Float(0);
                dir *= L.Tnoscat;
                a.flux_dir(icol, v.lev_bot(ilay), igpt) = dir;
            }

            // 2. Adding, bottom to top: albedo and upward source in flux_up and
            //    flux_dn; the layer's src_up slot is reused for the denominator.
            const int isfc = v.sfc_level();
            Float albedo = a.sfc_alb_dif(icol, 0, igpt);
            Float src = mu0(v.sfc_layer()) > Float(0) ? dir*a.sfc_alb_dir(icol, 0, igpt) : Float(0);
            a.flux_up(icol, isfc, igpt) = albedo;
            a.flux_dn(icol, isfc, igpt) = src;
            for (int k=a.nlay-1; k>=0; --k)
            {
                const int ilay = v.lay(k);
                const Float rdif = a.Rdif(icol, ilay, igpt);
                const Float tdif = a.Tdif(icol, ilay, igpt);
                const Float denom = Float(1)/(Float(1) - rdif*albedo);                       // Eq 10
                src    = a.src_up(icol, ilay, igpt) + tdif*denom*(src + albedo*a.src_dn(icol, ilay, igpt)); // Eq 11
                albedo = rdif + tdif*tdif*albedo*denom;                                       // Eq 9
                a.src_up(icol, ilay, igpt) = denom;
                a.flux_up(icol, v.lev_top(ilay), igpt) = albedo;
                a.flux_dn(icol, v.lev_top(ilay), igpt) = src;
            }

            // 3. Top to bottom: diffuse fluxes for unit direct flux (dn) and from
            //    the diffuse boundary condition (dn_bc); flux_dn is returned as
            //    total (diffuse + direct).
            const int itop = v.top_level();
            const bool bc = a.has_dif_bc;
            Float dn    = Float(0);
            Float dn_bc = bc ? a.inc_flux_dif(icol, 0, igpt) : Float(0);
            {
                const Float dir_top = a.flux_dir(icol, itop, igpt);
                const Float up_unit = dn*albedo + src;                                        // Eq 12
                a.flux_up (icol, itop, igpt) = inc_dir*up_unit + (bc ? dn_bc*albedo : Float(0));
                a.flux_dn (icol, itop, igpt) = inc_dir*(dn + dir_top) + dn_bc;
                a.flux_dir(icol, itop, igpt) = inc_dir*dir_top;
            }
            for (int k=0; k<a.nlay; ++k)
            {
                const int ilay = v.lay(k);
                const int ilev = v.lev_bot(ilay);
                const Float albedo_bot = a.flux_up(icol, ilev, igpt);
                const Float src_bot    = a.flux_dn(icol, ilev, igpt);
                const Float dir_bot    = a.flux_dir(icol, ilev, igpt);
                const Float tdif  = a.Tdif(icol, ilay, igpt);
                const Float denom = a.src_up(icol, ilay, igpt);
                dn = (tdif*dn + a.Rdif(icol, ilay, igpt)*src_bot + a.src_dn(icol, ilay, igpt))*denom; // Eq 13
                const Float up_unit = dn*albedo_bot + src_bot;                                // Eq 12
                if (bc)
                    dn_bc = tdif*dn_bc*denom;
                a.flux_up (icol, ilev, igpt) = inc_dir*up_unit + (bc ? dn_bc*albedo_bot : Float(0));
                a.flux_dn (icol, ilev, igpt) = inc_dir*(dn + dir_bot) + dn_bc;
                a.flux_dir(icol, ilev, igpt) = inc_dir*dir_bot;
            }
        }
    }
}

extern "C"
{
    // ---------------------------------------------------------------------
    void rte_lw_solver_noscat(
            const int& ncol, const int& nlay, const int& ngpt, const Bool& top_at_1,
            const int& nmus, const Float* Ds, const Float* weights,
            const Float* tau, const Float* lay_source, const Float* lev_source,
            const Float* sfc_emis, const Float* sfc_src, const Float* inc_flux,
            Float* flux_up, Float* flux_dn,
            const Bool& do_broadband, Float* broadband_up, Float* broadband_dn,
            const Bool& do_Jacobians, const Float* sfc_srcJac, Float* flux_upJac,
            const Bool& do_rescaling, const Float* ssa, const Float* g)
    {
        if (ncol < 1 || nlay < 1 || ngpt < 1 || nmus < 1)
            return;
        const bool broadband = is_true(do_broadband);
        const bool jacobians = is_true(do_Jacobians);
        const bool rescaling = is_true(do_rescaling);
        const std::size_t nc = sz(ncol), nly = sz(nlay)*nc, nlv = sz(nlay+1)*nc, ng = sz(ngpt);

        auto Ds_d   = rrc::in(Ds, nc*ng*sz(nmus));
        auto w_d    = rrc::in(weights, sz(nmus));
        auto tau_d  = rrc::in(tau, nly*ng);
        auto lay_d  = rrc::in(lay_source, nly*ng);
        auto lev_d  = rrc::in(lev_source, nlv*ng);
        auto emis_d = rrc::in(sfc_emis, nc*ng);
        auto ssrc_d = rrc::in(sfc_src, nc*ng);
        auto inc_d  = rrc::in(inc_flux, nc*ng);
        auto ssa_d  = rrc::in(ssa, nly*ng, rescaling);
        auto g_d    = rrc::in(g,   nly*ng, rescaling);
        auto sjac_d = rrc::in(sfc_srcJac, nc*ng, jacobians);
        auto up_d   = rrc::out(flux_up, nlv*ng, !broadband);
        auto dn_d   = rrc::out(flux_dn, nlv*ng, !broadband);
        auto bbu_d  = rrc::out(broadband_up, nlv, broadband);
        auto bbd_d  = rrc::out(broadband_dn, nlv, broadband);
        auto jac_d  = rrc::out(flux_upJac, nlv, jacobians);

        // Scratch per g-point: per-angle work space, per-g-point fluxes when
        // integrating, per-g-point Jacobians.
        const std::size_t per_gpt = sizeof(Float)*nlv *
            ((nmus > 1 ? 2 : 0) + (broadband ? 2 : 0) + (jacobians ? 1 : 0));
        const int chunk = rrc::gpt_chunk(ngpt, per_gpt);
        rrc::Scratch<Float> work_up(nmus > 1 ? nlv*sz(chunk) : 0), work_dn(nmus > 1 ? nlv*sz(chunk) : 0);
        rrc::Scratch<Float> gpt_up(broadband ? nlv*sz(chunk) : 0), gpt_dn(broadband ? nlv*sz(chunk) : 0);
        rrc::Scratch<Float> gpt_jac(jacobians ? nlv*sz(chunk) : 0);

        Lw_noscat_args a;
        a.ncol = ncol; a.nlay = nlay; a.nmus = nmus; a.ngpt = ngpt;
        a.top_at_1 = is_true(top_at_1); a.do_rescaling = rescaling; a.do_jacobians = jacobians;
        a.stash_trans = sizeof(Float) == 8 && rrc::fp64_is_slow();
        a.Ds = Ds_d; a.weights = w_d;
        a.tau        = field<const Float>(tau_d, ncol, nlay);
        a.lay_source = field<const Float>(lay_d, ncol, nlay);
        a.lev_source = field<const Float>(lev_d, ncol, nlay+1);
        a.ssa        = field<const Float>(ssa_d, ncol, nlay);
        a.g          = field<const Float>(g_d,   ncol, nlay);
        a.sfc_emis   = field<const Float>(emis_d, ncol, 1);
        a.sfc_src    = field<const Float>(ssrc_d, ncol, 1);
        a.inc_flux   = field<const Float>(inc_d,  ncol, 1);
        a.sfc_srcJac = field<const Float>(sjac_d, ncol, 1);

        for (int g0=0; g0<ngpt; g0+=chunk)
        {
            const int n = (ngpt - g0) < chunk ? (ngpt - g0) : chunk;
            if (broadband)
            {
                a.flux_up = field<Float>(gpt_up, ncol, nlay+1, g0);
                a.flux_dn = field<Float>(gpt_dn, ncol, nlay+1, g0);
            }
            else
            {
                a.flux_up = field<Float>(up_d, ncol, nlay+1);
                a.flux_dn = field<Float>(dn_d, ncol, nlay+1);
            }
            a.radn_up = field<Float>(work_up, ncol, nlay+1, g0);
            a.radn_dn = field<Float>(work_dn, ncol, nlay+1, g0);
            a.jac     = field<Float>(gpt_jac, ncol, nlay+1, g0);

            lw_solver_noscat_kernel<<<RRC_LAUNCH_2D(ncol, n), 0, rrc::stream()>>>(a, g0, n);
            RRC_CHECK_LAUNCH();

            if (broadband)
            {
                gpt_sum(nlv, n, gpt_up, bbu_d, g0 > 0);
                gpt_sum(nlv, n, gpt_dn, bbd_d, g0 > 0);
            }
            if (jacobians)
                gpt_sum(nlv, n, gpt_jac, jac_d, g0 > 0);
        }
    }

    // ---------------------------------------------------------------------
    void rte_lw_solver_2stream(
            const int& ncol, const int& nlay, const int& ngpt, const Bool& top_at_1,
            const Float* tau, const Float* ssa, const Float* g,
            const Float* lay_source, const Float* lev_source,
            const Float* sfc_emis, const Float* sfc_src, const Float* inc_flux,
            Float* flux_up, Float* flux_dn)
    {
        if (ncol < 1 || nlay < 1 || ngpt < 1)
            return;
        const std::size_t nc = sz(ncol), nly = sz(nlay)*nc, nlv = sz(nlay+1)*nc, ng = sz(ngpt);
        (void)lay_source; // not used by the two-stream source function (as in the Fortran)

        auto tau_d  = rrc::in(tau, nly*ng);
        auto ssa_d  = rrc::in(ssa, nly*ng);
        auto g_d    = rrc::in(g,   nly*ng);
        auto lev_d  = rrc::in(lev_source, nlv*ng);
        auto emis_d = rrc::in(sfc_emis, nc*ng);
        auto ssrc_d = rrc::in(sfc_src, nc*ng);
        auto inc_d  = rrc::in(inc_flux, nc*ng);
        auto up_d   = rrc::out(flux_up, nlv*ng);
        auto dn_d   = rrc::out(flux_dn, nlv*ng);

        Lw_2str_args a;
        a.ncol = ncol; a.nlay = nlay; a.top_at_1 = is_true(top_at_1);
        a.tau        = field<const Float>(tau_d, ncol, nlay);
        a.ssa        = field<const Float>(ssa_d, ncol, nlay);
        a.g          = field<const Float>(g_d,   ncol, nlay);
        a.lev_source = field<const Float>(lev_d, ncol, nlay+1);
        a.sfc_emis   = field<const Float>(emis_d, ncol, 1);
        a.sfc_src    = field<const Float>(ssrc_d, ncol, 1);
        a.inc_flux   = field<const Float>(inc_d,  ncol, 1);
        a.flux_up    = field<Float>(up_d, ncol, nlay+1);
        a.flux_dn    = field<Float>(dn_d, ncol, nlay+1);

        lw_solver_2stream_kernel<<<RRC_LAUNCH_2D(ncol, ngpt), 0, rrc::stream()>>>(a, ngpt);
        RRC_CHECK_LAUNCH();
    }

    // ---------------------------------------------------------------------
    void rte_sw_solver_noscat(
            const int& ncol, const int& nlay, const int& ngpt, const Bool& top_at_1,
            const Float* tau, const Float* mu0, const Float* inc_flux_dir, Float* flux_dir)
    {
        if (ncol < 1 || nlay < 1 || ngpt < 1)
            return;
        const std::size_t nc = sz(ncol), nly = sz(nlay)*nc, nlv = sz(nlay+1)*nc, ng = sz(ngpt);

        auto tau_d = rrc::in(tau, nly*ng);
        auto mu0_d = rrc::in(mu0, nly);
        auto inc_d = rrc::in(inc_flux_dir, nc*ng);
        auto dir_d = rrc::out(flux_dir, nlv*ng);

        sw_solver_noscat_kernel<<<RRC_LAUNCH_2D(ncol, ngpt), 0, rrc::stream()>>>(
                ncol, nlay, ngpt, is_true(top_at_1),
                field<const Float>(tau_d, ncol, nlay), mu0_d,
                field<const Float>(inc_d, ncol, 1), field<Float>(dir_d, ncol, nlay+1));
        RRC_CHECK_LAUNCH();
    }

    // ---------------------------------------------------------------------
    void rte_sw_solver_2stream(
            const int& ncol, const int& nlay, const int& ngpt, const Bool& top_at_1,
            const Float* tau, const Float* ssa, const Float* g, const Float* mu0,
            const Float* sfc_alb_dir, const Float* sfc_alb_dif, const Float* inc_flux_dir,
            Float* flux_up, Float* flux_dn, Float* flux_dir,
            const Bool& has_dif_bc, const Float* inc_flux_dif,
            const Bool& do_broadband, Float* broadband_up, Float* broadband_dn, Float* broadband_dir)
    {
        if (ncol < 1 || nlay < 1 || ngpt < 1)
            return;
        const bool broadband = is_true(do_broadband);
        const bool dif_bc = is_true(has_dif_bc);
        const std::size_t nc = sz(ncol), nly = sz(nlay)*nc, nlv = sz(nlay+1)*nc, ng = sz(ngpt);

        auto tau_d  = rrc::in(tau, nly*ng);
        auto ssa_d  = rrc::in(ssa, nly*ng);
        auto g_d    = rrc::in(g,   nly*ng);
        auto mu0_d  = rrc::in(mu0, nly);
        auto adir_d = rrc::in(sfc_alb_dir, nc*ng);
        auto adif_d = rrc::in(sfc_alb_dif, nc*ng);
        auto idir_d = rrc::in(inc_flux_dir, nc*ng);
        auto idif_d = rrc::in(inc_flux_dif, nc*ng, dif_bc);
        // In broadband mode the frontend passes one decoy array for all three
        // spectral fluxes, and vice versa: only map what is used.
        auto up_d   = rrc::out(flux_up,  nlv*ng, !broadband);
        auto dn_d   = rrc::out(flux_dn,  nlv*ng, !broadband);
        auto dir_d  = rrc::out(flux_dir, nlv*ng, !broadband);
        auto bbu_d  = rrc::out(broadband_up,  nlv, broadband);
        auto bbd_d  = rrc::out(broadband_dn,  nlv, broadband);
        auto bbr_d  = rrc::out(broadband_dir, nlv, broadband);

        const std::size_t per_gpt = sizeof(Float)*(4*nly + (broadband ? 3*nlv : 0));
        const int chunk = rrc::gpt_chunk(ngpt, per_gpt);
        rrc::Scratch<Float> Rdif(nly*sz(chunk)), Tdif(nly*sz(chunk)), src_dn(nly*sz(chunk)), src_up(nly*sz(chunk));
        rrc::Scratch<Float> gpt_up (broadband ? nlv*sz(chunk) : 0);
        rrc::Scratch<Float> gpt_dn (broadband ? nlv*sz(chunk) : 0);
        rrc::Scratch<Float> gpt_dir(broadband ? nlv*sz(chunk) : 0);

        Sw_2str_args a;
        a.ncol = ncol; a.nlay = nlay; a.top_at_1 = is_true(top_at_1); a.has_dif_bc = dif_bc;
        a.tau = field<const Float>(tau_d, ncol, nlay);
        a.ssa = field<const Float>(ssa_d, ncol, nlay);
        a.g   = field<const Float>(g_d,   ncol, nlay);
        a.mu0 = mu0_d;
        a.sfc_alb_dir  = field<const Float>(adir_d, ncol, 1);
        a.sfc_alb_dif  = field<const Float>(adif_d, ncol, 1);
        a.inc_flux_dir = field<const Float>(idir_d, ncol, 1);
        a.inc_flux_dif = field<const Float>(idif_d, ncol, 1);

        for (int g0=0; g0<ngpt; g0+=chunk)
        {
            const int n = (ngpt - g0) < chunk ? (ngpt - g0) : chunk;
            if (broadband)
            {
                a.flux_up  = field<Float>(gpt_up,  ncol, nlay+1, g0);
                a.flux_dn  = field<Float>(gpt_dn,  ncol, nlay+1, g0);
                a.flux_dir = field<Float>(gpt_dir, ncol, nlay+1, g0);
            }
            else
            {
                a.flux_up  = field<Float>(up_d,  ncol, nlay+1);
                a.flux_dn  = field<Float>(dn_d,  ncol, nlay+1);
                a.flux_dir = field<Float>(dir_d, ncol, nlay+1);
            }
            a.Rdif   = field<Float>(Rdif,   ncol, nlay, g0);
            a.Tdif   = field<Float>(Tdif,   ncol, nlay, g0);
            a.src_dn = field<Float>(src_dn, ncol, nlay, g0);
            a.src_up = field<Float>(src_up, ncol, nlay, g0);

            sw_solver_2stream_kernel<<<RRC_LAUNCH_2D(ncol, n), 0, rrc::stream()>>>(a, g0, n);
            RRC_CHECK_LAUNCH();

            if (broadband)
            {
                gpt_sum(nlv, n, gpt_up,  bbu_d, g0 > 0);
                gpt_sum(nlv, n, gpt_dn,  bbd_d, g0 > 0);
                gpt_sum(nlv, n, gpt_dir, bbr_d, g0 > 0);
            }
        }
    }
}
