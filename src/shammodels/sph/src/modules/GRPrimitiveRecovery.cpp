// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file GRPrimitiveRecovery.cpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Implements the GRPrimitiveRecovery module, recovering the primitive variables of
 * relativistic SPH in a fixed space-time from the conserved ones (entropy variant).
 */

#include "shambase/exception.hpp"
#include "shambase/stacktrace.hpp"
#include "shambase/string.hpp"
#include "shamalgs/collective/reduction.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shamcomm/logs.hpp"
#include "shamcomm/worldInfo.hpp"
#include "shammodels/sph/modules/GRPrimitiveRecovery.hpp"
#include "shamphys/grhydro/primitive_recovery.hpp"
#include "shamphys/metrics.hpp"
#include "shamrock/patch/PatchDataField.hpp"
#include "shamsys/NodeInstance.hpp"
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace shammodels::sph::modules;

namespace {

    /// Layout of the per-patch failure counters filled by the recovery kernel
    struct FailureCounters {
        /// number of particles with RecoveryStatus::InvalidInput (or any status other than Ok
        /// and NotConverged)
        static constexpr u32 n_invalid = 0;
        /// number of particles with RecoveryStatus::NotConverged
        static constexpr u32 n_not_converged = 1;
        /// lowest index of a particle with invalid input (no_particle if none)
        static constexpr u32 first_invalid = 2;
        /// lowest index of a particle that did not converge (no_particle if none)
        static constexpr u32 first_not_converged = 3;
        /// number of counters
        static constexpr u32 size = 4;
        /// marker for "no particle"
        static constexpr u32 no_particle = std::numeric_limits<u32>::max();
    };

    /// Read element `idx` of a span (nvar = 1) back to the host, for error messages
    template<class T>
    T read_one(const shamrock::PatchDataFieldSpanPointer<T> &span, u32 idx) {
        u32 i = span.start + idx;
        return span.field_ref.get_buf().copy_to_stdvec_idx_range(i, i + 1)[0];
    }

} // namespace

template<class Tvec, class Metric>
void GRPrimitiveRecovery<Tvec, Metric>::_impl_evaluate_internal() {
    StackEntry stack_loc{};

    using FC = FailureCounters;

    auto edges = get_edges();

    auto &thread_counts = edges.sizes.indexes;

    edges.positions.check_sizes(thread_counts);
    edges.rhostar.check_sizes(thread_counts);
    edges.mom.check_sizes(thread_counts);
    edges.entropy.check_sizes(thread_counts);
    edges.uint.check_sizes(thread_counts);
    edges.vxyz.check_sizes(thread_counts);
    edges.rho.check_sizes(thread_counts);
    edges.pressure.check_sizes(thread_counts);
    edges.enthalpy.check_sizes(thread_counts);
    edges.lorentz.check_sizes(thread_counts);
    edges.soundspeed.check_sizes(thread_counts);

    auto &positions  = edges.positions.get_spans();
    auto &rhostar    = edges.rhostar.get_spans();
    auto &mom        = edges.mom.get_spans();
    auto &entropy    = edges.entropy.get_spans();
    auto &uint       = edges.uint.get_spans();
    auto &vxyz       = edges.vxyz.get_spans();
    auto &rho        = edges.rho.get_spans();
    auto &pressure   = edges.pressure.get_spans();
    auto &enthalpy   = edges.enthalpy.get_spans();
    auto &lorentz    = edges.lorentz.get_spans();
    auto &soundspeed = edges.soundspeed.get_spans();

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    // a few counters per patch instead of a status per particle
    auto counters = thread_counts.template map<sham::DeviceBuffer<u32>>([&](u64, u32) {
        sham::DeviceBuffer<u32> buf(FC::size, dev_sched);
        buf.copy_from_stdvec({0, 0, FC::no_particle, FC::no_particle});
        return buf;
    });

    sham::distributed_data_kernel_call(
        dev_sched,
        sham::DDMultiRef{positions, rhostar, mom, entropy},
        sham::DDMultiRef{uint, vxyz, rho, pressure, enthalpy, lorentz, soundspeed, counters},
        thread_counts,
        [metric   = this->metric,
         gamma_ad = this->gamma_ad,
         tol      = this->tol,
         max_iter = this->max_iter](
            u32 id_a,
            const Tvec *__restrict r,
            const Tscal *__restrict rhostar_a,
            const Tvec *__restrict mom_a,
            const Tscal *__restrict K,
            Tscal *__restrict u,
            Tvec *__restrict v,
            Tscal *__restrict rho_a,
            Tscal *__restrict P,
            Tscal *__restrict w,
            Tscal *__restrict gam,
            Tscal *__restrict cs,
            u32 *__restrict fail) {
            using namespace shamphys;

            auto d   = metrics::decompose_3p1(metric, r[id_a]);
            auto res = grhydro::cons2prim(
                d, rhostar_a[id_a], mom_a[id_a], K[id_a], gamma_ad, u[id_a], tol, max_iter);

            const auto &prim = res.prim;

            u[id_a]     = prim.u;
            v[id_a]     = prim.vel;
            rho_a[id_a] = prim.rho;
            P[id_a]     = prim.pressure;
            w[id_a]     = prim.enthalpy;
            gam[id_a]   = prim.lorentz;
            // on InvalidInput the primitives are zero, and c_s^2 = 0/0: write 0 instead of NaN
            cs[id_a] = (prim.rho > 0) ? sycl::sqrt(
                                            grhydro::soundspeed_sq(
                                                gamma_ad, prim.pressure, prim.rho, prim.enthalpy))
                                      : Tscal(0);

            if (res.status != grhydro::RecoveryStatus::Ok) {
                // integer atomics: the final counts and minima do not depend on the order of
                // the threads, so the result stays deterministic
                bool not_conv = res.status == grhydro::RecoveryStatus::NotConverged;
                u32 i_count   = not_conv ? FC::n_not_converged : FC::n_invalid;
                u32 i_first   = not_conv ? FC::first_not_converged : FC::first_invalid;

                using atomic_u32 = sycl::atomic_ref<
                    u32,
                    sycl::memory_order_relaxed,
                    sycl::memory_scope_device,
                    sycl::access::address_space::global_space>;
                atomic_u32(fail[i_count]).fetch_add(1_u32);
                atomic_u32(fail[i_first]).fetch_min(id_a);
            }
        });

    // gather the counters (one small copy per patch), then sum them over the ranks
    u64 loc_invalid = 0, loc_not_conv = 0;
    std::string loc_invalid_msg, loc_not_conv_msg;

    auto describe = [&](u64 patch_id, u32 idx) {
        return sham::format(
            "\n  rank {}, patch {}, particle {}: x = {}, rho* = {}, p_i = {}, K = {}",
            shamcomm::world_rank(),
            patch_id,
            idx,
            read_one(positions.get(patch_id), idx),
            read_one(rhostar.get(patch_id), idx),
            read_one(mom.get(patch_id), idx),
            read_one(entropy.get(patch_id), idx));
    };

    counters.for_each([&](u64 patch_id, sham::DeviceBuffer<u32> &buf) {
        std::vector<u32> c = buf.copy_to_stdvec();
        loc_invalid += c[FC::n_invalid];
        loc_not_conv += c[FC::n_not_converged];
        if (c[FC::n_invalid] > 0 && loc_invalid_msg.empty()) {
            loc_invalid_msg = describe(patch_id, c[FC::first_invalid]);
        }
        if (c[FC::n_not_converged] > 0 && loc_not_conv_msg.empty()) {
            loc_not_conv_msg = describe(patch_id, c[FC::first_not_converged]);
        }
    });

    // every rank gets the same totals, so every rank takes the same branch below (no rank is
    // left waiting in a collective while another one throws)
    u64 tot_invalid  = shamalgs::collective::allreduce_sum(loc_invalid);
    u64 tot_not_conv = shamalgs::collective::allreduce_sum(loc_not_conv);

    if (tot_invalid > 0) {
        if (!loc_invalid_msg.empty()) {
            logger::warn_ln(
                "GRPrimitiveRecovery",
                sham::format(
                    "{} particle(s) with unphysical conserved variables ({} on all ranks); their "
                    "primitives are set to zero. First on this rank:{}",
                    loc_invalid,
                    tot_invalid,
                    loc_invalid_msg));
        }
    }

    if (tot_not_conv > 0) {
        if (!loc_not_conv_msg.empty()) {
            logger::err_ln(
                "GRPrimitiveRecovery",
                sham::format(
                    "{} particle(s) did not converge on this rank. First:{}",
                    loc_not_conv,
                    loc_not_conv_msg));
        }
        shambase::throw_with_loc<std::runtime_error>(sham::format(
            "GRPrimitiveRecovery: the primitive recovery did not converge for {} particle(s) "
            "on all ranks (tol = {}, max_iter = {})",
            tot_not_conv,
            tol,
            max_iter));
    }
}

template<class Tvec, class Metric>
std::string GRPrimitiveRecovery<Tvec, Metric>::_impl_get_tex() const {
    std::string tex = R"tex(
            GR primitive recovery (entropy variant, Liptai \& Price 2019, Appendix B)

            With $(\alpha, \beta^i, \gamma_{ij})$ the 3+1 decomposition of the metric at the
            particle position, $s = \gamma^{ij} p_i p_j$, $D = \rho^* / \sqrt{\gamma}$ and
            $\xi = w - 1$, solve
            \begin{align}
            \Gamma(\xi) &= \sqrt{1 + s / (1 + \xi)^2}, \qquad \rho(\xi) = D / \Gamma(\xi) \\
            f(\xi) &= \frac{\gamma_{\rm ad}}{\gamma_{\rm ad} - 1} K \rho(\xi)^{\gamma_{\rm ad} - 1} - \xi = 0
            \end{align}
            by Newton-Raphson bracketed by bisection on $[0, \xi_{\max}]$, starting from
            $\xi_0 = \gamma_{\rm ad} u$, until $|\xi_{n+1} - \xi_n| \le \epsilon\, \xi_{n+1}$. Then
            \begin{align}
            u &= \xi / \gamma_{\rm ad}, \qquad P = (\gamma_{\rm ad} - 1) \rho u,
            \qquad c_s^2 = \frac{\gamma_{\rm ad} P}{\rho w} \\
            v^i &= \frac{\alpha \gamma^{ij} p_j}{w \Gamma} - \beta^i
            \end{align}

            where:
            \begin{itemize}
            \item $\gamma_{\rm ad} = {gamma_ad}$ is the adiabatic index
            \item $\epsilon = {tol}$ is the relative tolerance, with at most {max_iter} iterations
            \end{itemize}

            Input: ${sizes}$, ${positions}$, ${rhostar}$, ${mom}$, ${entropy}$
            Input/Output: ${uint}$ (initial guess in, recovered value out)
            Output: ${vxyz}$, ${rho}$, ${pressure}$, ${enthalpy}$, ${lorentz}$, ${soundspeed}$

            Unphysical input: warning, primitives set to zero. No convergence after {max_iter}
            iterations: error.
        )tex";

    replace_edges_tex_symbols(tex);

    shambase::replace_all(tex, "{gamma_ad}", sham::format("{}", gamma_ad));
    shambase::replace_all(tex, "{tol}", sham::format("{}", tol));
    shambase::replace_all(tex, "{max_iter}", sham::format("{}", max_iter));

    return tex;
}

template class shammodels::sph::modules::
    GRPrimitiveRecovery<f64_3, shamphys::metrics::Minkowski<f64>>;
template class shammodels::sph::modules::
    GRPrimitiveRecovery<f64_3, shamphys::metrics::SchwarzschildCartesian<f64>>;
template class shammodels::sph::modules::
    GRPrimitiveRecovery<f64_3, shamphys::metrics::KerrBLCartesian<f64>>;
