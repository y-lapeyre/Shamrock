// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#pragma once

/**
 * @file GRPrimitiveRecovery.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Declares the GRPrimitiveRecovery module, recovering the primitive variables of
 * relativistic SPH in a fixed space-time from the conserved ones (entropy variant).
 *
 * Per-particle wrapper around shamphys::grhydro::cons2prim, the metric being evaluated at the
 * particle position inside the kernel.
 */

#include "shambackends/vec.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include <memory>

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, positions)                                       \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, rhostar)                                        \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, mom)                                             \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, entropy)                                        \
                                                                                                   \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, uint)                                           \
    X_RW(shamrock::solvergraph::IFieldSpan<Tvec>, vxyz)                                            \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, rho)                                            \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, pressure)                                       \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, enthalpy)                                       \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, lorentz)                                        \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, soundspeed)

namespace shammodels::sph::modules {

    /**
     * @brief Conserved to primitive variables of relativistic SPH
     *
     * Inputs: the conserved density $ \rho^*$ (from the density summation), the covariant
     * momentum $ p_i $ and the entropy variable $ K $. uint is read as the initial guess
     * of $ u $ (typically its value at the previous step) and overwritten by the recovered
     * value.
     *
     * Failures are counted in the kernel (integer atomics on a few counters per patch, no
     * per-particle field), then summed over the ranks:
     * - unphysical input (shamphys::grhydro::RecoveryStatus::InvalidInput, e.g. $ \rho^* \le 0
     *   $, $ K < 0 $, NaN): a warning; the primitives of those particles are zero (finite);
     * - iteration cap reached (RecoveryStatus::NotConverged): an exception, thrown on every rank.
     * Both messages give the conserved state of the first failed particle of each rank.
     * cons2prim() never returns RecoveryStatus::Superluminal (the recovered velocity is timelike
     * by construction), so that case can only arise from prim2cons() on the initial conditions.
     *
     * @tparam Tvec position vector type
     * @tparam Metric space-time metric (shamphys::metrics::Minkowski, SchwarzschildCartesian,
     * KerrBLCartesian), copied into the kernel
     */
    template<class Tvec, class Metric>
    class GRPrimitiveRecovery : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        Metric metric;
        Tscal gamma_ad;
        Tscal tol;
        u32 max_iter;

        public:
        /**
         * @param metric space-time metric
         * @param gamma_ad adiabatic index, $ 1 < \gamma \le 2 $
         * @param tol relative tolerance on $ \xi = w - 1 $
         * @param max_iter iteration cap of the Newton-Raphson / bisection solve
         */
        GRPrimitiveRecovery(
            Metric metric, Tscal gamma_ad, Tscal tol = Tscal(1e-12), u32 max_iter = 100)
            : metric(metric), gamma_ad(gamma_ad), tol(tol), max_iter(max_iter) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "GRPrimitiveRecovery"; };

        virtual std::string _impl_get_tex() const;
    };
} // namespace shammodels::sph::modules

#undef NODE_EDGES
