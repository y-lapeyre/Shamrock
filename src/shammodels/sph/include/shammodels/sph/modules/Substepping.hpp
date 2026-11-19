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
 * @file Substepping.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Solver graph nodes of the substepping of the external forces (RESPA).
 *
 * Implements the building blocks of the hybrid leapfrog of Liptai & Price (2019, MNRAS 485, 819,
 * Sec. 6.3, eqs. 78-85). In the Newtonian limit (v = p and external forces depending only on the
 * position) every step of the scheme is explicit and it reduces to the external force
 * substepping of Phantom (Price et al. 2018, Sec. 2.3.3). Velocity dependent external forces
 * (Lense-Thirring, velocity dissipation) make the first kick of each substep implicit (eq. 79),
 * which is solved with the fixed point iteration of Sec. 6.3.1 (eqs. 86, 87 and 90).
 */

#include "shambase/exception.hpp"
#include "shambase/numeric_limits.hpp"
#include "shambase/stacktrace.hpp"
#include "shamalgs/collective/reduction.hpp"
#include "shamalgs/primitives/reduction.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/math.hpp"
#include "shamrock/solvergraph/Field.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsys/NodeInstance.hpp"
#include <limits>
#include <memory>
#include <string>

namespace shammodels::sph::modules {

    /**
     * @brief Global minimum over all the particles of the field computed per particle by `fct`.
     *
     * The minimum is exact, so the result does not depend on the reduction order.
     */
    template<class Tscal, class Fct>
    inline Tscal substep_global_min(
        const shambase::DistributedData<u32> &sizes, Fct &&fill_patch, Tscal init) {

        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

        Tscal rank_min = init;
        sizes.for_each([&](u64 id_patch, const u32 &cnt) {
            if (cnt == 0) {
                return;
            }
            sham::DeviceBuffer<Tscal> buf(cnt, dev_sched);
            fill_patch(id_patch, cnt, buf);
            rank_min = sham::min(rank_min, shamalgs::primitives::min(dev_sched, buf, 0, cnt));
        });

        return shamalgs::collective::allreduce_min(rank_min);
    }

    ////////////////////////////////////////////////////////////////////////////////////////////////
    // Number of substeps
    ////////////////////////////////////////////////////////////////////////////////////////////////

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_sph)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_cfl)                                      \
    X_RW(shamrock::solvergraph::IDataEdge<u32>, n_substeps)                                        \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext)                                          \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_half)

    /**
     * @brief Choose the number of substeps of the step.
     *
     * The SPH step is split in m equal substeps, m being the smallest integer such that
     * dt_sph / m <= dt_ext_cfl (i.e. m = ceil(dt_sph / dt_ext_cfl), the count of Liptai & Price
     * 2019 after eq. 85). Using equal substeps lands exactly on the end of the step, and m only
     * depends on synchronized values, hence is identical on every rank.
     *
     * A zero SPH step (e.g. the first step of a simulation) gives a single zero length substep,
     * which still evaluates the external forces and their CFL.
     */
    template<class Tscal>
    class SubstepComputeCount : public shamrock::solvergraph::INode {

        u32 max_substeps;

        public:
        SubstepComputeCount(u32 max_substeps) : max_substeps(max_substeps) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            Tscal dt_sph     = edges.dt_sph.data;
            Tscal dt_ext_cfl = edges.dt_ext_cfl.data;

            u32 m = 1;

            // the negation also catches a NaN dt_ext_cfl
            if (dt_sph > 0 && !(dt_ext_cfl >= dt_sph)) {

                if (!(dt_ext_cfl > 0)) {
                    shambase::throw_with_loc<std::runtime_error>(sham::format(
                        "invalid external force timestep: dt_ext_cfl = {} (dt_sph = {})",
                        dt_ext_cfl,
                        dt_sph));
                }

                Tscal ratio = dt_sph / dt_ext_cfl;

                if (!(ratio <= Tscal(max_substeps))) {
                    shambase::throw_with_loc<std::runtime_error>(sham::format(
                        "the substepping would require {} substeps, over the maximum of {} "
                        "(dt_sph = {}, dt_ext_cfl = {})",
                        ratio,
                        max_substeps,
                        dt_sph,
                        dt_ext_cfl));
                }

                m = sham::max(u32(1), u32(sycl::ceil(ratio)));
            }

            edges.n_substeps.data  = m;
            edges.dt_ext.data      = dt_sph / Tscal(m);
            edges.dt_ext_half.data = edges.dt_ext.data / 2;
        }

        inline virtual std::string _impl_get_label() const { return "SubstepComputeCount"; }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Number of substeps

                \begin{align}
                {n_substeps} &= \max\left(1, \left\lceil \frac{{dt_sph}}{{dt_ext_cfl}} \right\rceil\right) \\
                {dt_ext} &= {dt_sph} / {n_substeps} \\
                {dt_ext_half} &= {dt_ext} / 2
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }
    };

#undef NODE_EDGES

    ////////////////////////////////////////////////////////////////////////////////////////////////
    // External force CFL
    ////////////////////////////////////////////////////////////////////////////////////////////////

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, C_force)                                         \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, hpart)                                          \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, accel)                                           \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_cfl)

    /**
     * @brief External force CFL (Liptai & Price 2019 eq. 95).
     *
     * dt_ext_cfl = min(dt_ext_cfl, min_a C_force sqrt(h_a / |a_ext,a|)), the minimum being taken
     * over the particles of every rank. The previous value of dt_ext_cfl is kept in the minimum
     * so that the node can accumulate the minimum over several evaluations (e.g. over the
     * substeps of a step).
     */
    template<class Tvec>
    class SubstepUpdateDtExt : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        SubstepUpdateDtExt() = default;

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            edges.hpart.check_sizes(edges.part_counts.indexes);
            edges.accel.check_sizes(edges.part_counts.indexes);

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
            Tscal C_force  = edges.C_force.data;

            auto &hpart_spans = edges.hpart.get_spans();
            auto &accel_spans = edges.accel.get_spans();

            Tscal dt_min = substep_global_min<Tscal>(
                edges.part_counts.indexes,
                [&](u64 id_patch, u32 cnt, sham::DeviceBuffer<Tscal> &buf) {
                    sham::kernel_call(
                        dev_sched->get_queue(),
                        sham::MultiRef{hpart_spans.get(id_patch), accel_spans.get(id_patch)},
                        sham::MultiRef{buf},
                        cnt,
                        [C_force](
                            u32 id_a,
                            const Tscal *__restrict hpart,
                            const Tvec *__restrict accel,
                            Tscal *__restrict dt) {
                            // |a| = 0 gives an infinite timestep
                            dt[id_a]
                                = C_force * sycl::sqrt(hpart[id_a] / sycl::length(accel[id_a]));
                        });
                },
                shambase::get_infty<Tscal>());

            edges.dt_ext_cfl.data = sham::min(edges.dt_ext_cfl.data, dt_min);
        }

        inline virtual std::string _impl_get_label() const { return "SubstepUpdateDtExt"; }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                External force CFL

                \begin{align}
                {dt_ext_cfl} &= \min\left({dt_ext_cfl}, \min_a {C_force} \sqrt{\frac{{hpart}_a}{\vert {accel}_a \vert}}\right)
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }
    };

#undef NODE_EDGES

    ////////////////////////////////////////////////////////////////////////////////////////////////
    // Kick with the external accelerations
    ////////////////////////////////////////////////////////////////////////////////////////////////

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_half)                                         \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, accel_ext)                                       \
    X_RW(shamrock::solvergraph::IFieldSpan<Tvec>, velocities)                                      \
    X_RW(shamrock::solvergraph::Field<Tvec>, v_iter)                                               \
    X_RW(shamrock::solvergraph::Field<Tvec>, accel_tot)                                            \
    X_RW(shamrock::solvergraph::IDataEdge<u32>, iter_count)

    /**
     * @brief Half kick with the external accelerations, including the velocity dependent ones.
     *
     * The accelerations are a = accel_ext(x) + a_v(x, v), where accel_ext holds the velocity
     * independent part (already evaluated at the current positions) and a_v is added onto
     * `accel_tot` by the `add_forces_dep_v` node, evaluated with the velocities `v_iter`.
     *
     * - explicit mode (Liptai & Price 2019 eq. 83): v <- v + dt_half a(x, v)
     * - implicit mode (eq. 79): v <- v~ with v~ = v + dt_half a(x, v~), solved by the fixed point
     *   iteration of eqs. 86-87, v^{k+1} = v + dt_half a(x, v^k) starting from v^0 = v, until
     *   max_a |v^{k+1}_a - v^k_a| / |v^{k+1}_a| <= tol (eq. 90).
     *
     * The convergence check is a global maximum (exact), so every rank does the same number of
     * iterations and the result does not depend on the number of ranks. `iter_count` holds the
     * number of iterations of the last implicit evaluation (the explicit mode does not touch it).
     */
    template<class Tvec>
    class SubstepKickExt : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        std::shared_ptr<shamrock::solvergraph::INode> add_forces_dep_v;
        bool implicit;
        Tscal tol;
        u32 max_iter;

        public:
        /**
         * @param add_forces_dep_v node adding the velocity dependent accelerations evaluated with
         * `v_iter` onto `accel_tot`
         * @param implicit whether to solve the implicit kick (eq. 79) or do an explicit one
         * (eq. 83)
         * @param tol relative tolerance of the implicit kick
         * @param max_iter maximum iteration count of the implicit kick (throws above)
         */
        SubstepKickExt(
            std::shared_ptr<shamrock::solvergraph::INode> add_forces_dep_v,
            bool implicit,
            Tscal tol,
            u32 max_iter)
            : add_forces_dep_v(std::move(add_forces_dep_v)), implicit(implicit), tol(tol),
              max_iter(max_iter) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            auto &sizes = edges.part_counts.indexes;

            edges.accel_ext.check_sizes(sizes);
            edges.velocities.check_sizes(sizes);
            edges.v_iter.ensure_sizes(sizes);
            edges.accel_tot.ensure_sizes(sizes);

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
            Tscal hdt      = edges.dt_half.data;

            // v_iter = v
            sham::distributed_data_kernel_call(
                dev_sched,
                sham::DDMultiRef{edges.velocities.get_spans()},
                sham::DDMultiRef{edges.v_iter.get_spans()},
                sizes,
                [](u32 i, const Tvec *__restrict v, Tvec *__restrict v_iter) {
                    v_iter[i] = v[i];
                });

            // accel_tot = accel_ext + a_v(x, v_iter)
            auto eval_accel = [&]() {
                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{edges.accel_ext.get_spans()},
                    sham::DDMultiRef{edges.accel_tot.get_spans()},
                    sizes,
                    [](u32 i, const Tvec *__restrict a_ext, Tvec *__restrict a_tot) {
                        a_tot[i] = a_ext[i];
                    });
                if (add_forces_dep_v) {
                    add_forces_dep_v->evaluate();
                }
            };

            if (!implicit) {
                eval_accel();
                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{edges.accel_tot.get_spans()},
                    sham::DDMultiRef{edges.velocities.get_spans()},
                    sizes,
                    [hdt](u32 i, const Tvec *__restrict a_tot, Tvec *__restrict v) {
                        v[i] = v[i] + hdt * a_tot[i];
                    });
                // iter_count is left untouched, it reports the implicit kicks
                return;
            }

            auto &v_spans      = edges.velocities.get_spans();
            auto &v_iter_spans = edges.v_iter.get_spans();
            auto &a_tot_spans  = edges.accel_tot.get_spans();

            // smallest positive normal value, avoids 0/0 for particles at rest
            const Tscal tiny = std::numeric_limits<Tscal>::min();

            u32 iter = 0;
            for (;;) {
                eval_accel();

                // v^{k+1} = v + hdt a(x, v^k), returns the global max of the squared relative
                // change |v^{k+1} - v^k|^2 / |v^{k+1}|^2 (minus sign to reuse the min reduction)
                Tscal neg_err = substep_global_min<Tscal>(
                    sizes,
                    [&](u64 id_patch, u32 cnt, sham::DeviceBuffer<Tscal> &buf) {
                        sham::kernel_call(
                            dev_sched->get_queue(),
                            sham::MultiRef{v_spans.get(id_patch), a_tot_spans.get(id_patch)},
                            sham::MultiRef{v_iter_spans.get(id_patch), buf},
                            cnt,
                            [hdt, tiny](
                                u32 i,
                                const Tvec *__restrict v,
                                const Tvec *__restrict a_tot,
                                Tvec *__restrict v_iter,
                                Tscal *__restrict neg_err) {
                                Tvec v_new = v[i] + hdt * a_tot[i];
                                Tvec dv    = v_new - v_iter[i];

                                Tscal norm2 = sham::max(sycl::dot(v_new, v_new), tiny);

                                neg_err[i] = -sycl::dot(dv, dv) / norm2;
                                v_iter[i]  = v_new;
                            });
                    },
                    Tscal{0});

                iter++;

                // the first iterate is the prediction of eq. 86, the error of eq. 90 is
                // defined between two successive iterates
                if (iter > 1 && -neg_err <= tol * tol) {
                    break;
                }

                if (iter >= max_iter) {
                    shambase::throw_with_loc<std::runtime_error>(sham::format(
                        "the implicit kick of the external forces did not converge in {} "
                        "iterations (relative error = {}, tolerance = {}), the external force "
                        "timestep is probably too large",
                        iter,
                        sycl::sqrt(-neg_err),
                        tol));
                }
            }

            // v = v_iter
            sham::distributed_data_kernel_call(
                dev_sched,
                sham::DDMultiRef{edges.v_iter.get_spans()},
                sham::DDMultiRef{edges.velocities.get_spans()},
                sizes,
                [](u32 i, const Tvec *__restrict v_iter, Tvec *__restrict v) {
                    v[i] = v_iter[i];
                });

            edges.iter_count.data = iter;
        }

        inline virtual std::string _impl_get_label() const {
            return implicit ? "SubstepKickExt (implicit)" : "SubstepKickExt (explicit)";
        }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = implicit ? R"tex(
                Implicit half kick with the external accelerations

                \begin{align}
                {v_iter}^{0} &= {velocities} \\
                {v_iter}^{k+1} &= {velocities} + {dt_half} \left({accel_ext} + {\bf a}_v({v_iter}^{k})\right)
                    \quad \text{until} \quad \max_a \frac{\vert {v_iter}^{k+1}_a - {v_iter}^{k}_a \vert}{\vert {v_iter}^{k+1}_a \vert} \leq \epsilon \\
                {velocities} &\leftarrow {v_iter}
                \end{align}
            )tex"
                                       : R"tex(
                Explicit half kick with the external accelerations

                \begin{align}
                {velocities} &\leftarrow {velocities} + {dt_half} \left({accel_ext} + {\bf a}_v({velocities})\right)
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }
    };

#undef NODE_EDGES

} // namespace shammodels::sph::modules
