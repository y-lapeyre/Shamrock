// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shamcomm/logs.hpp"
#include "shammodels/sph/modules/GRPrimitiveRecovery.hpp"
#include "shamphys/grhydro/primitive_recovery.hpp"
#include "shamphys/metrics.hpp"
#include "shamrock/solvergraph/Field.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamtest/shamtest.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

NEW_TEST(Unittest, "shammodels/sph/modules/GRPrimitiveRecovery", 1) {
    using Tvec  = f64_3;
    using Tscal = f64;
    using namespace shamrock;
    using namespace shammodels::sph::modules;
    namespace gr  = shamphys::metrics;
    namespace grh = shamphys::grhydro;

    using Metric = gr::KerrBLCartesian<Tscal>;
    Metric kerr{.M = 1., .a = 0.9};
    const Tscal gamma_ad = 5. / 3.;

    // particles outside the horizon (r_+ ~ 1.44), moving at various speeds
    std::vector<Tvec> pos_in = {{3., 1., 0.5}, {-6., 2., 1.}, {0., 0., 10.}, {20., -5., 3.}};
    std::vector<Tvec> vel_in = {{0.1, 0.2, -0.1}, {0.3, -0.2, 0.1}, {0., 0.5, 0.}, {0.2, 0., 0.}};
    std::vector<Tscal> u_in  = {1e-3, 0.1, 2., 1e-6};
    std::vector<Tscal> rhost_in = {1., 0.5, 2., 1e-3};

    const u32 N_valid = pos_in.size();
    const u32 N       = N_valid + 1; // last particle: invalid input (rho* = 0)

    std::vector<Tvec> mom_in(N);
    std::vector<Tscal> K_in(N), guess_in(N);
    std::vector<grh::ConsToPrimResult<Tscal>> ref(N);

    for (u32 i = 0; i < N_valid; i++) {
        auto d = gr::decompose_3p1(kerr, pos_in[i]);
        auto c = grh::prim2cons(d, rhost_in[i], u_in[i], vel_in[i], gamma_ad);
        REQUIRE_NAMED("prim2cons ok", c.status == grh::RecoveryStatus::Ok);
        mom_in[i]   = c.cons.mom;
        K_in[i]     = c.cons.entropy;
        guess_in[i] = u_in[i] * (1. + 1e-2);
        ref[i]      = grh::cons2prim(d, rhost_in[i], mom_in[i], K_in[i], gamma_ad, guess_in[i]);
    }

    pos_in.push_back({5., 0., 0.});
    rhost_in.push_back(0.);
    mom_in[N_valid]   = {0.1, 0., 0.};
    K_in[N_valid]     = 1.;
    guess_in[N_valid] = 1.;

    auto sizes = std::make_shared<solvergraph::Indexes<u32>>("", "");
    sizes->indexes.add_obj(0, u32{N});

    auto make_scal = [&](const char *name) {
        auto f = std::make_shared<solvergraph::Field<Tscal>>(1, name, name);
        f->ensure_sizes(sizes->indexes);
        return f;
    };
    auto make_vec = [&](const char *name) {
        auto f = std::make_shared<solvergraph::Field<Tvec>>(1, name, name);
        f->ensure_sizes(sizes->indexes);
        return f;
    };

    auto positions  = make_vec("xyz");
    auto rhostar    = make_scal("rhostar");
    auto mom        = make_vec("pmom");
    auto entropy    = make_scal("K");
    auto uint       = make_scal("u");
    auto vxyz       = make_vec("v");
    auto rho        = make_scal("rho");
    auto pressure   = make_scal("P");
    auto enthalpy   = make_scal("w");
    auto lorentz    = make_scal("Gamma");
    auto soundspeed = make_scal("cs");

    positions->get_buf(0).copy_from_stdvec(pos_in);
    rhostar->get_buf(0).copy_from_stdvec(rhost_in);
    mom->get_buf(0).copy_from_stdvec(mom_in);
    entropy->get_buf(0).copy_from_stdvec(K_in);
    uint->get_buf(0).copy_from_stdvec(guess_in);

    GRPrimitiveRecovery<Tvec, Metric> node(kerr, gamma_ad);
    node.set_edges(
        sizes,
        positions,
        rhostar,
        mom,
        entropy,
        uint,
        vxyz,
        rho,
        pressure,
        enthalpy,
        lorentz,
        soundspeed);

    // the invalid particle gives a warning, not an exception
    node.evaluate();

    auto u_out   = uint->get_buf(0).copy_to_stdvec();
    auto v_out   = vxyz->get_buf(0).copy_to_stdvec();
    auto rho_out = rho->get_buf(0).copy_to_stdvec();
    auto P_out   = pressure->get_buf(0).copy_to_stdvec();
    auto w_out   = enthalpy->get_buf(0).copy_to_stdvec();
    auto gam_out = lorentz->get_buf(0).copy_to_stdvec();
    auto cs_out  = soundspeed->get_buf(0).copy_to_stdvec();

    auto rel_err = [](Tscal a, Tscal b) {
        return std::abs(a - b) / std::max(std::abs(b), Tscal(1e-300));
    };

    Tscal err_ref  = 0; // device node vs host cons2prim
    Tscal err_true = 0; // device node vs the primitives the conserved variables were built from
    bool all_ok    = true;
    for (u32 i = 0; i < N_valid; i++) {
        const auto &h = ref[i].prim;
        all_ok        = all_ok && ref[i].status == grh::RecoveryStatus::Ok;

        Tscal cs_ref = std::sqrt(grh::soundspeed_sq(gamma_ad, h.pressure, h.rho, h.enthalpy));
        Tvec dv      = v_out[i] - h.vel;

        err_ref = std::max(
            {err_ref,
             rel_err(u_out[i], h.u),
             rel_err(rho_out[i], h.rho),
             rel_err(P_out[i], h.pressure),
             rel_err(w_out[i], h.enthalpy),
             rel_err(gam_out[i], h.lorentz),
             rel_err(cs_out[i], cs_ref),
             std::sqrt(sycl::dot(dv, dv))});

        Tvec dv_true = v_out[i] - vel_in[i];
        err_true     = std::max(
            {err_true, rel_err(u_out[i], u_in[i]), std::sqrt(sycl::dot(dv_true, dv_true))});
    }

    logger::raw_ln("GRPrimitiveRecovery: err vs host", err_ref, "err vs input", err_true);

    REQUIRE_NAMED("all particles recovered", all_ok);
    // not bitwise: the device compiler may contract operations differently (fma)
    REQUIRE_FLOAT_EQUAL_NAMED("node == host cons2prim", err_ref, 0., 1e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("node recovers the input primitives", err_true, 0., 1e-9);

    // a particle with invalid input leaves only finite values (zeros), no NaN
    const u32 i_bad = N_valid;
    REQUIRE_NAMED(
        "invalid input: finite outputs",
        std::isfinite(u_out[i_bad]) && std::isfinite(rho_out[i_bad]) && std::isfinite(P_out[i_bad])
            && std::isfinite(w_out[i_bad]) && std::isfinite(gam_out[i_bad])
            && std::isfinite(cs_out[i_bad]) && std::isfinite(v_out[i_bad].x())
            && std::isfinite(v_out[i_bad].y()) && std::isfinite(v_out[i_bad].z()));

    // iteration cap reached: the node throws (on every rank). One iteration from a guess 100
    // times the solution cannot meet tol = 1e-12.
    std::vector<Tscal> far_guess(N);
    for (u32 i = 0; i < N; i++) {
        far_guess[i] = 100. * u_in[std::min(i, N_valid - 1)];
    }
    uint->get_buf(0).copy_from_stdvec(far_guess);

    GRPrimitiveRecovery<Tvec, Metric> node_capped(kerr, gamma_ad, 1e-12, 1);
    node_capped.set_edges(
        sizes,
        positions,
        rhostar,
        mom,
        entropy,
        uint,
        vxyz,
        rho,
        pressure,
        enthalpy,
        lorentz,
        soundspeed);
    REQUIRE_EXCEPTION_THROW(node_capped.evaluate(), std::runtime_error);
}
