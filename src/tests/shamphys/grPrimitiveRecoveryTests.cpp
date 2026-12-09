// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file grPrimitiveRecoveryTests.cpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Unit tests of the GRSPH primitive variable recovery (Liptai & Price 2019, section 7
 * and Appendix B).
 */

#include "shambase/aliases_float.hpp"
#include "shambase/aliases_int.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/typeAliasVec.hpp"
#include "shamcomm/logs.hpp"
#include "shamphys/grhydro/primitive_recovery.hpp"
#include "shamphys/metrics.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

namespace {

    namespace gr  = shamphys::metrics;
    namespace grh = shamphys::grhydro;

    using Tscal  = f64;
    using Tvec   = f64_3;
    using Mat4   = shammath::mat<Tscal, 4, 4>;
    using D3p1   = gr::Decomposition3p1<Tscal>;
    using Status = grh::RecoveryStatus;

    constexpr f64 pi   = std::numbers::pi;
    constexpr f64 inf  = std::numeric_limits<f64>::infinity();
    constexpr f64 qnan = std::numeric_limits<f64>::quiet_NaN();

    /// max(acc, err) for error reductions, with a non-finite err giving +inf (std::max would
    /// silently drop a NaN)
    f64 max_err(f64 acc, f64 err) { return std::isfinite(err) ? std::max(acc, err) : inf; }

    f64 rel_err(f64 a, f64 ref) { return std::abs(a - ref) / std::abs(ref); }

    f64 norm_euclid(Tvec v) { return std::sqrt(v.x() * v.x() + v.y() * v.y() + v.z() * v.z()); }

    /// \f$ \sqrt{\gamma_{ij} a^i a^j} \f$
    f64 norm_gamma(const D3p1 &d, Tvec a) {
        Tvec al = grh::details::mat_vec(d.gamma_down, a);
        return std::sqrt(grh::details::dot(a, al));
    }

    bool all_finite(const grh::Primitives<f64> &p) {
        return std::isfinite(p.rho) && std::isfinite(p.u) && std::isfinite(p.pressure)
               && std::isfinite(p.enthalpy) && std::isfinite(p.lorentz) && std::isfinite(p.vel.x())
               && std::isfinite(p.vel.y()) && std::isfinite(p.vel.z());
    }

    /// Cartesian-like position of the Boyer-Lindquist point (r, theta, phi), eq. (C8)
    Tvec bl_to_cartesian(f64 a, f64 r, f64 theta, f64 phi) {
        f64 rc = std::sqrt(r * r + a * a);
        return {
            rc * std::sin(theta) * std::cos(phi),
            rc * std::sin(theta) * std::sin(phi),
            r * std::cos(theta)};
    }

    /// One evaluation point: metric name, position and the metric quantities there
    struct Point {
        std::string metric;
        Tvec pos;
        D3p1 d;
        Mat4 gcov;
        f64 sqrt_minus_g;
    };

    template<class Metric>
    Point make_point(const std::string &name, const Metric &metric, Tvec pos) {
        return {
            name,
            pos,
            gr::decompose_3p1(metric, pos),
            gr::gcov(metric, pos),
            gr::sqrt_minus_g(metric, pos)};
    }

    /**
     * @brief Test points: Minkowski, Schwarzschild (M = 1), Kerr (M = 1, a = 0.9 and 1), at
     * Boyer-Lindquist r / r_+ in {1.1, 1.5, 3, 10, 100}, theta in {0, pi/4, pi/2, 2.2} (spin
     * axis included) and two azimuths. Minkowski uses the Schwarzschild positions.
     */
    std::vector<Point> make_points() {
        std::vector<Point> pts;

        const std::vector<f64> radii_over_rplus = {1.1, 1.5, 3., 10., 100.};
        const std::vector<f64> thetas           = {0., pi / 4, pi / 2, 2.2};
        const std::vector<f64> phis             = {0., 2.5};

        gr::Minkowski<f64> mink{};
        gr::SchwarzschildCartesian<f64> schw{.M = 1.};
        gr::KerrBLCartesian<f64> kerr09{.M = 1., .a = 0.9};
        gr::KerrBLCartesian<f64> kerr1{.M = 1., .a = 1.};

        for (f64 rr : radii_over_rplus) {
            for (f64 th : thetas) {
                for (f64 ph : phis) {
                    Tvec p0 = bl_to_cartesian(0., rr * 2., th, ph);
                    pts.push_back(make_point("Minkowski", mink, p0));
                    pts.push_back(make_point("Schwarzschild", schw, p0));
                    pts.push_back(make_point(
                        "Kerr a=0.9",
                        kerr09,
                        bl_to_cartesian(0.9, rr * kerr09.horizon_radius(), th, ph)));
                    pts.push_back(make_point(
                        "Kerr a=1",
                        kerr1,
                        bl_to_cartesian(1., rr * kerr1.horizon_radius(), th, ph)));
                }
            }
        }
        return pts;
    }

    /// Velocity directions (coordinate vectors, normalised later with gamma_ij)
    std::vector<Tvec> make_directions(Tvec pos) {
        Tvec radial = pos / norm_euclid(pos);
        Tvec azim   = {-pos.y(), pos.x(), 0.};
        f64 n_azim  = norm_euclid(azim);
        azim        = (n_azim > 1e-12) ? azim / n_azim : Tvec{1., 0., 0.};
        return {radial, azim, Tvec{0., 0., 1.}, Tvec{0.3, -0.5, 0.8}};
    }

    /// Coordinate velocity v^i of Eulerian Lorentz factor `lorentz` along `dir`:
    /// V^i = sqrt(1 - 1/Gamma^2) dir / |dir|_gamma, v^i = alpha V^i - beta^i (eq. 9)
    Tvec velocity_from_lorentz(const D3p1 &d, Tvec dir, f64 lorentz) {
        f64 V   = std::sqrt(1. - 1. / (lorentz * lorentz));
        Tvec Vi = (V / norm_gamma(d, dir)) * dir;
        return d.alpha * Vi - d.beta_up;
    }

    const std::vector<f64> lorentz_factors = {1., 1.01, 1.5, 3., 10.};
    const std::vector<f64> energies        = {1e-10, 1e-8, 1e-5, 1e-2, 1., 1e2};
    const std::vector<f64> gammas          = {5. / 3., 4. / 3.};
    constexpr f64 rhostar_test             = 0.7;

    /// Call fct(point, vel, lorentz, u, gamma_ad) on the whole round trip grid
    void for_each_state(const std::function<void(const Point &, Tvec, f64, f64, f64)> &fct) {
        for (const Point &pt : make_points()) {
            for (Tvec dir : make_directions(pt.pos)) {
                for (f64 lorentz : lorentz_factors) {
                    Tvec vel = velocity_from_lorentz(pt.d, dir, lorentz);
                    for (f64 u : energies) {
                        for (f64 g : gammas) {
                            fct(pt, vel, lorentz, u, g);
                        }
                    }
                }
            }
        }
    }

    /// Physical (normal frame) speed error |Delta v|_gamma / alpha, in units of c
    f64 velocity_err(const D3p1 &d, Tvec v, Tvec v_ref) {
        return norm_gamma(d, v - v_ref) / d.alpha;
    }

} // namespace

NEW_TEST(Unittest, "shamphys/grhydro/round_trip", 1) {

    // prim -> cons -> prim, with a guess 1% off (the typical situation inside a time step)
    f64 err_u = 0, err_rho = 0, err_vel = 0, err_lorentz = 0;
    u32 max_iter_seen = 0, n_states = 0, n_not_ok = 0;

    for_each_state([&](const Point &pt, Tvec vel, f64 lorentz, f64 u, f64 g) {
        auto c = grh::prim2cons(pt.d, rhostar_test, u, vel, g);
        if (c.status != Status::Ok) {
            n_not_ok++;
            return;
        }
        auto r
            = grh::cons2prim(pt.d, c.cons.rhostar, c.cons.mom, c.cons.entropy, g, u * (1. + 1e-2));
        n_states++;
        if (r.status != Status::Ok) {
            n_not_ok++;
            return;
        }
        err_u         = max_err(err_u, rel_err(r.prim.u, u));
        err_rho       = max_err(err_rho, rel_err(r.prim.rho, c.prim.rho));
        err_vel       = max_err(err_vel, velocity_err(pt.d, r.prim.vel, vel));
        err_lorentz   = max_err(err_lorentz, rel_err(r.prim.lorentz, lorentz));
        max_iter_seen = std::max(max_iter_seen, r.iterations);
    });

    logger::raw_ln(
        "round_trip: states",
        n_states,
        "err_u",
        err_u,
        "err_rho",
        err_rho,
        "err_vel",
        err_vel,
        "err_lorentz",
        err_lorentz,
        "max iterations",
        max_iter_seen);

    REQUIRE_EQUAL(n_not_ok, 0u);
    REQUIRE_FLOAT_EQUAL_NAMED("u", err_u, 0., 1e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("rho", err_rho, 0., 1e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("velocity (normal frame, units of c)", err_vel, 0., 1e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("Lorentz factor", err_lorentz, 0., 1e-11);
    REQUIRE_NAMED("at most 5 iterations from a guess 1% off", max_iter_seen <= 5);
}

NEW_TEST(Unittest, "shamphys/grhydro/bad_guess", 1) {

    // the bracket makes the recovery converge from any guess, including non-finite ones
    const std::vector<f64> guess_factors = {0., 1e-4, 1e-2, 0.5, 2., 1e2, 1e4};

    f64 err_u         = 0;
    u32 max_iter_seen = 0, n_not_ok = 0;

    auto check = [&](const Point &pt, Tvec vel, f64 u, f64 g, f64 guess) {
        auto c = grh::prim2cons(pt.d, rhostar_test, u, vel, g);
        auto r = grh::cons2prim(pt.d, c.cons.rhostar, c.cons.mom, c.cons.entropy, g, guess);
        if (c.status != Status::Ok || r.status != Status::Ok) {
            n_not_ok++;
            return;
        }
        err_u         = max_err(err_u, rel_err(r.prim.u, u));
        max_iter_seen = std::max(max_iter_seen, r.iterations);
    };

    for_each_state([&](const Point &pt, Tvec vel, f64 lorentz, f64 u, f64 g) {
        for (f64 fac : guess_factors) {
            check(pt, vel, u, g, u * fac);
        }
        check(pt, vel, u, g, inf);
        check(pt, vel, u, g, qnan);
        check(pt, vel, u, g, -1.);
    });

    logger::raw_ln("bad_guess: err_u", err_u, "max iterations", max_iter_seen);

    REQUIRE_EQUAL(n_not_ok, 0u);
    REQUIRE_FLOAT_EQUAL_NAMED("u", err_u, 0., 1e-11);
    REQUIRE_NAMED("below the default iteration cap", max_iter_seen < 100);
}

NEW_TEST(Unittest, "shamphys/grhydro/bracket", 1) {

    // f(0) >= 0 >= f(xi_max), and the exact solution xi = gamma u lies in [0, xi_max]
    bool ok_lo = true, ok_hi = true, ok_root = true;

    for_each_state([&](const Point &pt, Tvec vel, f64 lorentz, f64 u, f64 g) {
        auto c   = grh::prim2cons(pt.d, rhostar_test, u, vel, g);
        Tvec pup = grh::details::mat_vec(pt.d.gamma_up, c.cons.mom);
        grh::EntropyRecoveryEquation<f64> eq{
            .s                = grh::details::dot(c.cons.mom, pup),
            .rhostar_on_sqrtg = c.cons.rhostar / pt.d.sqrt_gamma,
            .entropy          = c.cons.entropy,
            .gamma_ad         = g};

        f64 xi_max = eq.xi_max();
        ok_lo      = ok_lo && eq.f(0.) >= 0;
        // f(xi_max) = 0 exactly when s = 0: allow round-off
        ok_hi   = ok_hi && eq.f(xi_max) <= 1e-14 * xi_max;
        ok_root = ok_root && g * u <= xi_max * (1. + 1e-14);
    });

    REQUIRE_NAMED("f(0) >= 0", ok_lo);
    REQUIRE_NAMED("f(xi_max) <= 0", ok_hi);
    REQUIRE_NAMED("root in [0, xi_max]", ok_root);
}

NEW_TEST(Unittest, "shamphys/grhydro/limits", 1) {

    gr::Minkowski<f64> mink{};
    gr::KerrBLCartesian<f64> kerr{.M = 1., .a = 0.9};
    const f64 g = 5. / 3.;

    {
        // K = 0 (pressureless gas): exact, no iteration
        D3p1 d    = gr::decompose_3p1(kerr, bl_to_cartesian(0.9, 3., 1., 0.5));
        Tvec mom  = {0.4, -1.2, 0.3};
        auto r    = grh::cons2prim(d, 0.7, mom, 0., g, 0.3);
        f64 s     = grh::details::dot(mom, grh::details::mat_vec(d.gamma_up, mom));
        bool zero = r.prim.u == 0 && r.prim.pressure == 0 && r.prim.enthalpy == 1;
        REQUIRE_NAMED("K = 0: status", r.status == Status::Ok);
        REQUIRE_EQUAL_NAMED("K = 0: no iteration", r.iterations, 0u);
        REQUIRE_NAMED("K = 0: u = P = 0, w = 1", zero);
        REQUIRE_FLOAT_EQUAL_NAMED(
            "K = 0: Gamma = sqrt(1 + s)", r.prim.lorentz, std::sqrt(1. + s), 1e-15);
    }

    {
        // gas at rest in Minkowski: Gamma = 1, v = 0, u = K rho*^(gamma - 1) / (gamma - 1)
        D3p1 d  = gr::decompose_3p1(mink, Tvec{1., 2., 3.});
        f64 K   = 0.37;
        auto r  = grh::cons2prim(d, 0.7, Tvec{0., 0., 0.}, K, g, 1.);
        f64 ref = K * std::pow(0.7, g - 1.) / (g - 1.);
        REQUIRE_NAMED("at rest: status", r.status == Status::Ok);
        REQUIRE_FLOAT_EQUAL_NAMED("at rest: u", rel_err(r.prim.u, ref), 0., 1e-15);
        REQUIRE_EQUAL_NAMED("at rest: Gamma", r.prim.lorentz, 1.);
        REQUIRE_FLOAT_EQUAL_NAMED("at rest: |v|", norm_euclid(r.prim.vel), 0., 1e-300);
    }

    {
        // Newtonian limit in Minkowski: p_i = v_i (1 + O(v^2, u)), K = P / rho^gamma with
        // rho = rho* (1 + O(v^2))
        D3p1 d    = gr::decompose_3p1(mink, Tvec{1., 2., 3.});
        Tvec vel  = {1e-4, 2e-4, -1e-4};
        f64 u     = 1e-8;
        auto c    = grh::prim2cons(d, 0.7, u, vel, g);
        f64 err_p = 0;
        for (int i = 0; i < 3; i++) {
            err_p = max_err(err_p, rel_err(c.cons.mom[i], vel[i]));
        }
        f64 K_newton = (g - 1.) * u * std::pow(0.7, 1. - g);
        REQUIRE_FLOAT_EQUAL_NAMED("Newtonian limit: p_i = v_i", err_p, 0., 1e-7);
        REQUIRE_FLOAT_EQUAL_NAMED(
            "Newtonian limit: K = P / rho^gamma", rel_err(c.cons.entropy, K_newton), 0., 1e-7);
    }
}

NEW_TEST(Unittest, "shamphys/grhydro/worked_example", 1) {

    // Schwarzschild, M = 1, particle at (3, 4, 0) (r = 5) with v = 0.2 r_hat = (0.12, 0.16, 0):
    // -g_munu v^mu v^nu = 8/15, so U^0 = sqrt(15/8), and g_ij v^j = (0.2, 4/15, 0). Hence
    // rho* / rho = U^0 and p_i = w U^0 (0.2, 4/15, 0) (eqs. 3-5).
    gr::SchwarzschildCartesian<f64> schw{.M = 1.};
    D3p1 d   = gr::decompose_3p1(schw, Tvec{3., 4., 0.});
    Tvec vel = {0.12, 0.16, 0.};
    f64 U0   = std::sqrt(15. / 8.);
    f64 g    = 5. / 3.;

    for (f64 u : {0., 0.1}) {
        f64 w  = 1. + g * u;
        auto c = grh::prim2cons_from_rho(d, 1., u, vel, g);
        REQUIRE_NAMED("prim2cons status", c.status == Status::Ok);
        REQUIRE_FLOAT_EQUAL_NAMED("rho* / rho = U^0", rel_err(c.cons.rhostar, U0), 0., 1e-15);
        REQUIRE_FLOAT_EQUAL_NAMED("p_x", rel_err(c.cons.mom.x(), w * U0 * 0.2), 0., 1e-15);
        REQUIRE_FLOAT_EQUAL_NAMED("p_y", rel_err(c.cons.mom.y(), w * U0 * 4. / 15.), 0., 1e-15);
        REQUIRE_EQUAL_NAMED("p_z", c.cons.mom.z(), 0.);

        auto r = grh::cons2prim(d, c.cons.rhostar, c.cons.mom, c.cons.entropy, g, u);
        REQUIRE_NAMED("cons2prim status", r.status == Status::Ok);
        REQUIRE_FLOAT_EQUAL_NAMED("v recovered", norm_euclid(r.prim.vel - vel), 0., 1e-15);
        REQUIRE_FLOAT_EQUAL_NAMED("u recovered", r.prim.u, u, 1e-16);
        REQUIRE_FLOAT_EQUAL_NAMED("rho recovered", r.prim.rho, 1., 1e-15);
    }
}

NEW_TEST(Unittest, "shamphys/grhydro/covariant_form", 1) {

    // the 3+1 route of prim2cons (eqs. 8-9) and energy() (eq. 10) against the covariant
    // expressions computed from g_munu: U^0 (eq. 3), rho* (eq. 4), p_i (eq. 5), e (eq. 6);
    // and e against eq. (12).
    //
    // The covariant reference is the less accurate side: -g_munu v^mu v^nu = (alpha / Gamma)^2
    // is a sum of terms up to kappa = sum |g_munu v^mu v^nu| / |g_munu v^mu v^nu| times larger
    // (kappa ~ 1e5 near the horizon at Gamma = 10), so its relative error is ~ kappa eps. The
    // errors against it are divided by kappa.
    f64 err_rhostar = 0, err_mom = 0, err_e6 = 0, err_e12 = 0;
    f64 max_cs2 = 0, err_cs2 = 0, max_kappa = 0;
    const f64 rho = 1.3;

    for_each_state([&](const Point &pt, Tvec vel, f64 lorentz, f64 u, f64 g) {
        auto c = grh::prim2cons_from_rho(pt.d, rho, u, vel, g);
        f64 w  = 1. + g * u;
        f64 P  = (g - 1.) * rho * u;

        auto vmu = [&](int m) {
            return (m == 0) ? 1. : vel[m - 1];
        }; // v^mu = (1, v^i)
        f64 vv = 0, vv_abs = 0;
        for (int m = 0; m < 4; m++) {
            for (int n = 0; n < 4; n++) {
                vv += pt.gcov(m, n) * vmu(m) * vmu(n);
                vv_abs += std::abs(pt.gcov(m, n) * vmu(m) * vmu(n));
            }
        }
        f64 U0    = 1. / std::sqrt(-vv);
        f64 kappa = vv_abs / std::abs(vv);
        max_kappa = std::max(max_kappa, kappa);

        err_rhostar
            = max_err(err_rhostar, rel_err(c.cons.rhostar, pt.sqrt_minus_g * rho * U0) / kappa);

        f64 pv = 0; // p_i v^i
        for (int i = 0; i < 3; i++) {
            f64 g_imu_vmu = 0;
            for (int m = 0; m < 4; m++) {
                g_imu_vmu += pt.gcov(i + 1, m) * vmu(m);
            }
            f64 p_ref = U0 * w * g_imu_vmu;
            err_mom   = max_err(err_mom, std::abs(c.cons.mom[i] - p_ref) / (w * lorentz * kappa));
            pv += p_ref * vel[i];
        }

        // eq. (6): e = U^0 [w g_imu v^mu v^i - (1 + u) g_munu v^mu v^nu], with pv = U^0 w g_imu
        // v^mu v^i
        f64 e   = grh::energy(pt.d, c.cons.mom, c.prim);
        f64 e6  = pv - (1. + u) * U0 * vv;
        Tvec V  = (vel + pt.d.beta_up) / pt.d.alpha;
        f64 e12 = w * lorentz * (pt.d.alpha - grh::details::dot(V, pt.d.beta_down))
                  - pt.d.alpha * P / (lorentz * rho);
        err_e6  = max_err(err_e6, std::abs(e - e6) / (w * lorentz * kappa));
        err_e12 = max_err(err_e12, std::abs(e - e12) / (w * lorentz));

        f64 cs2 = grh::soundspeed_sq(g, c.prim.pressure, c.prim.rho, c.prim.enthalpy);
        max_cs2 = max_err(max_cs2, cs2);
        err_cs2 = max_err(err_cs2, std::abs(cs2 - g * (g - 1.) * u / (1. + g * u)));
    });

    logger::raw_ln(
        "covariant_form: err_rhostar/kappa",
        err_rhostar,
        "err_mom/kappa",
        err_mom,
        "err_e6/kappa",
        err_e6,
        "err_e12",
        err_e12,
        "max kappa",
        max_kappa,
        "max cs2",
        max_cs2,
        "err_cs2",
        err_cs2);

    REQUIRE_FLOAT_EQUAL_NAMED("rho* (eq. 4 vs eq. 8)", err_rhostar, 0., 1e-13);
    REQUIRE_FLOAT_EQUAL_NAMED("p_i (eq. 5 vs eq. 9)", err_mom, 0., 1e-12);
    REQUIRE_FLOAT_EQUAL_NAMED("e (eq. 6 vs eq. 10)", err_e6, 0., 1e-13);
    REQUIRE_FLOAT_EQUAL_NAMED("e (eq. 12 vs eq. 10)", err_e12, 0., 1e-12);
    REQUIRE_NAMED("c_s < 1", max_cs2 < 1.);
    REQUIRE_FLOAT_EQUAL_NAMED("c_s^2 = gamma (gamma - 1) u / (1 + gamma u)", err_cs2, 0., 1e-15);
}

NEW_TEST(Unittest, "shamphys/grhydro/invalid_input", 1) {

    gr::KerrBLCartesian<f64> kerr{.M = 1., .a = 0.9};
    D3p1 d         = gr::decompose_3p1(kerr, bl_to_cartesian(0.9, 3., 1., 0.5));
    D3p1 d_inside  = gr::decompose_3p1(kerr, bl_to_cartesian(0.9, 1., 1., 0.5)); // r < r_+
    const f64 g    = 5. / 3.;
    const Tvec mom = {0.1, 0.2, -0.1};

    auto is_invalid = [](const grh::ConsToPrimResult<f64> &r) {
        return r.status == Status::InvalidInput && all_finite(r.prim);
    };

    REQUIRE_NAMED("rho* = 0", is_invalid(grh::cons2prim(d, 0., mom, 0.1, g, 0.1)));
    REQUIRE_NAMED("rho* < 0", is_invalid(grh::cons2prim(d, -1., mom, 0.1, g, 0.1)));
    REQUIRE_NAMED("rho* = NaN", is_invalid(grh::cons2prim(d, qnan, mom, 0.1, g, 0.1)));
    REQUIRE_NAMED("K < 0", is_invalid(grh::cons2prim(d, 1., mom, -0.1, g, 0.1)));
    REQUIRE_NAMED("K = NaN", is_invalid(grh::cons2prim(d, 1., mom, qnan, g, 0.1)));
    REQUIRE_NAMED("K = inf", is_invalid(grh::cons2prim(d, 1., mom, inf, g, 0.1)));
    // (the REQUIRE macros format their stringified arguments, so no braces inside them)
    const Tvec p_nan = {0.1, qnan, 0.};
    const Tvec p_inf = {inf, 0., 0.};
    const Tvec zero  = {0., 0., 0.};
    const Tvec v_nan = {qnan, 0., 0.};
    const Tvec v_ftl = {3., 0., 0.}; // |V| = |v + beta| / alpha > 1 at r = 3
    const Tvec x_hat = {1., 0., 0.};

    REQUIRE_NAMED("p = NaN", is_invalid(grh::cons2prim(d, 1., p_nan, 0.1, g, 0.1)));
    REQUIRE_NAMED("p = inf", is_invalid(grh::cons2prim(d, 1., p_inf, 0.1, g, 0.1)));
    REQUIRE_NAMED("gamma = 1", is_invalid(grh::cons2prim(d, 1., mom, 0.1, 1., 0.1)));
    REQUIRE_NAMED("gamma > 2", is_invalid(grh::cons2prim(d, 1., mom, 0.1, 2.5, 0.1)));
    REQUIRE_NAMED("inside the horizon", is_invalid(grh::cons2prim(d_inside, 1., mom, 0.1, g, 0.1)));

    auto p2c_status = [&](f64 rhostar, f64 u, Tvec vel) {
        return grh::prim2cons(d, rhostar, u, vel, g).status;
    };
    REQUIRE_NAMED("prim2cons: rho* = 0", p2c_status(0., 0.1, zero) == Status::InvalidInput);
    REQUIRE_NAMED("prim2cons: u < 0", p2c_status(1., -0.1, zero) == Status::InvalidInput);
    REQUIRE_NAMED("prim2cons: u = NaN", p2c_status(1., qnan, zero) == Status::InvalidInput);
    REQUIRE_NAMED("prim2cons: v = NaN", p2c_status(1., 0.1, v_nan) == Status::InvalidInput);
    REQUIRE_NAMED("prim2cons: superluminal", p2c_status(1., 0.1, v_ftl) == Status::Superluminal);
    REQUIRE_NAMED(
        "prim2cons_from_rho: superluminal",
        grh::prim2cons_from_rho(d, 1., 0.1, v_ftl, g).status == Status::Superluminal);

    // iteration cap reached: NotConverged, with the (finite) last iterate in the outputs
    auto c = grh::prim2cons(d, 1., 10., velocity_from_lorentz(d, x_hat, 3.), g);
    auto r = grh::cons2prim(d, 1., c.cons.mom, c.cons.entropy, g, 1e-3, 1e-12, 1);
    REQUIRE_NAMED("iteration cap: NotConverged", r.status == Status::NotConverged);
    REQUIRE_EQUAL_NAMED("iteration cap: iterations", r.iterations, 1u);
    REQUIRE_NAMED("iteration cap: finite outputs", all_finite(r.prim));
}

NEW_TEST(Unittest, "shamphys/grhydro/device_kernel", 1) {

    // cons2prim in device code, the metric evaluated in the kernel, against the host result
    using Metric = gr::KerrBLCartesian<f64>;
    Metric kerr{.M = 1., .a = 0.9};
    const f64 g = 5. / 3.;

    std::vector<Tvec> positions, moms;
    std::vector<f64> entropies, guesses;
    std::vector<grh::ConsToPrimResult<f64>> host;

    for (const Point &pt : make_points()) {
        if (pt.metric != "Kerr a=0.9") {
            continue;
        }
        for (f64 lorentz : lorentz_factors) {
            Tvec vel = velocity_from_lorentz(pt.d, Tvec{0.3, -0.5, 0.8}, lorentz);
            for (f64 u : energies) {
                auto c = grh::prim2cons(pt.d, rhostar_test, u, vel, g);
                positions.push_back(pt.pos);
                moms.push_back(c.cons.mom);
                entropies.push_back(c.cons.entropy);
                guesses.push_back(u * (1. + 1e-2));
                host.push_back(
                    grh::cons2prim(
                        pt.d, rhostar_test, c.cons.mom, c.cons.entropy, g, guesses.back()));
            }
        }
    }

    u32 N                        = positions.size();
    constexpr u32 nval_per_point = 7; // u, rho, vel (3), lorentz, iterations
    auto dev_sched               = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<Tvec> pos_buf(N, dev_sched);
    sham::DeviceBuffer<Tvec> mom_buf(N, dev_sched);
    sham::DeviceBuffer<f64> K_buf(N, dev_sched);
    sham::DeviceBuffer<f64> guess_buf(N, dev_sched);
    pos_buf.copy_from_stdvec(positions);
    mom_buf.copy_from_stdvec(moms);
    K_buf.copy_from_stdvec(entropies);
    guess_buf.copy_from_stdvec(guesses);
    sham::DeviceBuffer<f64> out_buf(N * nval_per_point, dev_sched);

    const auto &pos_c   = pos_buf;
    const auto &mom_c   = mom_buf;
    const auto &K_c     = K_buf;
    const auto &guess_c = guess_buf;

    sham::kernel_call(
        dev_sched->get_queue(),
        sham::MultiRef{pos_c, mom_c, K_c, guess_c},
        sham::MultiRef{out_buf},
        N,
        [kerr,
         g](u32 i,
            const Tvec *__restrict pos,
            const Tvec *__restrict mom,
            const f64 *__restrict K,
            const f64 *__restrict guess,
            f64 *__restrict out) {
            auto d = gr::decompose_3p1(kerr, pos[i]);
            auto r = grh::cons2prim(d, rhostar_test, mom[i], K[i], g, guess[i]);

            f64 *o = out + i * nval_per_point;
            o[0]   = r.prim.u;
            o[1]   = r.prim.rho;
            o[2]   = r.prim.vel.x();
            o[3]   = r.prim.vel.y();
            o[4]   = r.prim.vel.z();
            o[5]   = r.prim.lorentz;
            o[6]   = (r.status == Status::Ok) ? f64(r.iterations) : -1.;
        });

    std::vector<f64> out = out_buf.copy_to_stdvec();

    f64 err           = 0;
    u32 max_diff_iter = 0;
    bool all_ok       = true;
    for (u32 i = 0; i < N; i++) {
        const f64 *o  = out.data() + i * nval_per_point;
        const auto &h = host[i].prim;
        err           = max_err(err, rel_err(o[0], h.u));
        err           = max_err(err, rel_err(o[1], h.rho));
        err           = max_err(err, rel_err(o[5], h.lorentz));
        err = max_err(err, norm_euclid(Tvec{o[2], o[3], o[4]} - h.vel) / (norm_euclid(h.vel) + 1.));
        all_ok        = all_ok && o[6] >= 0;
        max_diff_iter = std::max(max_diff_iter, u32(std::abs(i64(o[6]) - i64(host[i].iterations))));
    }

    logger::raw_ln("device_kernel: N", N, "err", err, "max iteration difference", max_diff_iter);

    // not bitwise: the device compiler may contract operations differently (fma)
    REQUIRE_NAMED("device: all converged", all_ok);
    REQUIRE_FLOAT_EQUAL_NAMED("device == host", err, 0., 1e-11);
    REQUIRE_NAMED("iteration counts within 1", max_diff_iter <= 1);
}
