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
 * @file primitive_recovery.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Conversion between primitive and conserved variables of relativistic SPH in a fixed
 * space-time.
 *
 * From Tejeda 2012
 */

#include "shambase/aliases_int.hpp"
#include "shambackends/math.hpp"
#include "shambackends/sycl.hpp"
#include "shammath/matrix.hpp"
#include "shamphys/metrics/metric_utils.hpp"

namespace shamphys::grhydro {

    // Outcome of a conversion between primitive and conserved variables
    enum class RecoveryStatus : u32 {
        // Converged (or exact) result
        Ok = 0,
        // Non-physical or non-finite input ($ \rho^* \le 0 $, $ K < 0 $, $ u < 0 $,
        // $ \gamma \notin (1, 2] $, $ \alpha $ or $ \sqrt{\gamma} $ not positive, NaN,
        // ...). The outputs are zero.
        InvalidInput = 1,
        // The iteration cap was reached; the outputs hold the last iterate
        NotConverged = 2,
        // The velocity is not timelike ($ V^i V_i \ge 1 $). The outputs are zero.
        Superluminal = 3,
    };

    // Primitive variables of a particle, and the auxiliary quantities derived on the way
    template<class Tscal>
    struct Primitives {
        // Rest-frame density $ \rho $
        Tscal rho;
        // Specific internal energy $ u $
        Tscal u;
        // Pressure $ P = (\gamma - 1) \rho u $
        Tscal pressure;
        // Specific enthalpy $ w = 1 + u + P / \rho $ (eq. 7)
        Tscal enthalpy;
        // Lorentz factor $ \Gamma $ with respect to the Eulerian observer
        Tscal lorentz;
        // Coordinate velocity $ v^i = dx^i / dt $
        sycl::vec<Tscal, 3> vel;
    };

    // Conserved variables of a particle
    template<class Tscal>
    struct Conserved {
        // $ \rho^* = \sqrt{-g}\, \rho U^0 = \sqrt{\gamma}\, \Gamma \rho $ (eqs. 4, 8)
        Tscal rhostar;
        // Covariant canonical momentum per unit baryon mass $ p_i = w \Gamma V_i $ (eq. 9)
        sycl::vec<Tscal, 3> mom;
        // Entropy variable $ K = P / \rho^{\gamma} $ (eq. 62)
        Tscal entropy;
    };

    // Result of prim2cons()
    template<class Tscal>
    struct PrimToConsResult {
        // Conserved variables
        Conserved<Tscal> cons;
        // Primitive variables (with $ \rho $, $ P $, $ w $, $ \Gamma $ filled in)
        Primitives<Tscal> prim;
        // RecoveryStatus::Ok, RecoveryStatus::InvalidInput or RecoveryStatus::Superluminal
        RecoveryStatus status;
    };

    // Result of cons2prim()
    template<class Tscal>
    struct ConsToPrimResult {
        // Primitive variables
        Primitives<Tscal> prim;
        // Number of iterations done (0 when the solution is exact, e.g. $ K = 0 $)
        u32 iterations;
        // Outcome
        RecoveryStatus status;
    };

    namespace details {

        // $ M v $ for a 3x3 matrix
        template<class Tscal>
        inline sycl::vec<Tscal, 3> mat_vec(
            const shammath::mat<Tscal, 3, 3> &m, const sycl::vec<Tscal, 3> &v) {
            return {
                m(0, 0) * v.x() + m(0, 1) * v.y() + m(0, 2) * v.z(),
                m(1, 0) * v.x() + m(1, 1) * v.y() + m(1, 2) * v.z(),
                m(2, 0) * v.x() + m(2, 1) * v.y() + m(2, 2) * v.z()};
        }

        // Euclidean dot product (contracts an upper and a lower index)
        template<class Tscal>
        inline Tscal dot(const sycl::vec<Tscal, 3> &a, const sycl::vec<Tscal, 3> &b) {
            return a.x() * b.x() + a.y() * b.y() + a.z() * b.z();
        }

        // true if $ 1 < \gamma \le 2 $, the range where the recovery has a unique solution
        template<class Tscal>
        inline bool valid_gamma(Tscal gamma_ad) {
            return gamma_ad > Tscal(1) && gamma_ad <= Tscal(2);
        }

        // true if the 3+1 quantities can be used (outside the horizon, finite)
        template<class Tscal>
        inline bool valid_metric(const metrics::Decomposition3p1<Tscal> &d) {
            return d.alpha > 0 && d.sqrt_gamma > 0 && !sham::has_nan_or_inf(d.alpha)
                   && !sham::has_nan_or_inf(d.sqrt_gamma) && !sham::has_nan_or_inf(d.beta_up);
        }

    } // namespace details

    /**
     * @brief The equation solved by cons2prim(), written for $ \xi = w - 1 $
     *
     * With $ s = \gamma^{ij} p_i p_j $ and $ D = \rho^* / \sqrt{\gamma} $, eqs. (100), (97)
     * and (B8) give $ \Gamma(\xi) = \sqrt{1 + s / w^2} $, $ \rho(\xi) = D / \Gamma $ and
     * $ P(\xi) = K \rho^{\gamma} $, and eq. (B4) becomes
     * \f[
     *   f(\xi) = \frac{\gamma}{\gamma - 1} K \rho(\xi)^{\gamma - 1} - \xi = 0, \qquad
     *   f'(\xi) = \frac{\gamma\, s\, P}{w^3 \rho \Gamma^2} - 1 \quad \text{(eq. B6)}.
     * \f]
     * Since $ \rho(\xi) $ increases with $ \xi $ and is bounded by $ D $,
     * $ f(0) \ge 0 $ and $ f(\xi_{\max}) \le 0 $ with $ \xi_{\max} = \frac{\gamma}{\gamma
     * - 1} K D^{\gamma - 1} $. At a root $ f' = c_s^2 V^2 - 1 < 0 $ for $ \gamma \le 2 $,
     * so the root is unique.
     */
    template<class Tscal>
    struct EntropyRecoveryEquation {
        // $ s = \gamma^{ij} p_i p_j $
        Tscal s;
        // $ D = \rho^* / \sqrt{\gamma} $
        Tscal rhostar_on_sqrtg;
        // Entropy variable $ K $
        Tscal entropy;
        // Adiabatic index $ \gamma $
        Tscal gamma_ad;

        // Lorentz factor $ \Gamma(\xi) $, eq. (100)
        inline Tscal lorentz(Tscal xi) const {
            Tscal w = Tscal(1) + xi;
            return sycl::sqrt(Tscal(1) + s / (w * w));
        }

        // Rest-frame density $ \rho(\xi) $, eq. (97)
        inline Tscal rho(Tscal xi) const { return rhostar_on_sqrtg / lorentz(xi); }

        // Upper end of the bracket, $ \xi_{\max} = \frac{\gamma}{\gamma - 1} K D^{\gamma-1} $
        inline Tscal xi_max() const {
            return gamma_ad / (gamma_ad - Tscal(1)) * entropy
                   * sycl::pow(rhostar_on_sqrtg, gamma_ad - Tscal(1));
        }

        // $ f(\xi) $
        inline Tscal f(Tscal xi) const {
            return gamma_ad / (gamma_ad - Tscal(1)) * entropy
                       * sycl::pow(rho(xi), gamma_ad - Tscal(1))
                   - xi;
        }

        // $ f(\xi) $ and $ f'(\xi) $ together
        inline void f_and_derivative(Tscal xi, Tscal &f_val, Tscal &df_val) const {
            Tscal w          = Tscal(1) + xi;
            Tscal lorentz_sq = Tscal(1) + s / (w * w);
            Tscal rho_xi     = rhostar_on_sqrtg / sycl::sqrt(lorentz_sq);
            // P / rho = K rho^(gamma - 1)
            Tscal p_on_rho = entropy * sycl::pow(rho_xi, gamma_ad - Tscal(1));
            f_val          = gamma_ad / (gamma_ad - Tscal(1)) * p_on_rho - xi;
            df_val         = gamma_ad * s * p_on_rho / (w * w * w * lorentz_sq) - Tscal(1);
        }
    };

    /**
     * @brief Primitive to conserved variables, given $ \rho^* $
     *
     * In SPH $ \rho^* $ is not chosen: it comes from the density summation (eq. 27). Given it
     * with $ u $ and $ v^i $, computes $ V^i = (v^i + \beta^i) / \alpha $,
     * $ \Gamma = (1 - \gamma_{ij} V^i V^j)^{-1/2} $, $ w = 1 + \gamma u $,
     * $ p_i = w \Gamma \gamma_{ij} V^j $ (eq. 9), $ \rho = \rho^* / (\sqrt{\gamma} \Gamma)
     * $ (eq. 8) and $ K = (\gamma - 1) u / \rho^{\gamma - 1} $ (eqs. 21, 62).
     *
     * @param d 3+1 decomposition of the metric at the particle position
     * @param rhostar conserved density $ \rho^* > 0 $
     * @param u specific internal energy $ u \ge 0 $
     * @param vel coordinate velocity $ v^i $
     * @param gamma_ad adiabatic index, $ 1 < \gamma \le 2 $
     */
    template<class Tscal>
    inline PrimToConsResult<Tscal> prim2cons(
        const metrics::Decomposition3p1<Tscal> &d,
        Tscal rhostar,
        Tscal u,
        sycl::vec<Tscal, 3> vel,
        Tscal gamma_ad) {

        PrimToConsResult<Tscal> ret{};

        bool valid = details::valid_metric(d) && details::valid_gamma(gamma_ad) && rhostar > 0
                     && u >= 0 && !sham::has_nan_or_inf(rhostar) && !sham::has_nan_or_inf(u)
                     && !sham::has_nan_or_inf(vel);
        if (!valid) {
            ret.status = RecoveryStatus::InvalidInput;
            return ret;
        }

        sycl::vec<Tscal, 3> V_up   = (vel + d.beta_up) / d.alpha;
        sycl::vec<Tscal, 3> V_down = details::mat_vec(d.gamma_down, V_up);
        Tscal V_sq                 = details::dot(V_up, V_down);

        if (!(V_sq < Tscal(1))) {
            ret.status = RecoveryStatus::Superluminal;
            return ret;
        }

        Tscal lorentz = Tscal(1) / sycl::sqrt(Tscal(1) - V_sq);
        Tscal w       = Tscal(1) + gamma_ad * u;
        Tscal rho     = rhostar / (d.sqrt_gamma * lorentz);

        ret.cons.rhostar = rhostar;
        ret.cons.mom     = (w * lorentz) * V_down;
        ret.cons.entropy = (gamma_ad - Tscal(1)) * u * sycl::pow(rho, Tscal(1) - gamma_ad);

        ret.prim.rho      = rho;
        ret.prim.u        = u;
        ret.prim.pressure = (gamma_ad - Tscal(1)) * rho * u;
        ret.prim.enthalpy = w;
        ret.prim.lorentz  = lorentz;
        ret.prim.vel      = vel;

        ret.status = RecoveryStatus::Ok;
        return ret;
    }

    /**
     * @brief Primitive to conserved variables, given the rest-frame density $ \rho $
     *
     * Same as prim2cons() with $ \rho^* = \sqrt{\gamma} \Gamma \rho $ (eq. 8). Meant for tests
     * and diagnostics; in the solver $ \rho^* $ is known and prim2cons() is used.
     */
    template<class Tscal>
    inline PrimToConsResult<Tscal> prim2cons_from_rho(
        const metrics::Decomposition3p1<Tscal> &d,
        Tscal rho,
        Tscal u,
        sycl::vec<Tscal, 3> vel,
        Tscal gamma_ad) {

        if (!details::valid_metric(d) || !(rho > 0) || sham::has_nan_or_inf(rho)
            || sham::has_nan_or_inf(vel)) {
            PrimToConsResult<Tscal> ret{};
            ret.status = RecoveryStatus::InvalidInput;
            return ret;
        }

        sycl::vec<Tscal, 3> V_up = (vel + d.beta_up) / d.alpha;
        Tscal V_sq               = details::dot(V_up, details::mat_vec(d.gamma_down, V_up));
        if (!(V_sq < Tscal(1))) {
            PrimToConsResult<Tscal> ret{};
            ret.status = RecoveryStatus::Superluminal;
            return ret;
        }
        Tscal lorentz = Tscal(1) / sycl::sqrt(Tscal(1) - V_sq);

        return prim2cons(d, d.sqrt_gamma * lorentz * rho, u, vel, gamma_ad);
    }

    /**
     * @brief Conserved to primitive variables (section 7 and Appendix B, entropy variant)
     *
     * Solves EntropyRecoveryEquation for $ \xi = w - 1 $ by Newton-Raphson kept inside the
     * bracket $ [0, \xi_{\max}] $ (bisection when a step leaves it), stopping when
     * $ |\xi_{n+1} - \xi_n| \le \epsilon\, \xi_{n+1} $ (eq. B3, relative to $ \xi $
     * instead of $ w $). Then $ u = \xi / \gamma $, $ \rho = D / \Gamma $ and
     * $ v^i = \alpha \gamma^{ij} p_j / (w \Gamma) - \beta^i $ (eq. 99 with the index raised).
     * $ K = 0 $ (pressureless gas) is solved exactly, with no iteration.
     *
     * Each call does a fixed sequence of operations with no reduction, so it is deterministic.
     *
     * @param d 3+1 decomposition of the metric at the particle position
     * @param rhostar conserved density $ \rho^* > 0 $
     * @param mom covariant momentum $ p_i $
     * @param entropy entropy variable $ K \ge 0 $
     * @param gamma_ad adiabatic index, $ 1 < \gamma \le 2 $
     * @param u_guess initial guess of $ u $, typically its value at the previous step
     * (clamped to the bracket; a non-finite guess starts from $ \xi_{\max} $)
     * @param tol relative tolerance $ \epsilon $ on $ \xi $ ($ \epsilon_w = 10^{-12} $
     * in the paper)
     * @param max_iter iteration cap
     */
    template<class Tscal>
    inline ConsToPrimResult<Tscal> cons2prim(
        const metrics::Decomposition3p1<Tscal> &d,
        Tscal rhostar,
        sycl::vec<Tscal, 3> mom,
        Tscal entropy,
        Tscal gamma_ad,
        Tscal u_guess,
        Tscal tol    = Tscal(1e-12),
        u32 max_iter = 100) {

        ConsToPrimResult<Tscal> ret{};

        bool valid = details::valid_metric(d) && details::valid_gamma(gamma_ad) && rhostar > 0
                     && entropy >= 0 && !sham::has_nan_or_inf(rhostar)
                     && !sham::has_nan_or_inf(entropy) && !sham::has_nan_or_inf(mom);
        if (!valid) {
            ret.status = RecoveryStatus::InvalidInput;
            return ret;
        }

        sycl::vec<Tscal, 3> mom_up = details::mat_vec(d.gamma_up, mom);

        EntropyRecoveryEquation<Tscal> eq{
            .s                = details::dot(mom, mom_up),
            .rhostar_on_sqrtg = rhostar / d.sqrt_gamma,
            .entropy          = entropy,
            .gamma_ad         = gamma_ad};

        Tscal lo = 0;
        Tscal hi = eq.xi_max();

        Tscal xi            = gamma_ad * u_guess;
        xi                  = sham::has_nan_or_inf(xi) ? hi : sycl::clamp(xi, lo, hi);
        u32 iterations      = 0;
        bool converged      = false;
        bool exact_solution = (hi == lo); // K = 0: xi = 0 exactly

        if (exact_solution) {
            xi        = 0;
            converged = true;
        }

        while (!converged && iterations < max_iter) {
            iterations++;

            Tscal f, df;
            eq.f_and_derivative(xi, f, df);

            if (f == 0) {
                converged = true;
                break;
            }

            // f decreases through the root: f > 0 means the root is above xi
            if (f > 0) {
                lo = xi;
            } else {
                hi = xi;
            }

            // the bracket ends are admissible: once converged, the step f / df can be below half
            // an ulp, giving xi_new == xi, which has just become lo or hi. A NaN step (df = 0)
            // fails both comparisons and bisects.
            Tscal xi_new = xi - f / df;
            if (!(xi_new >= lo && xi_new <= hi)) {
                xi_new = Tscal(0.5) * (lo + hi);
            }

            converged = sycl::fabs(xi_new - xi) <= tol * xi_new;
            xi        = xi_new;
        }

        Tscal w       = Tscal(1) + xi;
        Tscal lorentz = eq.lorentz(xi);
        Tscal rho     = eq.rhostar_on_sqrtg / lorentz;
        Tscal u       = xi / gamma_ad;

        ret.prim.rho      = rho;
        ret.prim.u        = u;
        ret.prim.pressure = (gamma_ad - Tscal(1)) * rho * u;
        ret.prim.enthalpy = w;
        ret.prim.lorentz  = lorentz;
        ret.prim.vel      = (d.alpha / (w * lorentz)) * mom_up - d.beta_up;

        ret.iterations = iterations;
        ret.status     = converged ? RecoveryStatus::Ok : RecoveryStatus::NotConverged;
        return ret;
    }

    /**
     * @brief Squared relativistic sound speed $ c_s^2 = \gamma P / (\rho w) $
     *
     * For an ideal gas $ c_s^2 = \gamma (\gamma - 1) u / (1 + \gamma u) < \gamma - 1 \le 1 $.
     */
    template<class Tscal>
    inline Tscal soundspeed_sq(Tscal gamma_ad, Tscal pressure, Tscal rho, Tscal enthalpy) {
        return gamma_ad * pressure / (rho * enthalpy);
    }

    /**
     * @brief Specific energy $ e = p_i v^i + \alpha (1 + u) / \Gamma $, eq. (10)
     *
     * The specific energy of eq. (6) written with the 3+1 quantities; for a stationary metric
     * $ \sum_a m_a e_a $ is conserved (eq. 15 with $ \Lambda = 0 $). For the conservation
     * diagnostics.
     */
    template<class Tscal>
    inline Tscal energy(
        const metrics::Decomposition3p1<Tscal> &d,
        sycl::vec<Tscal, 3> mom,
        const Primitives<Tscal> &prim) {
        return details::dot(mom, prim.vel) + d.alpha * (Tscal(1) + prim.u) / prim.lorentz;
    }

} // namespace shamphys::grhydro
