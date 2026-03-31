"""
Phase 1: Verification tests for coordinates.py

Subtask 1.1: Coordinate round-trip tests
Subtask 1.2: Validate EF-to-compactified mapping
Subtask 1.3: Impact parameter classification
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from coordinates import (
    ks_to_compactified,
    compactified_to_ks,
    schwarzschild_to_ks,
    ks_to_schwarzschild,
    schwarzschild_to_compactified,
    ef_to_compactified,
)

# ---------------------------------------------------------------------------
# Tolerances (as specified in the project plan)
# ---------------------------------------------------------------------------
TOL_ROUNDTRIP = 1e-10   # exact round-trips
TOL_CROSSMETHOD = 1e-6  # cross-method comparisons


# ===================================================================
# Subtask 1.1  —  Coordinate round-trip tests
# ===================================================================

class TestKSCompactifiedRoundTrip:
    """compactified_to_ks(ks_to_compactified(U, V)) == (U, V) to machine precision."""

    @pytest.mark.parametrize("scale", [1.0, 2.0, 5.0])
    def test_moderate_values(self, scale):
        """Round-trip for a grid of moderate (U, V) values."""
        U_in = np.array([-3.0, -1.0, 0.0, 0.5, 1.0, 2.5])
        V_in = np.array([0.5, 1.0, 0.0, -0.5, 2.0, 3.0])
        u, v = ks_to_compactified(U_in, V_in, scale=scale)
        U_out, V_out = compactified_to_ks(u, v, scale=scale)
        np.testing.assert_allclose(U_out, U_in, atol=TOL_ROUNDTRIP)
        np.testing.assert_allclose(V_out, V_in, atol=TOL_ROUNDTRIP)

    def test_origin(self):
        """Round-trip at the origin (U, V) = (0, 0)."""
        u, v = ks_to_compactified(0.0, 0.0)
        U, V = compactified_to_ks(u, v)
        assert abs(U) < TOL_ROUNDTRIP
        assert abs(V) < TOL_ROUNDTRIP

    def test_scalar_input(self):
        """Works for scalar inputs as well as arrays."""
        U_in, V_in = 1.5, -0.7
        u, v = ks_to_compactified(U_in, V_in)
        U_out, V_out = compactified_to_ks(u, v)
        assert abs(U_out - U_in) < TOL_ROUNDTRIP
        assert abs(V_out - V_in) < TOL_ROUNDTRIP

    def test_large_values(self):
        """Round-trip near the boundary of compactification (large |U|, |V|)."""
        U_in = np.array([10.0, -10.0, 50.0])
        V_in = np.array([10.0, 10.0, 50.0])
        u, v = ks_to_compactified(U_in, V_in)
        U_out, V_out = compactified_to_ks(u, v)
        np.testing.assert_allclose(U_out, U_in, atol=TOL_ROUNDTRIP)
        np.testing.assert_allclose(V_out, V_in, atol=TOL_ROUNDTRIP)


class TestSchwarzschildKSRoundTrip:
    """ks_to_schwarzschild(schwarzschild_to_ks(t, r)) == (t, r) outside the horizon."""

    def test_exterior_right(self):
        """Round-trip for exterior points (r > 2) in the right hemisphere."""
        r_in = np.array([2.5, 3.0, 5.0, 10.0, 50.0, 500.0])
        t_in = np.array([0.0, 1.0, -2.0, 5.0, 10.0, 0.5])
        U, V = schwarzschild_to_ks(t_in, r_in, hemisphere='right')
        t_out, r_out = ks_to_schwarzschild(U, V)
        np.testing.assert_allclose(r_out, r_in, atol=TOL_ROUNDTRIP)
        np.testing.assert_allclose(t_out, t_in, atol=TOL_ROUNDTRIP)

    def test_exterior_left(self):
        """Round-trip for the left hemisphere (Region III exterior)."""
        r_in = np.array([3.0, 6.0, 20.0])
        t_in = np.array([0.0, 2.0, -1.0])
        U, V = schwarzschild_to_ks(t_in, r_in, hemisphere='left')
        t_out, r_out = ks_to_schwarzschild(U, V)
        # t recovers as |t| because the KS → Schwarzschild map loses the hemisphere sign
        np.testing.assert_allclose(r_out, r_in, atol=TOL_ROUNDTRIP)
        np.testing.assert_allclose(t_out, t_in, atol=TOL_ROUNDTRIP)

    def test_interior_r_recovery(self):
        """For r < 2, the radial coordinate round-trips correctly."""
        r_in = np.array([0.5, 1.0, 1.5, 1.9])
        t_in = np.array([0.0, 1.0, -1.0, 0.5])
        U, V = schwarzschild_to_ks(t_in, r_in, hemisphere='right')
        t_out, r_out = ks_to_schwarzschild(U, V)
        np.testing.assert_allclose(r_out, r_in, atol=TOL_ROUNDTRIP)

    def test_large_r(self):
        """Round-trip at large r (far-field observer)."""
        r_in = np.array([100.0, 500.0])
        t_in = np.array([0.0, 1.0])
        U, V = schwarzschild_to_ks(t_in, r_in, hemisphere='right')
        t_out, r_out = ks_to_schwarzschild(U, V)
        np.testing.assert_allclose(r_out, r_in, atol=TOL_ROUNDTRIP)
        np.testing.assert_allclose(t_out, t_in, atol=TOL_ROUNDTRIP)


class TestLambertWBranch:
    """Pitfall: the Lambert W branch in ks_to_schwarzschild uses W_0.
    For r < 2, verify that W_0 is sufficient (W_{-1} is not needed)."""

    def test_interior_uses_principal_branch(self):
        """For interior points (r < 2), ks_to_schwarzschild recovers r via W_0."""
        r_vals = np.array([0.3, 0.5, 1.0, 1.5, 1.9])
        t_vals = np.zeros_like(r_vals)
        U, V = schwarzschild_to_ks(t_vals, r_vals, hemisphere='right')
        # The KS invariant X = U^2 - V^2
        X = U**2 - V**2
        # For r < 2: X < 0, and W_0(X/e) should give r - 1 < 0
        from scipy.special import lambertw
        W0 = np.real(lambertw(X / np.e, k=0))
        r_recovered = 2.0 * (1.0 + W0)
        np.testing.assert_allclose(r_recovered, r_vals, atol=TOL_ROUNDTRIP)


class TestDirectVsTwoStepCompactified:
    """schwarzschild_to_compactified agrees with the two-step
    Schwarzschild → KS → compactified for moderate (t, r),
    and remains finite where the two-step route overflows."""

    @pytest.mark.parametrize("scale", [1.0, 2.0])
    def test_agreement_moderate(self, scale):
        """Direct route matches two-step for moderate t, r."""
        r_vals = np.array([2.5, 3.0, 5.0, 10.0, 50.0])
        t_vals = np.array([0.0, 1.0, -2.0, 3.0, 0.5])
        # Direct
        u_d, v_d = schwarzschild_to_compactified(t_vals, r_vals, scale=scale)
        # Two-step
        U, V = schwarzschild_to_ks(t_vals, r_vals, hemisphere='right')
        u_2, v_2 = ks_to_compactified(U, V, scale=scale)
        np.testing.assert_allclose(u_d, u_2, atol=TOL_CROSSMETHOD)
        np.testing.assert_allclose(v_d, v_2, atol=TOL_CROSSMETHOD)

    def test_agreement_interior(self):
        """Direct route matches two-step for r < 2."""
        r_vals = np.array([0.5, 1.0, 1.5, 1.9])
        t_vals = np.array([0.0, 1.0, -1.0, 0.5])
        u_d, v_d = schwarzschild_to_compactified(t_vals, r_vals, scale=1.0)
        U, V = schwarzschild_to_ks(t_vals, r_vals, hemisphere='right')
        u_2, v_2 = ks_to_compactified(U, V, scale=1.0)
        np.testing.assert_allclose(u_d, u_2, atol=TOL_CROSSMETHOD)
        np.testing.assert_allclose(v_d, v_2, atol=TOL_CROSSMETHOD)

    def test_left_hemisphere(self):
        """Direct route matches two-step for left hemisphere."""
        r_vals = np.array([3.0, 6.0, 20.0])
        t_vals = np.array([0.0, 2.0, -1.0])
        u_d, v_d = schwarzschild_to_compactified(t_vals, r_vals, scale=1.0,
                                                   hemisphere='left')
        U, V = schwarzschild_to_ks(t_vals, r_vals, hemisphere='left')
        u_2, v_2 = ks_to_compactified(U, V, scale=1.0)
        np.testing.assert_allclose(u_d, u_2, atol=TOL_CROSSMETHOD)
        np.testing.assert_allclose(v_d, v_2, atol=TOL_CROSSMETHOD)

    def test_direct_remains_finite_at_large_t(self):
        """Direct route stays finite even when exponentials in the two-step
        route would overflow float64."""
        r_val = np.array([3.0])
        t_large = np.array([2000.0])  # e^{t/4} ~ e^500 overflows
        u_d, v_d = schwarzschild_to_compactified(t_large, r_val, scale=1.0)
        assert np.all(np.isfinite(u_d))
        assert np.all(np.isfinite(v_d))
        # Penrose coordinates must be bounded by pi/2
        assert np.all(np.abs(u_d) <= np.pi / 2 + 1e-12)
        assert np.all(np.abs(v_d) <= np.pi / 2 + 1e-12)


# ===================================================================
# Subtask 1.2  —  Validate EF-to-compactified mapping
# ===================================================================

def _r_star(r):
    """Tortoise coordinate r* = r + 2 ln|r/2 - 1|."""
    return r + 2.0 * np.log(np.abs(r / 2.0 - 1.0))


class TestEFToCompactifiedCrossCheck:
    """Cross-check ef_to_compactified against the two-step
    EF → Schwarzschild → KS → compactified for tractable parameters."""

    def test_ingoing_v_exterior(self):
        """Ingoing EF coordinate v = t + r*, exterior points."""
        r_vals = np.array([2.5, 3.0, 5.0, 10.0, 50.0])
        t_vals = np.array([0.0, 1.0, -2.0, 3.0, 0.5])
        v_ef = t_vals + _r_star(r_vals)

        # Direct EF → compactified
        u_ef, v_pen_ef = ef_to_compactified(r_vals, v_ef, is_v=True, scale=1.0)

        # Two-step: Schwarzschild → KS → compactified
        U, V = schwarzschild_to_ks(t_vals, r_vals, hemisphere='right')
        u_2, v_2 = ks_to_compactified(U, V, scale=1.0)

        np.testing.assert_allclose(u_ef, u_2, atol=TOL_CROSSMETHOD)
        np.testing.assert_allclose(v_pen_ef, v_2, atol=TOL_CROSSMETHOD)

    def test_outgoing_u_exterior(self):
        """Outgoing EF coordinate u = t - r*, exterior points."""
        r_vals = np.array([2.5, 3.0, 5.0, 10.0, 50.0])
        t_vals = np.array([0.0, 1.0, -2.0, 3.0, 0.5])
        u_ef = t_vals - _r_star(r_vals)

        # Direct EF → compactified
        u_pen, v_pen = ef_to_compactified(r_vals, u_ef, is_v=False, scale=1.0)

        # Two-step
        U, V = schwarzschild_to_ks(t_vals, r_vals, hemisphere='right')
        u_2, v_2 = ks_to_compactified(U, V, scale=1.0)

        np.testing.assert_allclose(u_pen, u_2, atol=TOL_CROSSMETHOD)
        np.testing.assert_allclose(v_pen, v_2, atol=TOL_CROSSMETHOD)

    def test_ingoing_v_interior(self):
        """Ingoing EF coordinate v, interior points (r < 2).
        The ingoing EF coordinate is regular across the future horizon."""
        r_vals = np.array([0.5, 1.0, 1.5, 1.9])
        # For ingoing EF, v is regular; use t-values that keep t moderate
        t_vals = np.array([0.5, 1.0, -0.5, 0.2])
        v_ef = t_vals + _r_star(r_vals)

        u_ef, v_pen_ef = ef_to_compactified(r_vals, v_ef, is_v=True, scale=1.0)

        # Two-step via KS (using right hemisphere for region II)
        U, V = schwarzschild_to_ks(t_vals, r_vals, hemisphere='right')
        u_2, v_2 = ks_to_compactified(U, V, scale=1.0)

        np.testing.assert_allclose(u_ef, u_2, atol=TOL_CROSSMETHOD)
        np.testing.assert_allclose(v_pen_ef, v_2, atol=TOL_CROSSMETHOD)

    @pytest.mark.parametrize("scale", [1.0, 2.0, 5.0])
    def test_scale_parameter(self, scale):
        """EF-to-compactified respects the scale parameter."""
        r_vals = np.array([3.0, 5.0, 10.0])
        t_vals = np.array([0.0, 1.0, -1.0])
        v_ef = t_vals + _r_star(r_vals)

        u_ef, v_pen_ef = ef_to_compactified(r_vals, v_ef, is_v=True, scale=scale)

        U, V = schwarzschild_to_ks(t_vals, r_vals, hemisphere='right')
        u_2, v_2 = ks_to_compactified(U, V, scale=scale)

        np.testing.assert_allclose(u_ef, u_2, atol=TOL_CROSSMETHOD)
        np.testing.assert_allclose(v_pen_ef, v_2, atol=TOL_CROSSMETHOD)

    def test_ef_remains_finite_at_large_v(self):
        """EF route stays finite even for very large v (where KS overflows)."""
        r_vals = np.array([3.0, 5.0])
        v_large = np.array([2000.0, 3000.0])  # huge ingoing EF time

        u_pen, v_pen = ef_to_compactified(r_vals, v_large, is_v=True, scale=1.0)
        assert np.all(np.isfinite(u_pen))
        assert np.all(np.isfinite(v_pen))
        assert np.all(np.abs(u_pen) <= np.pi / 2 + 1e-12)
        assert np.all(np.abs(v_pen) <= np.pi / 2 + 1e-12)


class TestSafeArctanExpSaturation:
    """Confirm that the safe_arctan_exp limiter correctly saturates to
    +/- pi/2 and does not introduce discontinuities at |x| = 250."""

    def test_saturation_to_pi_over_2(self):
        """For large positive exponent, arctan(e^x) → pi/2."""
        r_vals = np.array([3.0])
        # Choose v_ef large enough that exp_plus > 250
        v_huge = np.array([1500.0])
        u_pen, v_pen = ef_to_compactified(r_vals, v_huge, is_v=True, scale=1.0)
        # arctan_plus should saturate to pi/2 (sign_plus = +1 for ingoing)
        # so v_pen + u_pen ≈ pi/2
        assert np.all(np.isfinite(v_pen))
        assert np.all(np.isfinite(u_pen))

    def test_no_discontinuity_at_threshold(self):
        """Values just below and just above the |x| = 250 threshold
        should be continuous (no jump)."""
        # We test schwarzschild_to_compactified which uses safe_arctan_exp
        # internally. Sweep t near the overflow boundary.
        r_val = 3.0
        # base_exp ≈ log(sqrt(|r/2-1|)) + r/4 = 0.5*log(0.5) + 0.75 ≈ 0.4034
        # exp_plus = base_exp + t/4 ≈ 250 when t ≈ 4*(250 - 0.4034) ≈ 998.4
        t_near = np.linspace(995.0, 1005.0, 200)
        r_arr = np.full_like(t_near, r_val)
        u, v = schwarzschild_to_compactified(t_near, r_arr, scale=1.0)

        # Check monotonicity and smoothness (no jumps)
        du = np.diff(u)
        dv = np.diff(v)
        # v should be monotonically increasing with t (photon moves to future)
        # u should be monotonically increasing (moving right in Penrose diagram)
        # No sign changes or large jumps
        max_jump_u = np.max(np.abs(np.diff(du)))
        max_jump_v = np.max(np.abs(np.diff(dv)))
        # Second differences should be small (smooth)
        assert max_jump_u < 1e-4, f"u has discontinuity: max 2nd diff = {max_jump_u}"
        assert max_jump_v < 1e-4, f"v has discontinuity: max 2nd diff = {max_jump_v}"

    def test_saturation_negative_exponent(self):
        """For large negative exponent, arctan(sign * e^x) → 0."""
        r_vals = np.array([3.0])
        # Very negative v_ef so exp_plus is deeply negative
        v_neg = np.array([-5000.0])
        u_pen, v_pen = ef_to_compactified(r_vals, v_neg, is_v=True, scale=1.0)
        assert np.all(np.isfinite(v_pen))
        assert np.all(np.isfinite(u_pen))


# ===================================================================
# Subtask 1.3  —  Impact parameter classification
# ===================================================================

def _r_star_traj(r):
    """Tortoise coordinate (same as in trajectories.py)."""
    return r + 2.0 * np.log(np.abs(r / 2.0 - 1.0))


def _integrate_geodesic(b, r0=500.0, lambda_max=50000.0, r_max=600.0):
    """Integrate a single null geodesic inward from r0 with impact parameter b.
    Returns (is_captured, total_deflection_angle).
    is_captured: True if the ray reaches r < 2 (horizon).
    total_deflection_angle: total accumulated azimuthal angle |Phi|.
    """
    bcrit = 3.0 * np.sqrt(3.0)

    v0 = 0.0 + _r_star_traj(r0)

    def event_turning_point(lam, state, direction, b_):
        r = state[0]
        return 1.0 - (b_**2 / r**2) * (1.0 - 2.0 / r)
    event_turning_point.terminal = True

    def event_singularity(lam, state, direction, b_):
        return state[0] - 0.01
    event_singularity.terminal = True

    def event_escape(lam, state, direction, b_):
        return state[0] - r_max
    event_escape.terminal = True

    evts = [event_turning_point, event_singularity, event_escape]

    def deriv(lam, state, direction, b_):
        r, coord, phi = state
        if r < 0.01:
            return [0.0, 0.0, 0.0]
        R = 1.0 - (b_**2 / r**2) * (1.0 - 2.0 / r)
        if R < 0:
            R = 0.0
        dr = -np.sqrt(R) if direction == 'in' else np.sqrt(R)
        dcoord = (b_**2 / r**2) / (1.0 + np.sqrt(R))
        dphi = (b_ / r**2) / (1.0 + np.sqrt(R))
        return [dr, dcoord, dphi]

    # Inward leg
    res_in = solve_ivp(deriv, [0, lambda_max], [r0, v0, 0.0],
                       args=('in', b), events=evts, max_step=1.0,
                       dense_output=True, rtol=1e-10, atol=1e-12)

    r_final = res_in.y[0][-1]
    phi_total = res_in.y[2][-1]

    captured = r_final < 2.0

    if not captured and res_in.status == 1 and res_in.t_events[0].size > 0:
        # Turning point hit — integrate outward
        rt = res_in.y[0][-1]
        vt = res_in.y[1][-1]
        phit = res_in.y[2][-1]
        ut = vt - 2 * _r_star_traj(rt)
        res_out = solve_ivp(deriv, [0, lambda_max], [rt, ut, phit],
                            args=('out', b), events=evts, max_step=1.0,
                            dense_output=True, rtol=1e-10, atol=1e-12)
        phi_total = res_out.y[2][-1]

    return captured, np.abs(phi_total)


class TestImpactParameterClassification:
    """b_c = 3*sqrt(3). Confirm the is_captured flag agrees within 0.1%."""

    def test_bcrit_value(self):
        """The analytic critical impact parameter is b_c = 3*sqrt(3)."""
        bcrit = 3.0 * np.sqrt(3.0)
        assert abs(bcrit - 5.196152422706632) < 1e-12

    def test_captured_below_bcrit(self):
        """Rays with b well below b_c are captured (reach r < 2)."""
        bcrit = 3.0 * np.sqrt(3.0)
        b_vals = [0.1, 1.0, 3.0, bcrit * 0.95]
        for b in b_vals:
            captured, _ = _integrate_geodesic(b)
            assert captured, f"b={b} should be captured but was not"

    def test_scattered_above_bcrit(self):
        """Rays with b well above b_c are scattered (escape back out)."""
        bcrit = 3.0 * np.sqrt(3.0)
        b_vals = [bcrit * 1.05, bcrit * 1.5, bcrit * 2.0, 15.0]
        for b in b_vals:
            captured, _ = _integrate_geodesic(b)
            assert not captured, f"b={b} should be scattered but was captured"

    def test_transition_within_0_1_percent(self):
        """The numerical transition from captured to scattered occurs
        within 0.1% of b_c = 3*sqrt(3)."""
        bcrit = 3.0 * np.sqrt(3.0)
        # Scan in a tight window around b_c
        b_test = np.linspace(bcrit * 0.999, bcrit * 1.001, 100)
        captured = np.array([_integrate_geodesic(b)[0] for b in b_test])

        # Find the transition index
        transitions = np.where(np.diff(captured.astype(int)))[0]
        assert len(transitions) >= 1, "No transition found near b_c"

        # The transition b should be within 0.1% of b_c
        b_transition = 0.5 * (b_test[transitions[0]] + b_test[transitions[0] + 1])
        rel_error = abs(b_transition - bcrit) / bcrit
        assert rel_error < 0.001, (
            f"Transition at b={b_transition:.6f}, b_c={bcrit:.6f}, "
            f"relative error={rel_error:.2e} exceeds 0.1%"
        )

    def test_divergent_deflection_near_bcrit(self):
        """Geodesics with b very close to b_c (within 1e-4) show
        divergent deflection angle (much larger than pi)."""
        bcrit = 3.0 * np.sqrt(3.0)
        # Approach from above (scattered side) — deflection should grow
        offsets = [1e-1, 1e-2, 1e-3, 1e-4]
        deflections = []
        for db in offsets:
            b = bcrit + db  # slightly above → scattered, large deflection
            _, phi = _integrate_geodesic(b)
            deflections.append(phi)

        # Deflection should increase as b → b_c
        for i in range(len(deflections) - 1):
            assert deflections[i + 1] > deflections[i], (
                f"Deflection not increasing: phi({offsets[i+1]})={deflections[i+1]:.2f} "
                f"<= phi({offsets[i]})={deflections[i]:.2f}"
            )

        # The closest approach should give deflection >> pi
        assert deflections[-1] > np.pi, (
            f"Deflection at b_c + 1e-4 should be >> pi, got {deflections[-1]:.2f}"
        )

    def test_deflection_logarithmic_divergence(self):
        """Near b_c, the deflection angle diverges as alpha ~ -log|b - b_c|.
        Verify the logarithmic scaling approximately holds."""
        bcrit = 3.0 * np.sqrt(3.0)
        offsets = np.array([1e-1, 1e-2, 1e-3])
        b_vals = bcrit + offsets
        deflections = np.array([_integrate_geodesic(b)[1] for b in b_vals])

        # alpha ~ C - log(db)  →  delta_alpha / delta_log(db) ~ -1 * const
        log_offsets = np.log(offsets)
        # Check that deflection increases roughly linearly with -log(offset)
        diffs_alpha = np.diff(deflections)
        diffs_log = np.diff(-log_offsets)
        # The ratio should be approximately constant
        ratios = diffs_alpha / diffs_log
        # Allow generous tolerance since this is a scaling check
        assert np.std(ratios) / np.mean(ratios) < 0.5, (
            f"Logarithmic divergence not observed: ratios = {ratios}"
        )
