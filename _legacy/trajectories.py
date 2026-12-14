"""Legacy EF geodesic integrator (unused; kept for reference).

Superseded by compute_image.py (Binet orbit integration for the image
pipeline) and compute_penrose.py / compute_collapse.py (EF-time tracking
for the Penrose diagrams).
"""
import numpy as np
from scipy.integrate import solve_ivp

def r_star(r):
    """Calculates the Tortoise coordinate."""
    return r + 2.0 * np.log(np.abs(r / 2.0 - 1.0))

def compute_null_geodesics(r0=6.0, b_max_ratio=1.5, num_b=30, lambda_max=5000.0, r_max=50.0, r_min=1.5):
    """
    Integrates exact null geodesics using Eddington-Finkelstein coordinates.
    Computes and prints analytic redshift/blueshift factors for captured rays.
    Returns a list of (r_path, coord_path, is_v, is_captured) tuples.
    """
    bcrit = 3.0 * np.sqrt(3.0)
    b_vals = np.linspace(1e-5, bcrit * b_max_ratio, num_b)
    trajectories = []
    
    t0 = 0.0
    v0 = t0 + r_star(r0)
    u0 = t0 - r_star(r0)
    
    # Pre-calculate outer observer's local energy (E = 1 at infinity)
    E_out = 1.0 / np.sqrt(1.0 - 2.0 / r0)
    
    # ---------------------------------------------------------
    # SCIPY EVENT FUNCTIONS
    # ---------------------------------------------------------
    def event_turning_point(lam, state, direction, b):
        r = state[0]
        return 1.0 - (b**2 / r**2) * (1.0 - 2.0 / r)
    event_turning_point.terminal = True
    
    def event_singularity(lam, state, direction, b): 
        return state[0] - 0.01
    event_singularity.terminal = True
    
    def event_escape(lam, state, direction, b): 
        return state[0] - r_max
    event_escape.terminal = True
    
    evts = [event_turning_point, event_singularity, event_escape]
    # ---------------------------------------------------------
        
    def deriv(lam, state, direction, b):
        """The regularized Eddington-Finkelstein geodesic equations."""
        r, coord, phi = state
        if r < 0.01: 
            return [0.0, 0.0, 0.0]
        
        R = 1.0 - (b**2 / r**2) * (1.0 - 2.0 / r)
        if R < 0: R = 0.0 
        
        dr = -np.sqrt(R) if direction == 'in' else np.sqrt(R)
        dcoord = (b**2 / r**2) / (1.0 + np.sqrt(R))
        dphi = (b / r**2) / (1.0 + np.sqrt(R))
        
        return [dr, dcoord, dphi]

    print(f"\n--- Calculating Redshifts for captured rays at r_min = {r_min} ---")

    captured_bs = []
    captured_phis = []

    for b in b_vals:
        is_cap = b < bcrit
        
        # Analytic Energy Shifts for Captured Rays
        if is_cap:
            # Inner observer energy projection
            E_in = np.sqrt(1.0 / (2.0 / r_min - 1.0) + (b**2) / (r_min**2))
            
            g_infalling = E_in / E_out  # Observer at r_min sees photon from r0
            g_outgoing = E_out / E_in   # Observer at r0 sees photon from r_min (White Hole)
            
            print(f"b = {b:.3f} | Infalling g-factor: {g_infalling:.3f} | Outgoing WH g-factor: {g_outgoing:.3f}")
        
        # ==========================================
        # 1. FORWARD TRACE (Future Infinity / Black Hole)
        # ==========================================
        res_in = solve_ivp(deriv, [0, lambda_max], [r0, v0, 0.0], args=('in', b), 
                           events=evts, max_step=0.5, dense_output=True)
        trajectories.append((res_in.y[0], res_in.y[1], True, is_cap))
        
        if res_in.status == 1 and res_in.t_events[0].size > 0:
            rt, vt, phit = res_in.y[0][-1], res_in.y[1][-1], res_in.y[2][-1]
            ut = vt - 2 * r_star(rt)
            res_out = solve_ivp(deriv, [0, lambda_max], [rt, ut, phit], args=('out', b), 
                                events=evts, max_step=0.5, dense_output=True)
            trajectories.append((res_out.y[0], res_out.y[1], False, is_cap))
            
        # ==========================================
        # 2. BACKWARD TRACE (Past Infinity / White Hole)
        # ==========================================
        res_back = solve_ivp(deriv, [0, -lambda_max], [r0, u0, 0.0], args=('out', b), 
                             events=evts, max_step=0.5, dense_output=True)
        trajectories.append((res_back.y[0], res_back.y[1], False, is_cap))
        
        total_phi = res_back.y[2][-1]

        if res_back.status == 1 and res_back.t_events[0].size > 0:
            rt, ut, phit = res_back.y[0][-1], res_back.y[1][-1], res_back.y[2][-1]
            vt = ut + 2 * r_star(rt)
            res_back_in = solve_ivp(deriv, [0, -lambda_max], [rt, vt, phit], args=('in', b), 
                                    events=evts, max_step=0.5, dense_output=True)
            trajectories.append((res_back_in.y[0], res_back_in.y[1], True, is_cap))
            total_phi = res_back_in.y[2][-1]

        if is_cap:
            captured_bs.append(b)
            captured_phis.append(np.abs(total_phi))
            
    print("--------------------------------------------------------------\n")
    
    captured_bs = np.array(captured_bs)
    captured_phis = np.array(captured_phis)
    magnification = np.abs(np.gradient(captured_bs, captured_phis))
    
    print("--- Geometric Demagnification for White Hole Rays ---")
    for b, phi, mag in zip(captured_bs, captured_phis, magnification):
        print(f"b = {b:.4f} | Total Swept Angle: {phi:.2f} rad | Geometric Demagnification |db/dphi|: {mag:.2e}")
        
    return trajectories