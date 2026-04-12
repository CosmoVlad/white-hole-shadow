import numpy as np
from scipy.special import lambertw

def ks_to_compactified(U, V, scale=1.):
    """
    Converts Kruskal-Szekeres coordinates (U, V) to compactified Penrose coordinates (u, v).
    
    Args:
        U (array_like): The spatial Kruskal-Szekeres coordinate.
        V (array_like): The temporal Kruskal-Szekeres coordinate.
        scale (float, optional): Scaling factor for the compactification algorithm. Defaults to 1.0.
        
    Returns:
        tuple: Compactified Penrose coordinates (u, v), bounded between -pi/2 and pi/2.
    """
    U, V = np.asarray(U), np.asarray(V)

    U = np.asarray(U) / scale
    V = np.asarray(V) / scale
    
    v = 0.5 * (np.arctan(V + U) + np.arctan(V - U))
    u = 0.5 * (np.arctan(V + U) - np.arctan(V - U))
    
    return u, v

def compactified_to_ks(u, v, scale=1.0):
    """
    Converts compactified Penrose coordinates (u, v) back to Kruskal-Szekeres coordinates (U, V).
    
    Args:
        u (array_like): The spatial compactified Penrose coordinate.
        v (array_like): The temporal compactified Penrose coordinate.
        scale (float, optional): Scaling factor to invert the compactification. Defaults to 1.0.
        
    Returns:
        tuple: Kruskal-Szekeres coordinates (U, V).
    """
    u, v = np.asarray(u), np.asarray(v)
    
    V = scale * 0.5 * (np.tan(v + u) + np.tan(v - u))
    U = scale * 0.5 * (np.tan(v + u) - np.tan(v - u))
    
    return U, V

def schwarzschild_to_ks(t, r, hemisphere='right'):
    """
    Converts Schwarzschild coordinates (t, r) to Kruskal-Szekeres coordinates (U, V).
    
    Args:
        t (array_like): The Schwarzschild time coordinate.
        r (array_like): The Schwarzschild radial coordinate.
        hemisphere (str, optional): Target mapping hemisphere ('right' for Regions I/II, 'left' for III/IV). Defaults to 'right'.
        
    Returns:
        tuple: Kruskal-Szekeres coordinates (U, V).
    """
    t, r = np.asarray(t), np.asarray(r)
    
    factor = np.sqrt(np.abs(r/2 - 1.0)) * np.exp(r / 4.)
    
    U_base = np.where(r >= 2, factor * np.cosh(t / 4.), factor * np.sinh(t / 4.))
    V_base = np.where(r >= 2, factor * np.sinh(t / 4.), factor * np.cosh(t / 4.))
    
    if hemisphere == 'left':
        return -U_base, -V_base
                 
    return U_base, V_base

def ks_to_schwarzschild(U, V):
    """
    Converts Kruskal-Szekeres coordinates (U, V) to Schwarzschild coordinates (t, r).
    
    Args:
        U (array_like): The spatial Kruskal-Szekeres coordinate.
        V (array_like): The temporal Kruskal-Szekeres coordinate.
        
    Returns:
        tuple: Schwarzschild coordinates (t, r).
    """
    U, V = np.asarray(U), np.asarray(V)
    
    X = U**2 - V**2
    r = 2.0 * (1.0 + np.real(lambertw(X / np.e)))

    with np.errstate(divide='ignore', invalid='ignore'):
        t = 2.0 * np.log(np.abs((U + V) / (U - V)))
        
    return t, r

def schwarzschild_to_compactified(t, r, scale=1.0, hemisphere='right', t_shift=0.0):
    """Schwarzschild (t, r) to compactified Penrose (u, v).

    Numerically stable: bypasses (U, V) to prevent catastrophic
    cancellation at large t.  A nonzero *t_shift* (set to t_obs in
    practice) implements a KS Lorentz boost (t -> t - t_shift) before
    compactification.
    """
    t = np.asarray(t, dtype=float) - t_shift
    r = np.asarray(r)
    
    with np.errstate(divide='ignore'):
        log_abs = np.where(r == 2.0, -np.inf, np.log(np.abs(r/2.0 - 1.0)))
        
    base_exp = 0.5 * log_abs + r/4.0 - np.log(scale)
    
    exp_plus = base_exp + t/4.0
    exp_minus = base_exp - t/4.0
    
    sign_plus = np.ones_like(r)
    sign_minus = np.where(r >= 2.0, -1.0, 1.0)
    
    if hemisphere == 'left':
        sign_plus *= -1.0
        sign_minus *= -1.0
        
    def safe_arctan_exp(sign, x):
        ans = np.zeros_like(x, dtype=float)
        # Safely handle float64 overflow bounds
        large_pos = x > 250
        large_neg = x < -250
        mid = ~(large_pos | large_neg)
        
        ans[large_pos] = sign[large_pos] * np.pi / 2.0
        ans[large_neg] = 0.0
        ans[mid] = np.arctan(sign[mid] * np.exp(x[mid]))
        return ans
        
    arctan_plus = safe_arctan_exp(sign_plus, exp_plus)
    arctan_minus = safe_arctan_exp(sign_minus, exp_minus)
    
    v = 0.5 * (arctan_plus + arctan_minus)
    u = 0.5 * (arctan_plus - arctan_minus)
    
    return u, v

def ef_to_compactified(r, coord, is_v=True, scale=1.0, t_shift=0.0):
    """Eddington-Finkelstein (r, v or u) to compactified Penrose (u, v).

    Numerically stable: bypasses float64 overflow for large EF
    coordinates.  A nonzero *t_shift* (set to t_obs in practice)
    applies a KS Lorentz boost (coord -> coord - t_shift) before
    compactification.
    """
    r = np.asarray(r)
    coord = np.asarray(coord, dtype=float) - t_shift
    
    with np.errstate(divide='ignore'):
        log_abs = np.where(r == 2.0, -np.inf, np.log(np.abs(r/2.0 - 1.0)))
        
    if is_v:
        # Ingoing v: V + U = e^{v/4}, V - U = (1 - r/2) e^{r/2} e^{-v/4}
        exp_plus  = coord / 4.0 - np.log(scale)
        sign_plus = np.ones_like(r)
        
        exp_minus  = log_abs + r / 2.0 - coord / 4.0 - np.log(scale)
        sign_minus = np.where(r >= 2.0, -1.0, 1.0)
    else:
        # Outgoing u: V + U = (r/2 - 1) e^{r/2} e^{u/4}, V - U = -e^{-u/4}
        exp_plus  = log_abs + r / 2.0 + coord / 4.0 - np.log(scale)
        sign_plus = np.where(r >= 2.0, 1.0, -1.0)
        
        exp_minus  = -coord / 4.0 - np.log(scale)
        sign_minus = -np.ones_like(r)

    def safe_arctan_exp(sign, x):
        ans = np.zeros_like(x, dtype=float)
        # Safely handle float64 overflow bounds
        large_pos = x > 250
        large_neg = x < -250
        mid = ~(large_pos | large_neg)
        
        ans[large_pos] = sign[large_pos] * np.pi / 2.0
        ans[large_neg] = 0.0
        ans[mid] = np.arctan(sign[mid] * np.exp(x[mid]))
        return ans

    arctan_plus = safe_arctan_exp(sign_plus, exp_plus)
    arctan_minus = safe_arctan_exp(sign_minus, exp_minus)
    
    v_pen = 0.5 * (arctan_plus + arctan_minus)
    u_pen = 0.5 * (arctan_plus - arctan_minus)
    
    return u_pen, v_pen