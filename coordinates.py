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
    r = 1.0 + np.real(lambertw(X / np.e))
    
    with np.errstate(divide='ignore', invalid='ignore'):
        t = 4.0 * np.log(np.abs((U + V) / (U - V)))
        
    return t, r