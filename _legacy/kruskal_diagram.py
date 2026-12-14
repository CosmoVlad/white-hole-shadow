"""Kruskal-Szekeres diagram class, split off from diagram.py.

Not used by the pipeline.  It expects diagram.py and coordinates.py of the
repository root on the import path.
"""
import numpy as np
import matplotlib.pyplot as plt
from coordinates import schwarzschild_to_ks
from diagram import HandlerJaggedLine


def generate_jagged_line(u_orig, v_orig, amplitude=0.015, points=150):
    """
    Creates a jagged zig-zag effect uniformly along a curve.
    
    Args:
        u_orig (array_like): Base spatial coordinate array of the curve.
        v_orig (array_like): Base temporal coordinate array of the curve.
        amplitude (float, optional): The orthogonal deviation distance. Defaults to 0.015.
        points (int, optional): The resolution of the generated line. Defaults to 150.
        
    Returns:
        tuple: The (u_sing, v_sing) arrays mapped with the jagged amplitude offset.
    """
    dp = np.hypot(np.diff(u_orig), np.diff(v_orig))
    s = np.insert(np.cumsum(dp), 0, 0)
    
    s_uniform = np.linspace(0, s[-1], points)
    u_sing = np.interp(s_uniform, s, u_orig)
    v_sing = np.interp(s_uniform, s, v_orig)
    
    du = np.gradient(u_sing)
    dv = np.gradient(v_sing)
    norm = np.hypot(du, dv)
    norm[norm == 0] = 1e-10
    
    nx = -dv / norm
    ny = du / norm
    zigzag = amplitude * (np.arange(len(u_sing)) % 2 * 2 - 1)
    
    return u_sing + nx * zigzag, v_sing + ny * zigzag


class KruskalDiagram:
    """
    A class establishing coordinate rendering directly traversing the flat Kruskal-Szekeres 
    (U, V) uncompactified geometry planes bounded to explicit manual axis limits.
    """
    def __init__(self, uv_limit=15.0):
        """
        Initializes the Kruskal limit parameters mapping physical infinite expansions 
        into discrete bounds without arctangent conformal wrapping.
        
        Args:
            uv_limit (float, optional): Physical plot domain enforcing bounding box sizes. Defaults to 15.0.
        """
        self.uv_limit = uv_limit
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.set_aspect('equal')
        self.ax.set_xlim(-uv_limit, uv_limit)
        self.ax.set_ylim(-uv_limit, uv_limit)
        self._draw_background()

    def _draw_background(self):
        """
        Calculates equivalent rendering grid coordinates translating directly from 
        Schwarzschild mappings straight to unshifted native KS vectors across all four regimes.
        """
        t_sweep = np.linspace(-15, 15, 2000)

        U_sing = np.linspace(-self.uv_limit*2, self.uv_limit*2, 1000)
        V_bh = np.sqrt(1 + U_sing**2)
        V_wh = -np.sqrt(1 + U_sing**2)
        
        U_jag_bh, V_jag_bh = generate_jagged_line(U_sing, V_bh, amplitude=0.15, points=300)
        U_jag_wh, V_jag_wh = generate_jagged_line(U_sing, V_wh, amplitude=0.15, points=300)
        
        self.line_sing, = self.ax.plot(U_jag_bh, V_jag_bh, color='#0066ff', linewidth=2.0, label=r'Singularity ($r=0$)')
        self.ax.plot(U_jag_wh, V_jag_wh, color='#0066ff', linewidth=2.0)
        
        U_horiz = np.array([-self.uv_limit*2, self.uv_limit*2])
        self.ax.plot(U_horiz, U_horiz, color='black', linestyle='--', linewidth=1.6, label=r'Horizons ($r=2M$)')
        self.ax.plot(U_horiz, -U_horiz, color='black', linestyle='--', linewidth=1.6)

        r_out = [2.1, 2.5, 3, 4, 6, 10]
        r_in = [0.2, 0.8, 1.5, 1.9]

        grid_color = 'gray'
        grid_alpha = 0.4
        grid_lw = 1.0

        for r in r_out:
            U, V = schwarzschild_to_ks(t_sweep, np.full_like(t_sweep, r), hemisphere='right')
            self.ax.plot(U, V, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)

        for r in r_in:
            U, V = schwarzschild_to_ks(t_sweep, np.full_like(t_sweep, r), hemisphere='right')
            self.ax.plot(U, V, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)
            
            U_wh, V_wh = schwarzschild_to_ks(t_sweep, np.full_like(t_sweep, r), hemisphere='left')
            self.ax.plot(U_wh, V_wh, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)

        t_vals = [-10, -5, -2, 0, 2, 5, 10]
        r_sweep_out = np.exp(np.linspace(np.log(2.001), np.log(1000), 2000))
        r_sweep_in = np.linspace(0.001, 1.999, 1000)

        for t in t_vals:
            U, V = schwarzschild_to_ks(np.full_like(r_sweep_out, t), r_sweep_out, hemisphere='right')
            self.ax.plot(U, V, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)
            
            U, V = schwarzschild_to_ks(np.full_like(r_sweep_in, t), r_sweep_in, hemisphere='right')
            self.ax.plot(U, V, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)

            U_wh, V_wh = schwarzschild_to_ks(np.full_like(r_sweep_in, t), r_sweep_in, hemisphere='left')
            self.ax.plot(U_wh, V_wh, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)

        self.ax.legend(handler_map={self.line_sing: HandlerJaggedLine()}, loc='upper right', frameon=False)

    def add_trajectory(self, t, r, hemisphere='right', color='blue', lw=2, alpha=1.0):
        """
        Projects a 4-dimensional spatial trajectory onto the uncompactified Kruskal plane.
        
        Args:
            t (array_like): Schwarzschild time data path.
            r (array_like): Schwarzschild radial data path.
            hemisphere (str, optional): Target rendering plane coordinate transformation identifier. Defaults to 'right'.
            color (str, optional): Color of the trajectory line. Defaults to 'blue'.
            lw (float, optional): Trace linewidth. Defaults to 2.
            alpha (float, optional): Line transparency. Defaults to 1.0.
            
        Returns:
            Line2D: The plotted line artist.
        """
        t = np.asarray(t)
        r = np.asarray(r)

        U, V = schwarzschild_to_ks(t, r, hemisphere=hemisphere)
        
        line, = self.ax.plot(U, V, color=color, linewidth=lw, alpha=alpha)
        
        return line

    def save(self, filename):
        """
        Extracts and stores the finished plot directly matching explicit boundary conditions.
        
        Args:
            filename (str): The desired export path string ending in a compatible extension.
        """
        self.fig.tight_layout()
        self.fig.savefig(filename, dpi=200, bbox_inches='tight')

    def show(self):
        """Triggers local display of the finished matplotlib figure instance."""
        plt.show()
