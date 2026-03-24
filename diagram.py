import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.legend_handler import HandlerLine2D
from coordinates import schwarzschild_to_ks, ks_to_compactified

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

class HandlerJaggedLine(HandlerLine2D):
    """
    Custom Matplotlib legend handler to draw jagged line representations properly 
    reflecting the singularity style in the plot legend.
    """
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        """Builds the custom artist bounds for the legend proxy."""
        _ = fontsize 
        x = np.linspace(-xdescent, width - xdescent, 11)
        y_center = (height - ydescent) / 2.0
        y = y_center + (height * 0.2) * (np.arange(len(x)) % 2 * 2 - 1)
        line = plt.Line2D(x, y)
        self.update_prop(line, orig_handle, legend)
        line.set_transform(trans)
        return [line]

class PenroseDiagram:
    """
    A class encapsulating the creation and rendering of a fully annotated 
    Schwarzschild Penrose Diagram mapping Kruskal-Szekeres coordinates into 
    a compactified conformal block.
    """
    def __init__(self, scale=1.0):
        """
        Initializes the Penrose Diagram parameters and generates the background grid.
        
        Args:
            scale (float, optional): Scaling modifier to track distant radii. Defaults to 1.0.
        """
        self.scale = scale
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        self._draw_background()

    def _draw_background(self):
        """
        Renders the static boundaries, horizons, singularity zig-zags, conformal 
        infinity markers, and spacetime coordinate grid lines forming the diagram.
        """
        t_sweep = np.linspace(-15, 15, 2000)
        t_raw = np.linspace(-15, 15, 1000)
        r_sing = np.zeros_like(t_raw)

        U_sing_bh, V_sing_bh = schwarzschild_to_ks(t_raw, r_sing, hemisphere='right')
        u_orig_bh, v_orig_bh = ks_to_compactified(U_sing_bh, V_sing_bh, scale=self.scale)
        u_jag_bh, v_jag_bh = generate_jagged_line(u_orig_bh, v_orig_bh)
        self.line_sing, = self.ax.plot(u_jag_bh, v_jag_bh, color='#ff3333', linewidth=2, label=r'Singularity ($r=0$)')

        U_sing_wh, V_sing_wh = schwarzschild_to_ks(t_raw, r_sing, hemisphere='left')
        u_orig_wh, v_orig_wh = ks_to_compactified(U_sing_wh, V_sing_wh, scale=self.scale)
        u_jag_wh, v_jag_wh = generate_jagged_line(u_orig_wh, v_orig_wh)
        self.ax.plot(u_jag_wh, v_jag_wh, color='#ff3333', linewidth=2)

        U_horiz = np.linspace(-1000, 1000, 2000)
        uh1, vh1 = ks_to_compactified(U_horiz, U_horiz, scale=self.scale)
        uh2, vh2 = ks_to_compactified(U_horiz, -U_horiz, scale=self.scale)
        self.ax.plot(uh1, vh1, color='black', linestyle='--', linewidth=2, label=r'Horizons ($r=2M$)')
        self.ax.plot(uh2, vh2, color='black', linestyle='--', linewidth=2)

        u_inf_right = np.linspace(np.pi/4, np.pi/2, 100)
        self.ax.plot(u_inf_right, np.pi/2 - u_inf_right, color='black', linestyle='-', linewidth=2)
        self.ax.plot(u_inf_right, u_inf_right - np.pi/2, color='black', linestyle='-', linewidth=2)

        u_inf_left = np.linspace(-np.pi/2, -np.pi/4, 100)
        self.ax.plot(u_inf_left, u_inf_left + np.pi/2, color='black', linestyle='-', linewidth=2)
        self.ax.plot(u_inf_left, -u_inf_left - np.pi/2, color='black', linestyle='-', linewidth=2)

        self.ax.text(3*np.pi/8 + 0.05, np.pi/8 + 0.05, r'$\mathscr{I}^+$', ha='center', va='center', rotation=-45)
        self.ax.text(3*np.pi/8 + 0.05, -np.pi/8 - 0.05, r'$\mathscr{I}^-$', ha='center', va='center', rotation=45)
        self.ax.text(np.pi/2 + 0.06, 0, r'$i^0$', ha='left', va='center')
        
        self.ax.text(np.pi/4 - 0.01, np.pi/4 + 0.06, r'$i^+$', ha='left', va='bottom')
        self.ax.text(np.pi/4 - 0.01, -np.pi/4 - 0.06, r'$i^-$', ha='left', va='top')

        self.ax.text(-3*np.pi/8 - 0.05, np.pi/8 + 0.05, r'$\mathscr{I}^+$', ha='center', va='center', rotation=45)
        self.ax.text(-3*np.pi/8 - 0.05, -np.pi/8 - 0.05, r'$\mathscr{I}^-$', ha='center', va='center', rotation=-45)
        self.ax.text(-np.pi/2 - 0.06, 0, r'$i^0$', ha='right', va='center')

        self.ax.text(-np.pi/4 - 0.01, np.pi/4 + 0.06, r'$i^+$', ha='left', va='bottom')
        self.ax.text(-np.pi/4 - 0.01, -np.pi/4 - 0.06, r'$i^-$', ha='left', va='top')

        r_out = [2.1, 2.5, 3, 4, 6, 10, 20, 50]
        r_in = [0.2, 0.8, 1.5, 1.9]

        grid_color = 'gray'
        grid_alpha = 0.4
        grid_lw = 1.0

        for r in r_out:
            U, V = schwarzschild_to_ks(t_sweep, np.full_like(t_sweep, r), hemisphere='right')
            u, v = ks_to_compactified(U, V, scale=self.scale)
            self.ax.plot(u, v, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)

        for r in r_in:
            U, V = schwarzschild_to_ks(t_sweep, np.full_like(t_sweep, r), hemisphere='right')
            u, v = ks_to_compactified(U, V, scale=self.scale)
            self.ax.plot(u, v, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)
            
            U_wh, V_wh = schwarzschild_to_ks(t_sweep, np.full_like(t_sweep, r), hemisphere='left')
            u_wh, v_wh = ks_to_compactified(U_wh, V_wh, scale=self.scale)
            self.ax.plot(u_wh, v_wh, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)

        t_vals = [-10, -5, -2, 0, 2, 5, 10]
        r_sweep_out = np.exp(np.linspace(np.log(2.001), np.log(1000), 2000))
        r_sweep_in = np.linspace(0.001, 1.999, 1000)

        for t in t_vals:
            U, V = schwarzschild_to_ks(np.full_like(r_sweep_out, t), r_sweep_out, hemisphere='right')
            u, v = ks_to_compactified(U, V, scale=self.scale)
            self.ax.plot(u, v, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)
            
            U, V = schwarzschild_to_ks(np.full_like(r_sweep_in, t), r_sweep_in, hemisphere='right')
            u, v = ks_to_compactified(U, V, scale=self.scale)
            self.ax.plot(u, v, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)

            U_wh, V_wh = schwarzschild_to_ks(np.full_like(r_sweep_in, t), r_sweep_in, hemisphere='left')
            u_wh, v_wh = ks_to_compactified(U_wh, V_wh, scale=self.scale)
            self.ax.plot(u_wh, v_wh, color=grid_color, alpha=grid_alpha, linewidth=grid_lw)

        self.ax.legend(handler_map={self.line_sing: HandlerJaggedLine()}, loc='upper right', frameon=False)

    def add_trajectory(self, t, r, theta, hemisphere='right', cmap='viridis', lw=2):
        """
        Projects a 4-dimensional spatial trajectory onto the 2D Penrose diagram mapping 
        polar inclination parameters across a normalized colormap block.
        
        Args:
            t (array_like): Schwarzschild time data path.
            r (array_like): Schwarzschild radial data path.
            theta (array_like): Polar angle mapping parameter dynamically linked to the colormap.
            hemisphere (str, optional): Target rendering plane coordinate transformation identifier. Defaults to 'right'.
            cmap (str, optional): Plotting colormap identifying variation across trace progression. Defaults to 'viridis'.
            lw (float, optional): Trace linewidth. Defaults to 2.
            
        Returns:
            LineCollection: The bound Matplotlib artist collection forming the trace layer.
        """
        t = np.asarray(t)
        r = np.asarray(r)
        theta = np.asarray(theta)

        U, V = schwarzschild_to_ks(t, r, hemisphere=hemisphere)
        u, v = ks_to_compactified(U, V, scale=self.scale)

        points = np.array([u, v]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        norm = plt.Normalize(0, np.pi)
        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=lw)
        
        lc.set_array(theta[:-1])
        
        self.ax.add_collection(lc)
        self.ax.autoscale_view()

        return lc

    def save(self, filename):
        """
        Extracts and stores the finished plot directly matching explicit boundary conditions.
        
        Args:
            filename (str): The desired export path string ending in a compatible extension.
        """
        self.fig.tight_layout()
        self.fig.savefig(filename, dpi=150, bbox_inches='tight')

    def show(self):
        """Triggers local display of the finished matplotlib figure instance."""
        plt.show()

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
        
        self.line_sing, = self.ax.plot(U_jag_bh, V_jag_bh, color='#ff3333', linewidth=2, label=r'Singularity ($r=0$)')
        self.ax.plot(U_jag_wh, V_jag_wh, color='#ff3333', linewidth=2)
        
        U_horiz = np.array([-self.uv_limit*2, self.uv_limit*2])
        self.ax.plot(U_horiz, U_horiz, color='black', linestyle='--', linewidth=2, label=r'Horizons ($r=2M$)')
        self.ax.plot(U_horiz, -U_horiz, color='black', linestyle='--', linewidth=2)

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

    def add_trajectory(self, t, r, theta, hemisphere='right', cmap='viridis', lw=2):
        """
        Projects a 4-dimensional spatial trajectory onto the uncompactified Kruskal plane mapping 
        polar inclination parameters across a normalized colormap block.
        
        Args:
            t (array_like): Schwarzschild time data path.
            r (array_like): Schwarzschild radial data path.
            theta (array_like): Polar angle mapping parameter dynamically linked to the colormap.
            hemisphere (str, optional): Target rendering plane coordinate transformation identifier. Defaults to 'right'.
            cmap (str, optional): Plotting colormap identifying variation across trace progression. Defaults to 'viridis'.
            lw (float, optional): Trace linewidth. Defaults to 2.
            
        Returns:
            LineCollection: The bound Matplotlib artist collection forming the trace layer.
        """
        t = np.asarray(t)
        r = np.asarray(r)
        theta = np.asarray(theta)

        U, V = schwarzschild_to_ks(t, r, hemisphere=hemisphere)
        
        points = np.array([U, V]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        norm = plt.Normalize(0, np.pi)
        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=lw)
        lc.set_array(theta[:-1])
        
        self.ax.add_collection(lc)

        return lc

    def save(self, filename):
        """
        Extracts and stores the finished plot directly matching explicit boundary conditions.
        
        Args:
            filename (str): The desired export path string ending in a compatible extension.
        """
        self.fig.tight_layout()
        self.fig.savefig(filename, dpi=150, bbox_inches='tight')

    def show(self):
        """Triggers local display of the finished matplotlib figure instance."""
        plt.show()
