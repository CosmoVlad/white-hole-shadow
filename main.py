import numpy as np
from diagram import PenroseDiagram
from trajectories import compute_starburst_trajectories
from helpers import apply_global_plot_settings, load_config

def main():
    """
    Main execution routine for generating and rendering the Penrose Diagram.
    Initializes global plotting themes, plots trajectory lines over the Kruskal 
    grid boundaries, maps color features, and outputs the resulting graphic.
    """
    config = load_config()
    plot_settings = config.get('plot_settings', {})
    apply_global_plot_settings(plot_settings)

    diagram = PenroseDiagram(scale=5.0)
    
    rays = compute_starburst_trajectories(r0=7.0, iota=0., num_rays=200, lambda_max=150.0)
    
    last_lc = None
    for (t, r, theta) in rays:
        last_lc = diagram.add_trajectory(t, r, theta, hemisphere='right', cmap='viridis', lw=1.0)
        last_lc.set_alpha(0.7)
        
    if last_lc is not None:
        cbar = diagram.fig.colorbar(last_lc, ax=diagram.ax, shrink=0.7, pad=0.05)
        cbar.set_label(r"Polar Angle $\theta$", fontsize=14)
    
    diagram.save('penrose_scaled_starburst.png')
    print("Saved trajectory diagram to penrose_scaled_starburst.png")

if __name__ == '__main__':
    main()