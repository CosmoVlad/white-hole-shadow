import numpy as np
from diagram import PenroseDiagram
from trajectories import compute_null_geodesics
from helpers import apply_global_plot_settings, load_config

def main():
    """
    Main execution routine for generating and rendering the Penrose Diagram.
    Initializes global plotting themes, plots trajectory lines over the Kruskal 
    grid boundaries mapped by capture state, and outputs the resulting graphic.
    """
    config = load_config()
    plot_settings = config.get('plot_settings', {})
    apply_global_plot_settings(plot_settings)

    diagram = PenroseDiagram(scale=2.0)
    
    rays = compute_null_geodesics(r0=6.0, b_max_ratio=1.5, num_b=30)
    
    for (r, coord, is_v, is_captured) in rays:
        color = 'hotpink' if is_captured else 'cornflowerblue'
        diagram.add_ef_trajectory(r, coord, is_v=is_v, color=color, lw=1.0, alpha=0.7)
    
    diagram.save('penrose_geodesics.png')
    print("Saved trajectory diagram to penrose_geodesics.png")

if __name__ == '__main__':
    main()