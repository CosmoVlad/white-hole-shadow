"""
Phase 6 (Deferred): Collapse Spacetime

Implements the Birkhoff-truncated collapse spacetime:
  - Freely falling stellar surface R(tau) (cycloid solution).
  - Excises Regions III and IV from the Penrose diagram.
  - Re-runs geodesic classification against R(tau).
  - Produces the collapse Penrose diagram (no white hole, no past
    singularity).

This phase is independent of Phases 2–5 (eternal spacetime) and
operates on a different causal structure.

Usage:
    python compute_collapse.py
"""

from helpers import apply_global_plot_settings, load_config


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    # ------------------------------------------------------------------
    # Collapse spacetime Penrose diagram
    # ------------------------------------------------------------------
    # TODO: Implement R(tau) cycloid solution.
    # TODO: Excise Regions III/IV; shade stellar interior.
    # TODO: Re-run geodesic classification against R(tau).
    # TODO: Produce collapse Penrose diagram.
    # fig.savefig('figures/penrose_collapse.png', dpi=150, bbox_inches='tight')

    print("compute_collapse.py: not yet implemented (Phase 6)")


if __name__ == '__main__':
    main()
