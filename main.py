"""
Orchestrator: runs the pipeline scripts in sequence.

Usage:
    python main.py              # run all implemented phases
    python main.py image        # geodesic library + image only
    python main.py penrose      # Penrose diagram only
    python main.py visibility   # visibility analysis only
    python main.py collapse     # collapse diagrams only
"""

import sys

import compute_image
import compute_penrose
import compute_visibility
import compute_collapse
import compute_isoflux
import compute_constraints

STAGES = {
    'image':       compute_image.main,
    'penrose':     compute_penrose.main,
    'visibility':  compute_visibility.main,
    'collapse':    compute_collapse.main,
    'isoflux':     compute_isoflux.main,
    'constraints': compute_constraints.main,
}

ALL_ORDER = ['image', 'penrose', 'visibility', 'isoflux', 'constraints']  # collapse excluded by default


def main():
    requested = sys.argv[1:] if len(sys.argv) > 1 else ALL_ORDER

    for name in requested:
        if name not in STAGES:
            print(f"Unknown stage '{name}'. Choose from: {', '.join(STAGES)}")
            sys.exit(1)
        print(f"\n{'='*60}")
        print(f"  Running: {name}")
        print(f"{'='*60}\n")
        STAGES[name]()


if __name__ == '__main__':
    main()
