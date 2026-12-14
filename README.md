### The glow of eternal black holes

Null-geodesic ray tracing on the maximally extended (eternal) Schwarzschild spacetime. The pipeline produces Penrose diagrams, observer-sky images of an eternal black hole surrounded by a thin accretion disk (including the central glow originating from near the past singularity), and the corresponding interferometric visibilities.

#### Links
- arXiv preprint: [2608.05270](https://arxiv.org/abs/2608.05270) (see below for the bibtex citation record)
- [*Diagram Zoomer*](https://cosmovlad.github.io/white-hole-shadow/): an interactive Penrose diagram of the eternal Schwarzschild spacetime, with the compactification scale driven by zooming.

#### Running the pipeline

The scripts require `numpy`, `scipy`, `matplotlib`, `pyyaml`, and `astropy` (plus `pytest` for the test suite). The figure labels are typeset with LaTeX, which therefore has to be installed as well. All physical and numerical parameters live in `config.yaml`. All lengths are in units of the black-hole mass $M$.

```
python main.py               # default stages (all but collapse)
python main.py <stage(s)>    # any of: image, penrose, visibility, constraints, collapse
```

Figures are written to `figures/`, intermediate data products to `data/`. The test suite runs with `pytest tests/`.

#### Figures of the paper

Each figure of the paper is made by one script, which can also be run on its own (for example, `python compute_image.py`). The image comes first, because it stores the library of geodesics in `data/`, and the two visibility scripts read that library.

| Figure | Script | File in `figures/` |
|---|---|---|
| Penrose diagrams, standard compactification | `compute_penrose_standard.py` | `penrose_standard_observers.png` |
| Penrose diagrams, rescaled compactification | `compute_penrose_rescaled.py` | `penrose_rescaled_geodesics.png` |
| Collapse spacetime and time translation | `compute_collapse.py` | `penrose_collapse.png` |
| Image on the observer's sky | `compute_image.py` | `observer_eternal_inferno.png` |
| Visibility of the disk, the photon ring, and the spot | `compute_visibility.py` | `visibility_per_feature.png` |
| Constraints in the $(r_m, T)$ plane | `compute_constraints.py` | `constraints_rm_T_230GHz.png` |
| Convergence of the visibilities | `compute_visibility_convergence.py` | `visibility_convergence.png` |
| Visibility of a black-body spot | `compute_planck_visibility.py` | `visibility_planck_spot.png` |

The two visibility scripts transform images of 4096 pixels per side. They take ≈1.5 min and ≈3 min, respectively, and ≈2 GB of memory each. The times are for a laptop with a 6-core Intel Core i7-10750H processor (2.6 GHz).

#### Checks and side numbers

The folder `extras/` holds the scripts behind the accuracy checks and the side numbers that the paper quotes without a figure, such as the accuracy of the geodesic library, the independent calculations of the visibilities, and the table of bounds on $r_m T$. They use the pipeline modules and the data products of the scripts above. See `extras/README.md` for the list.

#### Diagram Zoomer

The *Diagram Zoomer* lives in `docs/` (served via GitHub Pages). Its geodesic data file `docs/zoomer_data.js` is regenerated with `python export_zoomer.py`.

#### Bibtex entry for citations

```
@article{Strokov:2026ddf,
    author = "Strokov, Vladimir",
    title = "{The glow of eternal black holes}",
    eprint = "2608.05270",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "8",
    year = "2026"
}
```
