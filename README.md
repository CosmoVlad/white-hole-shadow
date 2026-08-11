### The glow of eternal black holes

Null-geodesic ray tracing on the maximally extended (eternal) Schwarzschild spacetime. The pipeline produces Penrose diagrams, observer-sky images of an eternal black hole surrounded by a thin accretion disk (including the central glow originating from near the past singularity), and the corresponding interferometric visibilities.

#### Links
- arXiv preprint: [2608.05270](https://arxiv.org/abs/2608.05270) (see below for the bibtex citation record)
- An interactive Penrose-diagram widget (preliminary name: *Diagram Zoomer*) is under development.

#### Running the pipeline

The scripts require `numpy`, `scipy`, `matplotlib`, and `pyyaml` (plus `pytest` for the test suite). All physical and numerical parameters live in `config.yaml`; all lengths are in units of the black-hole mass $M$.

```
python main.py               # full pipeline
python main.py <stage(s)>    # any of: image, penrose, visibility, isoflux, constraints, collapse
```

Figures are written to `figures/`, intermediate data products to `data/`. The test suite runs with `pytest tests/`.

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
