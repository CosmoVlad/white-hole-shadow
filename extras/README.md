### Checks and side numbers

These scripts reproduce the accuracy checks and the side numbers that the paper quotes in the text. They are not needed for the figures. Run them from the repository root, after the pipeline scripts named in the third column:

```
python extras/<script>.py
```

Each script prints its numbers, and the longer ones also save their curves to `data/extras/`. The options of a script are listed by `python extras/<script>.py --help`.

| Script | What it gives | Needs | Time |
|---|---|---|---|
| `quoted_numbers.py` | Numbers that follow from closed-form expressions: the Kruskal radius of the observer, the angular size of a pixel, the conversion of $q$ to a baseline length, the scale $z$ of the spot, the sampling of the Fourier plane, and the intensities at the critical curve | `compute_image.py` | ≈1 s |
| `bounds_table.py` | Table of the bounds on $r_m T$, the ratios $(M/r_0)^2$ of the two sources, the flux at which the Rayleigh&ndash;Jeans and Wien formulas cross, and the Planck-star values | `compute_image.py` | ≈1 s |
| `occultation_onset.py` | Inclination at which the disk starts to hide the spot, from the critical orbit and from a scan of the image | `compute_image.py` | ≈5 s |
| `lookup_accuracy.py` | Accuracy of the emission radius looked up in the table $r(b, \Phi)$, for the direct image and for the photon ring | `compute_image.py` | ≈7 s |
| `image_geometry.py` | Extent of the direct image, width of the photon ring, shift of each feature from the projected center of the black hole | `compute_image.py` | ≈2 s |
| `library_checks.py` | Three checks of the geodesic library: the first integral along every ray, the total angle against a quadrature, and the step halving of a fixed-step integration | `compute_image.py` | ≈3 min |
| `mode_shares.py` | Share of $\langle\lvert V\rvert^2\rangle$ in the angular modes $m = 0$, $\lvert m\rvert = 1$, and $\lvert m\rvert \ge 2$ for the disk and the photon ring | `compute_image.py` | ≈6 min |
| `outer_radius.py` | Ratio of the ring visibility to the disk visibility for several outer radii of the disk | `compute_image.py` | ≈7 min |
| `focal_expansion_statistics.py` | Difference between the focal expansion of the photon ring and the FFT, baseline by baseline | `compute_visibility_convergence.py` | ≈1 s |
| `fourier_step.py` | Change of the FFT curves when the sampling step of the Fourier plane is halved | `compute_visibility_convergence.py` | ≈5 min |
| `mode_sum.py` | Sum of the Hankel transforms of the azimuthal modes, sampled directly in polar coordinates, against the FFT | `compute_visibility_convergence.py` | ≈18 min |

The times are for a laptop with a 6-core Intel Core i7-10750H processor (2.6 GHz). `fourier_step.py` and `outer_radius.py` need ≈2 GB of memory, as the visibility scripts do, and `mode_sum.py` ≈1 GB.

`_common.py` holds the pieces shared by the scripts.
