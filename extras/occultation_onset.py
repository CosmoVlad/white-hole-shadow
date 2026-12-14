"""Inclination at which the disk starts to hide the white-hole spot (Section 3.2).

The onset follows from the critical orbit: the disk hides a part of the
spot once a ray on the critical curve reaches the inner edge of the disk
before it crosses the equatorial plane behind the black hole.  For the
inner edge at r = 6 the closed form below gives 34.1 degrees.  The script
also scans the fraction of the shadow (b < b_c) hidden by the disk in the
rendered image.

    python extras/occultation_onset.py [--scan 30 40 1] [--resolution 512]
"""
import argparse
import contextlib
import copy
import io

import numpy as np

import _common
from compute_image import BCRIT, compute_observer_image


def critical_orbit_angle(r):
    """Angle swept by the critical orbit from infinity down to the radius r > 3.

    1/r = -1/6 + (1/2) tanh^2[(Phi_inf - Phi)/2] on the critical orbit.
    """
    return 2.0 * (np.arctanh(np.sqrt((1.0 / r + 1.0 / 6.0) * 2.0)) - np.arctanh(1.0 / np.sqrt(3.0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--scan', type=float, nargs=3, default=[30.0, 40.0, 1.0],
                        metavar=('START', 'STOP', 'STEP'), help='inclinations of the scan [deg]')
    parser.add_argument('--resolution', type=int, default=512, help='pixels per side')
    args = parser.parse_args()

    config, library = _common.load_setup()
    r_in = float(config['physics']['r_in'])
    onset = 90.0 - np.degrees(critical_orbit_angle(r_in))
    print(f"critical orbit through r = {r_in:g} (distant observer): onset at {onset:.2f} deg")

    print(f"hidden fraction of the shadow in the image ({args.resolution} pixels per side)")
    for inclination in np.arange(args.scan[0], args.scan[1] + 1e-9, args.scan[2]):
        cfg = copy.deepcopy(config)
        cfg['physics']['inclination_deg'] = float(inclination)
        with contextlib.redirect_stdout(io.StringIO()):
            Alpha, Beta, images = compute_observer_image(library, cfg, resolution=args.resolution)
        shadow = np.hypot(Alpha, Beta) < BCRIT
        hidden = 1.0 - np.count_nonzero(images['spot'] > 0) / np.count_nonzero(shadow)
        print(f"   {inclination:5.1f} deg: {100.0 * hidden:6.2f} %")


if __name__ == '__main__':
    main()
