# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
import numpy as np
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.coordinates import Galactocentric, SkyCoord
from astropy.units import Quantity
from gammapy.utils.coordinates import (
    D_SUN_TO_GALACTIC_CENTER,
    galactic,
    velocity_glon_glat,
)


def test_galactic():
    x = Quantity(0, "kpc")
    y = Quantity(0, "kpc")
    z = Quantity(0, "kpc")
    reference = (Quantity(8.5, "kpc"), Quantity(0, "deg"), Quantity(0, "deg"))
    assert galactic(x, y, z) == reference
    assert galactic(x, y, z, obs_pos=[0, 8500, 0] * u.pc) == reference


def test_invalid_observer_position():
    position = [1, 2, 3] * u.kpc
    with pytest.raises(ValueError):
        galactic(*position, obs_pos=(1, 2))
    with pytest.raises(ValueError, match="scalar"):
        galactic(*position, obs_pos=(1, 2, [3, 4]))
    with pytest.raises(u.UnitConversionError):
        galactic(*position, obs_pos=(1, 2, 3 * u.s))


def test_galactic_frame():
    """Compare positions and velocities with `astropy.coordinates.Galactocentric`."""
    x, y, z = [[1, -3, 6, -2], [2, 5, 11, -4], [0.1, -1, 2, 0.5]] * u.kpc
    vx, vy, vz = [[100, -80, 30, 250], [-50, 60, 90, 10], [10, 200, -40, 70]] * (
        u.km / u.s
    )

    # The astropy frame has the Sun on the negative x-axis and y towards l = 90 deg
    frame = Galactocentric(
        galcen_distance=D_SUN_TO_GALACTIC_CENTER,
        galcen_v_sun=[0, 0, 0] * u.km / u.s,
        z_sun=0 * u.pc,
    )
    ref = SkyCoord(x=-y, y=x, z=z, v_x=-vy, v_y=vx, v_z=vz, frame=frame).galactic

    distance, glon, glat = galactic(x, y, z)
    assert_allclose(distance.to_value("kpc"), ref.distance.to_value("kpc"), rtol=1e-5)
    assert_allclose(glon.to_value("deg"), ref.l.wrap_at("180d").deg, atol=1e-3)
    assert_allclose(glat.to_value("deg"), ref.b.deg, atol=1e-3)

    v_glon, v_glat = velocity_glon_glat(x, y, z, vx, vy, vz)
    v_glon_ref = ref.pm_l_cosb / np.cos(ref.b)
    assert_allclose(
        v_glon.to_value("deg / Myr"), v_glon_ref.to_value("deg / Myr"), atol=1e-4
    )
    assert_allclose(
        v_glat.to_value("deg / Myr"), ref.pm_b.to_value("deg / Myr"), atol=1e-4
    )
