# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.units import Quantity
from gammapy.utils.coordinates import galactic, velocity_glon_glat


def test_galactic():
    x = Quantity(0, "kpc")
    y = Quantity(0, "kpc")
    z = Quantity(0, "kpc")
    reference = (Quantity(8.5, "kpc"), Quantity(0, "deg"), Quantity(0, "deg"))
    assert galactic(x, y, z) == reference
    assert galactic(x, y, z, obs_pos=[0, 8500, 0] * u.pc) == reference

    # Do not silently broadcast the source across multiple observers.
    with pytest.raises(ValueError, match="scalar"):
        galactic(x, y, z, obs_pos=(1, 2, [3, 4]))


def test_galactic_frame():
    """A source beyond the Sun with both radial and transverse motion."""
    x, y, z = [0.3, 8.9, 0.5] * u.kpc
    vx, vy, vz = [0.1, 0.05, -0.05] * u.kpc / u.Myr

    # Astropy Galactic Cartesian coordinates are (-0.4, 0.3, 0.5) kpc.
    distance, glon, glat = galactic(x, y, z)
    assert_allclose(distance.to_value("kpc"), 0.707107, atol=1e-6)
    assert_allclose(glon.to_value("deg"), 143.130102, atol=1e-6)
    assert_allclose(glat.to_value("deg"), 45)

    v_glon, v_glat = velocity_glon_glat(x, y, z, vx, vy, vz)
    assert_allclose(v_glon.to_value("rad / Myr"), -0.1)
    assert_allclose(v_glat.to_value("rad / Myr"), -0.15)
