# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Other coordinate and distance-related functions."""

import numpy as np
from astropy.coordinates import (
    CartesianDifferential,
    CartesianRepresentation,
    SphericalDifferential,
)
from astropy.units import Quantity

__all__ = [
    "cartesian",
    "D_SUN_TO_GALACTIC_CENTER",
    "galactic",
    "motion_since_birth",
    "polar",
    "velocity_glon_glat",
]

# Use the solar position from Faucher-Giguère and Kaspi (2006), Section 3.1.
D_SUN_TO_GALACTIC_CENTER = Quantity(8.5, "kpc")
"""Default assumed distance from the Sun to the Galactic center (`~astropy.units.Quantity`)"""


def cartesian(r, theta):
    """Convert polar coordinates to cartesian coordinates."""
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return x, y


def polar(x, y):
    """Convert cartesian coordinates to polar coordinates."""
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    return r, theta


def _galactic_cartesian(x, y, z, obs_pos):
    """Source position relative to the observer in Galactic Cartesian axes."""
    if obs_pos is None:
        obs_pos = (0, D_SUN_TO_GALACTIC_CENTER, 0)

    x_obs, y_obs, z_obs = (Quantity(value, "kpc") for value in obs_pos)
    if not (x_obs.isscalar and y_obs.isscalar and z_obs.isscalar):
        raise ValueError("obs_pos must contain three scalar coordinates.")

    # Galactic axes point to l = 0 deg (-y), l = 90 deg (+x) and the north pole (+z).
    return CartesianRepresentation(y_obs - y, x - x_obs, z - z_obs)


def galactic(x, y, z, obs_pos=None):
    """Compute galactic coordinates lon, lat and distance.

    For given position in cartesian coordinates (kpc). The frame is the one from
    Section 3.1 of [1]_, with the Galactic center at the origin, the Sun at
    (0, 8.5, 0) kpc and the x, y and z axes parallel to (l, b) = (90, 0), (180, 0)
    and (0, 90) deg.

    Parameters
    ----------
    x, y, z : `~astropy.units.Quantity`
        Position in x, y, z direction.
    obs_pos : tuple or `~astropy.units.Quantity`, optional
        Galactocentric observer position (x, y, z) in the same frame.
        Each component is a length or a number in kpc. Default is None
        (the Sun). Moving the observer keeps the Galactic axes fixed.

    Returns
    -------
    d, glon, glat : `~astropy.units.Quantity`
        Distance from the observer, Galactic longitude and latitude.

    References
    ----------
    .. [1] `Faucher-Giguère and Kaspi (2006), "Birth and Evolution of Isolated Radio Pulsars"
       <https://ui.adsabs.harvard.edu/abs/2006ApJ...643..332F>`_
    """
    position = _galactic_cartesian(x, y, z, obs_pos)
    d = position.norm().to(x.unit)
    glon = np.arctan2(position.y, position.x).to("deg")
    glat = np.arcsin(position.z / d).to("deg")
    return d, glon, glat


def velocity_glon_glat(x, y, z, vx, vy, vz, obs_pos=None):
    """
    Compute projected angular velocity in galactic coordinates.

    These are the time derivatives of the longitude and latitude from
    `~gammapy.utils.coordinates.galactic`, for an observer at rest.

    Parameters
    ----------
    x, y, z : `~astropy.units.Quantity`
        Position in x, y, z direction.
    vx, vy, vz : `~astropy.units.Quantity`
        Velocity in x, y, z direction.
    obs_pos : tuple or `~astropy.units.Quantity`, optional
        Observer position as in `~gammapy.utils.coordinates.galactic`.
        Default is None (the Sun).

    Returns
    -------
    v_glon, v_glat : `~astropy.units.Quantity`
        Projected velocity in Galactic sky coordinates.
    """
    position = _galactic_cartesian(x, y, z, obs_pos)
    velocity = CartesianDifferential(-vy, vx, vz)
    rates = velocity.represent_as(SphericalDifferential, base=position)
    return rates.d_lon, rates.d_lat


def motion_since_birth(v, age, theta, phi):
    """
    Compute motion of an astrophysical object with a given velocity, direction and age.

    Parameters
    ----------
    v : `~astropy.units.Quantity`
        Absolute value of the velocity.
    age : `~astropy.units.Quantity`
        Age of the source.
    theta, phi : `~astropy.units.Quantity`
        Angular direction of the velocity.

    Returns
    -------
    dx, dy, dz : `~astropy.units.Quantity`
        Displacement in x, y, z direction.
    vx, vy, vz : `~astropy.units.Quantity`
        Velocity in x, y, z direction.
    """
    vx = v * np.cos(phi) * np.sin(theta)
    vy = v * np.sin(phi) * np.sin(theta)
    vz = v * np.cos(theta)

    # Compute new positions
    dx = vx * age
    dy = vy * age
    dz = vz * age
    return dx, dy, dz, vx, vy, vz
