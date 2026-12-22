# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Other coordinate and distance-related functions."""

import numpy as np
from astropy.units import Quantity, Unit

__all__ = [
    "cartesian",
    "D_SUN_TO_GALACTIC_CENTER",
    "galactic",
    "motion_since_birth",
    "polar",
    "velocity_glon_glat",
]

# TODO: replace this with the default from the Galactocentric frame in astropy.coordinates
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
    obs_pos : tuple, optional
        Not used. The observer is always at the position of the Sun.

    Returns
    -------
    d, glon, glat : `~astropy.units.Quantity`
        Distance from the Sun, Galactic longitude and latitude.

    References
    ----------
    .. [1] `Faucher-Giguère and Kaspi (2006), "Birth and Evolution of Isolated Radio Pulsars"
       <https://ui.adsabs.harvard.edu/abs/2006ApJ...643..332F>`_
    """
    y_prime = D_SUN_TO_GALACTIC_CENTER - y
    d = np.sqrt(x**2 + y_prime**2 + z**2)
    glon = np.arctan2(x, y_prime).to("deg")
    glat = np.arcsin(z / d).to("deg")
    return d, glon, glat


def velocity_glon_glat(x, y, z, vx, vy, vz):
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

    Returns
    -------
    v_glon, v_glat : `~astropy.units.Quantity`
        Projected velocity in Galactic sky coordinates.
    """
    y_prime = D_SUN_TO_GALACTIC_CENTER - y
    d = np.sqrt(x**2 + y_prime**2 + z**2)
    r = np.sqrt(x**2 + y_prime**2)

    v_glon = (y_prime * vx + x * vy) / r**2
    v_glat = vz / (np.sqrt(1 - (z / d) ** 2) * d) - np.sqrt(
        vx**2 + vy**2 + vz**2
    ) * z / (np.sqrt(1 - (z / d) ** 2) * d**2)
    return v_glon * Unit("rad"), v_glat * Unit("rad")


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
