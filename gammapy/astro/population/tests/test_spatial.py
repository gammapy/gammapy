# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
import numpy as np
from numpy.testing import assert_allclose
import astropy.units as u
from scipy.integrate import quad
from scipy.stats import kstest, norm
from gammapy.astro.population import make_base_catalog_galactic
from gammapy.astro.population.spatial import (
    CaseBattacharya1998,
    Exponential,
    FaucherKaspi2006,
    FaucherSpiral,
    Lorimer2006,
    Paczynski1990,
    YusifovKucuk2004,
    YusifovKucuk2004B,
)
from gammapy.utils.coordinates import galactic

test_cases = [
    {
        "class": FaucherKaspi2006,
        "x": [0.1, 1, 10],
        "y": [2.61387991e-04, 1.49541742e-04, 9.37918324e-04],
    },
    {
        "class": Lorimer2006,
        "x": [0.1, 1, 10],
        "y": [0.03020158, 1.41289246, 0.56351182],
    },
    {
        "class": Paczynski1990,
        "x": [0.1, 1, 10],
        "y": [0.04829743, 0.03954259, 0.00535151],
    },
    {
        "class": YusifovKucuk2004,
        "x": [0.1, 1, 10],
        "y": [0.55044445, 1.5363482, 0.66157715],
    },
    {
        "class": YusifovKucuk2004B,
        "x": [0.1, 1, 10],
        "y": [1.76840095e-08, 8.60773150e-05, 6.42641018e-04],
    },
    {
        "class": CaseBattacharya1998,
        "x": [0.1, 1, 10],
        "y": [0.00453091, 0.31178967, 0.74237311],
    },
    {
        "class": Exponential,
        "x": [0, 0.25, 0.5],
        "y": [1.00000000e00, 6.73794700e-03, 4.53999298e-05],
    },
]


@pytest.mark.parametrize("case", test_cases, ids=lambda _: _["class"].__name__)
def test_spatial_model(case):
    model = case["class"]()
    y = model(case["x"])
    assert_allclose(y, case["y"], rtol=1e-5)


@pytest.mark.parametrize(
    "spiralarm, tangents",
    [("Carina Sagittarius", [288, 48]), ("Crux Scutum", [310, 33])],
)
def test_faucher_spiral_tangents(spiralarm, tangents):
    """Compare with the longitudes in Figure 3 of Faucher-Giguère and Kaspi (2006)."""
    spiral = FaucherSpiral()
    index = list(spiral.spiralarms).index(spiralarm)
    radius = np.linspace(3, 8.5, 1000) * u.kpc
    x, y = spiral.xy_position(radius=radius, spiralarm_index=index)

    _, glon, _ = galactic(x, y, 0 * u.kpc)

    glon = glon.to_value("deg")
    assert_allclose([glon.min() + 360, glon.max()], tangents, atol=0.5)


@pytest.mark.parametrize("radius", [7 * u.kpc, [3, 7, 10] * u.kpc])
def test_faucher_spiral_blur_units(radius):
    spiral = FaucherSpiral()
    r_kpc, theta_kpc, arms_kpc = spiral(radius, random_state=0)
    r_pc, theta_pc, arms_pc = spiral(radius.to("pc"), random_state=0)

    assert r_pc.unit == u.pc
    assert_allclose(r_pc.to_value("kpc"), r_kpc.to_value("kpc"))
    assert_allclose(theta_pc.to_value("rad"), theta_kpc.to_value("rad"))
    np.testing.assert_array_equal(arms_pc, arms_kpc)


def test_faucher_kaspi_2006_birth_radius():
    # Faucher-Giguère & Kaspi (2006), formula (B3): the birth radius follows a
    # normal distribution with mean 7.04 kpc and standard deviation 1.83 kpc
    table = make_base_catalog_galactic(
        n_sources=100_000, rad_dis="F06", spiralarms=False, random_state=0
    )
    radius = np.hypot(table["x_birth"], table["y_birth"])
    birth_radius = norm(loc=7.04, scale=1.83)
    assert kstest(radius, birth_radius.cdf).pvalue > 1e-3

    # Integrating over the Galactic plane excludes the negative tail of the Gaussian.
    model = FaucherKaspi2006(amplitude=2)
    integral = quad(lambda r: 2 * np.pi * r * model(r), 0, np.inf)[0]
    assert_allclose(integral, 2 * birth_radius.sf(0), rtol=1e-8)
