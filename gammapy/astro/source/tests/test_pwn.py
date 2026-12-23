# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
import numpy as np
from numpy.testing import assert_allclose
from astropy.constants import M_sun
from astropy.units import Quantity
from gammapy.astro.source import PWN, Pulsar, SNRTrueloveMcKee
import warnings

t = Quantity([0, 1, 10, 100, 1000, 10000, 100000], "yr")
pwn = PWN()


def test_PWN_radius():
    """Test SNR luminosity"""
    r = [0, 1.334e14, 2.114e15, 3.350e16, 5.310e17, 6.927e17, 6.927e17]
    assert_allclose(pwn.radius(t).to_value("cm"), r, rtol=1e-3)


def test_PWN_radius_reference():
    """Test against Gaensler & Slane (2006), Formula 8

    The reference gives 1.1 pc for the factor 1.5. Here the factor is 1.44, from
    Gelfand et al. (2009), Formula B7.
    """
    pulsar = Pulsar(L_0="1e38 erg s-1")
    snr = SNRTrueloveMcKee(e_sn="1e51 erg", m_ejecta=10 * M_sun)
    radius = PWN(pulsar=pulsar, snr=snr).radius("1000 yr")
    assert radius.shape == ()
    assert_allclose(radius.to_value("pc"), 1.1 * 1.44 / 1.5, rtol=0.02)


@pytest.mark.parametrize(
    "m_ejecta, n_ISM", [(1, "1 cm-3"), (10, "0.1 cm-3"), (8, "0.01 cm-3")]
)
def test_PWN_collision(m_ejecta, n_ISM):
    """Test that the PWN grows until it meets the reverse shock of the SNR"""
    pulsar = Pulsar(P_0="0.1 s", B="1e12 G")
    snr = SNRTrueloveMcKee(m_ejecta=m_ejecta * M_sun, n_ISM=Quantity(n_ISM))
    pwn = PWN(pulsar=pulsar, snr=snr)

    # Find the collision on a fine grid, up to the time when the
    # reverse shock reaches the center of the SNR
    t = np.linspace(0.01, 2.7, 10000) * snr.t_c
    is_inside = pwn._radius_free_expansion(t) < snr.radius_reverse_shock(t)
    t_collision = t[is_inside][-1]

    assert_allclose(
        pwn._collision_time.to_value("yr"), t_collision.to_value("yr"), rtol=1e-3
    )
    assert_allclose(
        pwn.radius("1e5 yr").to_value("pc"),
        snr.radius_reverse_shock(t_collision).to_value("pc"),
        rtol=1e-3,
    )


def test_magnetic_field():
    """Test SNR luminosity"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        b = [np.nan, 1.753e-03, 8.788e-05, 4.404e-06, 2.207e-07, 4.685e-07, 1.481e-06]
        result = pwn.magnetic_field(t).to_value("gauss")
        assert_allclose(result, b, rtol=1e-3)
