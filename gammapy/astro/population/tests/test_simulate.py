# Licensed under a 3-clause BSD style license - see LICENSE.rst
import numpy as np
from numpy.testing import assert_allclose, assert_equal
from scipy.stats import kstest, norm, truncnorm
import astropy.units as u
from astropy.table import Table
from gammapy.astro.population import (
    add_observed_parameters,
    add_pulsar_parameters,
    add_pwn_parameters,
    add_snr_parameters,
    make_base_catalog_galactic,
    make_catalog_random_positions_cube,
    make_catalog_random_positions_sphere,
)


def test_make_catalog_random_positions_cube():
    table = make_catalog_random_positions_cube(random_state=0)
    d = table[0]

    assert len(table) == 100
    assert len(table.colnames) == 3

    assert table["x"].unit == "pc"
    assert_allclose(d["x"], 0.0976270078546495)
    assert table["y"].unit == "pc"
    assert_allclose(d["y"], 0.3556330735924602)
    assert table["z"].unit == "pc"
    assert_allclose(d["z"], -0.37640823601179485)

    table = make_catalog_random_positions_cube(dimension=2, random_state=0)
    assert_equal(table["z"], 0)

    table = make_catalog_random_positions_cube(dimension=1, random_state=0)
    assert_equal(table["y"], 0)
    assert_equal(table["z"], 0)


def test_make_catalog_random_positions_sphere():
    table = make_catalog_random_positions_sphere(random_state=0)
    d = table[0]

    assert len(table) == 100
    assert len(table.colnames) == 3

    assert table["lon"].unit == "rad"
    assert_allclose(d["lon"], 3.4482969442579128)
    assert table["lat"].unit == "rad"
    assert_allclose(d["lat"], 0.36359133530192267)
    assert table["distance"].unit == "pc"
    assert_allclose(d["distance"], 0.6780943487897606)


def test_make_base_catalog_galactic():
    table = make_base_catalog_galactic(n_sources=10, random_state=0)
    d = table[0]

    assert len(table) == 10
    assert len(table.colnames) == 13

    assert table["age"].unit == "yr"
    assert_allclose(d["age"], 548813.50392732478)
    assert table["n_ISM"].unit == "cm-3"
    assert_allclose(d["n_ISM"], 1.0)
    assert table["spiralarm"].unit is None
    assert d["spiralarm"] == "Perseus"
    assert table["x_birth"].unit == "kpc"
    assert_allclose(d["x_birth"], -2.591090, atol=1e-5)
    assert table["y_birth"].unit == "kpc"
    assert_allclose(d["y_birth"], 10.010412, atol=1e-5)
    assert table["z_birth"].unit == "kpc"
    assert_allclose(d["z_birth"], -0.056562, atol=1e-5)
    assert table["x"].unit == "kpc"
    assert_allclose(d["x"], -2.598410, atol=1e-5)
    assert table["y"].unit == "kpc"
    assert_allclose(d["y"], 10.085883, atol=1e-5)
    assert table["z"].unit == "kpc"
    assert_allclose(d["z"], -0.236631, atol=1e-5)
    assert table["vx"].unit == "km/s"
    assert_allclose(d["vx"], -13.042423, atol=1e-5)
    assert table["vy"].unit == "km/s"
    assert_allclose(d["vy"], 134.461411, atol=1e-5)
    assert table["vz"].unit == "km/s"
    assert_allclose(d["vz"], -320.819286, atol=1e-5)
    assert table["v_abs"].unit == "km/s"
    assert_allclose(d["v_abs"], 348.101982, atol=1e-5)


def test_make_base_catalog_galactic_isotropic_velocity():
    """The default is isotropic with 265 km/s per axis, see Hobbs et al. (2005)."""
    table = make_base_catalog_galactic(n_sources=10000, random_state=0)

    for name in ["vx", "vy", "vz"]:
        assert_allclose(np.mean(table[name]), 0, atol=8)
        assert_allclose(np.std(table[name]), 265, atol=5)


def test_add_snr_parameters():
    table = Table()
    table["age"] = [100, 1000] * u.yr
    table["n_ISM"] = u.Quantity(1, "cm-3")

    table = add_snr_parameters(table)

    assert len(table) == 2
    assert table.colnames == ["age", "n_ISM", "E_SN", "r_out", "r_in", "L_SNR"]

    assert table["E_SN"].unit == "erg"
    assert_allclose(table["E_SN"], 1e51)
    assert table["r_out"].unit == "pc"
    assert_allclose(table["r_out"], [1, 3.80730787743])
    assert table["r_in"].unit == "pc"
    assert_allclose(table["r_in"], [0.9086, 3.45931993743])
    assert table["L_SNR"].unit == "1 / s"
    assert_allclose(table["L_SNR"], [0, 1.0768e33])


def test_add_pulsar_parameters():
    table = Table()
    table["age"] = [100, 1000] * u.yr

    table = add_pulsar_parameters(table, random_state=0)

    assert len(table) == 2
    assert len(table.colnames) == 10

    assert table["age"].unit == "yr"
    assert_allclose(table["age"], [100, 1000])
    assert table["P0"].unit == "s"
    assert_allclose(table["P0"], [0.324563, 0.713755], atol=1e-5)
    assert table["P1"].unit == ""
    assert_allclose(table["P1"], [7.161651e-13, 7.964034e-12], rtol=1e-5)
    assert table["P0_birth"].unit == "s"
    assert_allclose(table["P0_birth"], [0.322295, 0.388171], atol=1e-5)
    assert table["P1_birth"].unit == ""
    assert_allclose(table["P1_birth"], [7.212047e-13, 1.464400e-11], rtol=1e-5)
    assert table["CharAge"].unit == "yr"
    assert_allclose(table["CharAge"], [7.180448e03, 1.419981e03], rtol=1e-5)
    assert table["Tau0"].unit == "yr"
    assert_allclose(table["Tau0"], [7.080448e03, 4.199806e02], rtol=1e-5)
    assert table["L_PSR"].unit == "erg / s"
    assert_allclose(table["L_PSR"], [8.269455e35, 8.646581e35], rtol=1e-5)
    assert table["L0_PSR"].unit == "erg / s"
    assert_allclose(table["L0_PSR"], [8.504690e35, 9.884412e36], rtol=1e-5)
    assert table["B_PSR"].unit == "G"
    assert_allclose(table["B_PSR"], [1.542787e13, 7.629415e13], rtol=1e-5)


def test_add_pulsar_parameters_distributions():
    # Faucher-Giguère & Kaspi (2006), Sect. 3.2.2 and Table 6: normal distributions
    # of the birth period, without negative periods, and of log10(B)
    table = Table({"age": np.full(100_000, 1000) * u.yr})
    table = add_pulsar_parameters(table, random_state=0)

    assert np.all(table["P0_birth"] > 0)
    assert np.all(np.isfinite(table["L0_PSR"]))
    expected = truncnorm(a=-0.3 / 0.15, b=np.inf, loc=0.3, scale=0.15)
    assert kstest(table["P0_birth"], expected.cdf).pvalue > 1e-3
    expected = norm(loc=12.65, scale=0.55)
    assert kstest(np.log10(table["B_PSR"]), expected.cdf).pvalue > 1e-3


def test_add_pwn_parameters():
    table = make_base_catalog_galactic(n_sources=10, random_state=0)
    # To compute PWN parameters we need PSR and SNR parameters first
    table = add_snr_parameters(table)
    table = add_pulsar_parameters(table, random_state=0)
    table = add_pwn_parameters(table)
    d = table[0]

    assert len(table) == 10
    assert len(table.colnames) == 27

    assert table["r_out_PWN"].shape == (10,)
    assert table["r_out_PWN"].unit == "pc"
    assert_allclose(d["r_out_PWN"], 0.955062, atol=1e-4)


def test_add_observed_parameters():
    table = make_base_catalog_galactic(n_sources=10, random_state=0)
    table = add_observed_parameters(table)
    d = table[0]

    assert len(table) == 10
    assert len(table.colnames) == 20

    assert table["distance"].unit == "pc"
    assert_allclose(d["distance"], 3053.318486, atol=1e-5)
    assert table["GLON"].unit == "deg"
    assert_allclose(d["GLON"], -121.396885, atol=1e-5)
    assert table["GLAT"].unit == "deg"
    assert_allclose(d["GLAT"], -4.444853, atol=1e-5)
    assert table["VGLON"].unit == "deg / Myr"
    assert_allclose(d["VGLON"], -2.078503, atol=1e-5)
    assert table["VGLAT"].unit == "deg / Myr"
    assert_allclose(d["VGLAT"], -6.017672, atol=1e-5)
    assert table["RA"].unit == "deg"
    assert_allclose(d["RA"], 110.964456, atol=1e-5)
    assert table["DEC"].unit == "deg"
    assert_allclose(d["DEC"], -24.817357, atol=1e-5)


def test_add_observed_parameters_observer_position():
    table = Table()
    table["x"], table["y"], table["z"] = [[4], [2], [1]] * u.kpc
    table["vx"], table["vy"], table["vz"] = [[0.04], [0.03], [0.1]] * u.kpc / u.Myr

    # The source is 3 kpc east and 4 kpc towards l = 0 deg, with no radial motion.
    obs_pos = (1, 6000 * u.pc, 1 * u.kpc)
    source = add_observed_parameters(table, obs_pos=obs_pos)[0]
    assert_allclose(source["distance"], 5000)
    assert_allclose(source["GLON"], np.degrees(np.arctan2(3, 4)))
    assert_allclose(source["GLAT"], 0)
    assert_allclose(source["VGLON"], np.degrees(0.05 / 5))
    assert_allclose(source["VGLAT"], np.degrees(0.1 / 5))


def test_chain_all():
    # Test that running the simulation functions in chain works
    table = make_base_catalog_galactic(n_sources=10, random_state=0)
    table = add_snr_parameters(table)
    table = add_pulsar_parameters(table, random_state=0)
    table = add_pwn_parameters(table)
    table = add_observed_parameters(table)
    d = table[0]

    # Note: the individual functions are tested above.
    # Here we just run them in a chain and do very basic asserts
    # on the output so that we make sure we notice changes.
    assert len(table) == 10
    assert len(table.colnames) == 34

    assert table["r_out_PWN"].unit == "pc"
    assert_allclose(d["r_out_PWN"], 0.955062, atol=1e-4)
    assert table["RA"].unit == "deg"
    assert_allclose(d["RA"], 110.964456, atol=1e-5)
