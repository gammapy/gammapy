# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
import numpy as np
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
import matplotlib.pyplot as plt
from gammapy.catalog.fermi import SourceCatalog3FGL, SourceCatalog4FGL
from gammapy.data import GTI
from gammapy.estimators import FluxPoints
from gammapy.estimators.map.core import DEFAULT_UNIT
from gammapy.estimators.utils import get_rebinned_axis
from gammapy.maps import MapAxis, RegionNDMap
from gammapy.modeling.models import PowerLawSpectralModel, SpectralModel
from gammapy.utils.scripts import make_path
from gammapy.utils.testing import (
    assert_quantity_allclose,
    mpl_plot_check,
    requires_data,
)
from gammapy.modeling.scipy import stat_profile_ul_scipy
from ..core import squash_fluxpoints

FLUX_POINTS_FILES = [
    "diff_flux_points.ecsv",
    "diff_flux_points.fits",
    "flux_points.ecsv",
    "flux_points.fits",
]


class LWTestModel(SpectralModel):
    @staticmethod
    def evaluate(x):
        return 1e4 * np.exp(-6 * x)

    def integral(self, xmin, xmax, **kwargs):
        return -1.0 / 6 * 1e4 * (np.exp(-6 * xmax) - np.exp(-6 * xmin))

    def inverse(self, y):
        return -1.0 / 6 * np.log(y * 1e-4)


class XSqrTestModel(SpectralModel):
    @staticmethod
    def evaluate(x):
        return x**2

    def integral(self, xmin, xmax, **kwargs):
        return 1.0 / 3 * (xmax**3 - xmin**2)

    def inverse(self, y):
        return np.sqrt(y)


class ExpTestModel(SpectralModel):
    @staticmethod
    def evaluate(x):
        return np.exp(x * u.Unit("1 / TeV"))

    def integral(self, xmin, xmax, **kwargs):
        return np.exp(xmax * u.Unit("1 / TeV")) - np.exp(xmin * u.Unit("1 / TeV"))

    def inverse(self, y):
        return np.log(y * u.TeV) * u.TeV


def test_read_write_no_filename():
    with pytest.raises(ValueError):
        FluxPoints.read(None)

    fp = FluxPoints(None, None)
    with pytest.raises(ValueError):
        fp.write(None)


def test_energy_ref_lafferty():
    """
    Tests Lafferty & Wyatt x-point method.

    Using input function g(x) = 10^4 exp(-6x) against
    check values from paper Lafferty & Wyatt. Nucl. Instr. and Meth. in Phys.
    Res. A 355 (1995) 541-547, p. 542 Table 1
    """
    # These are the results from the paper
    desired = np.array([0.048, 0.190, 0.428, 0.762])

    model = LWTestModel()
    energy_min = np.array([0.0, 0.1, 0.3, 0.6])
    energy_max = np.array([0.1, 0.3, 0.6, 1.0])
    actual = FluxPoints._energy_ref_lafferty(model, energy_min, energy_max)
    assert_allclose(actual, desired, atol=1e-3)


@pytest.mark.xfail
def test_dnde_from_flux():
    """Tests y-value normalization adjustment method."""
    table = Table()
    table["e_min"] = np.array([10, 20, 30, 40])
    table["e_max"] = np.array([20, 30, 40, 50])
    table["flux"] = np.array([42, 52, 62, 72])  # 'True' integral flux in this test bin

    # Get values
    model = XSqrTestModel()
    table["e_ref"] = FluxPoints._energy_ref_lafferty(
        model, table["e_min"], table["e_max"]
    )
    dnde = FluxPoints.from_table(table, reference_model=model)

    # Set up test case comparison
    dnde_model = model(table["e_ref"])

    # Test comparison result
    desired = model.integral(table["e_min"], table["e_max"])
    # Test output result
    actual = table["flux"] * (dnde_model / dnde)
    # Compare
    assert_allclose(actual, desired, rtol=1e-6)


@pytest.mark.xfail
@pytest.mark.parametrize("method", ["table", "lafferty", "log_center"])
def test_compute_flux_points_dnde_exp(method):
    """
    Tests against analytical result or result from a powerlaw.
    """
    model = ExpTestModel()

    energy_min = [1.0, 10.0] * u.TeV
    energy_max = [10.0, 100.0] * u.TeV

    table = Table()
    table.meta["SED_TYPE"] = "flux"
    table["e_min"] = energy_min
    table["e_max"] = energy_max

    flux = model.integral(energy_min, energy_max)
    table["flux"] = flux

    if method == "log_center":
        energy_ref = np.sqrt(energy_min * energy_max)
    elif method == "table":
        energy_ref = [2.0, 20.0] * u.TeV
    elif method == "lafferty":
        energy_ref = FluxPoints._energy_ref_lafferty(model, energy_min, energy_max)

    table["e_ref"] = energy_ref

    result = FluxPoints.from_table(table, reference_model=model)

    # Test energy
    actual = result.energy_ref
    assert_quantity_allclose(actual, energy_ref, rtol=1e-8)

    # Test flux
    actual = result.dnde
    desired = model(energy_ref)
    assert_quantity_allclose(actual, desired, rtol=1e-8)


@requires_data()
def test_fermi_to_dnde():
    catalog_4fgl = SourceCatalog4FGL("$GAMMAPY_DATA/catalogs/fermi/gll_psc_v20.fit.gz")
    src = catalog_4fgl["FGES J1553.8-5325"]
    fp = src.flux_points

    assert_allclose(
        fp.dnde.quantity[1, 0, 0],
        4.567393e-10 * u.Unit("cm-2 s-1 MeV-1"),
        rtol=1e-5,
    )


@pytest.fixture(params=FLUX_POINTS_FILES, scope="session")
def flux_points(request):
    path = "$GAMMAPY_DATA/tests/spectrum/flux_points/" + request.param
    return FluxPoints.read(path)


@pytest.fixture(scope="session")
def flux_points_likelihood():
    path = "$GAMMAPY_DATA/estimators/crab_hess_fp/crab_hess_fp.fits"
    return FluxPoints.read(path)


@requires_data()
class TestFluxPoints:
    def test_info(self, flux_points):
        info = str(flux_points)
        assert "geom" in info
        assert "axes" in info
        assert "ref. model" in info
        assert "quantities" in info

    def test_energy_ref(self, flux_points):
        actual = flux_points.energy_ref
        desired = np.sqrt(flux_points.energy_min * flux_points.energy_max)
        assert_quantity_allclose(actual, desired)

    def test_energy_min(self, flux_points):
        actual = flux_points.energy_min
        desired = 299530.97 * u.MeV
        assert_quantity_allclose(actual.sum(), desired)

    def test_energy_max(self, flux_points):
        actual = flux_points.energy_max
        desired = 399430.975 * u.MeV
        assert_quantity_allclose(actual.sum(), desired)

    def test_table_functions(self):
        input_tab = Table(
            {
                "e_ref": np.array([1.4, 2.8]) * u.GeV,
                "e2dnde": np.array([4.3e-11, 2.9e-11])
                * u.Unit("GeV**2 / (TeV s cm**2)"),
                "e2dnde_errp": np.array([4.3e-12, 2.9e-12])
                * u.Unit("GeV**2 / (TeV s cm**2)"),
                "e2dnde_errn": np.array([4.3e-12, 2.9e-12])
                * u.Unit("GeV**2 / (TeV s cm**2)"),
                "e2dnde_ul": np.array([0, 0]) * u.Unit("GeV**2 / (TeV s cm**2)"),
                "is_ul": np.array([False, False]),
            }
        )
        model = PowerLawSpectralModel()
        e2dnde = FluxPoints.from_table(
            input_tab, sed_type="e2dnde", reference_model=model
        )
        assert e2dnde["is_ul"].unit.is_unity()
        tab = e2dnde.to_table()
        assert tab["e2dnde"].unit == u.Unit("erg / (s cm**2)")

        dnde = e2dnde.to_table(sed_type="dnde")
        assert dnde["dnde"].unit == u.Unit("1 / (TeV s cm**2)")

        with pytest.raises(ValueError):
            FluxPoints.from_table(tab, sed_type="dnde")

    def test_write_fits(self, tmp_path, flux_points):
        start = u.Quantity([1, 2], "min")
        stop = u.Quantity([1.5, 2.5], "min")
        time_ref = Time("2010-01-01 00:00:00.0")
        gti = GTI.create(start, stop, time_ref)
        flux_points.gti = gti
        flux_points.write(tmp_path / "tmp.fits", sed_type=flux_points.sed_type_init)
        actual = FluxPoints.read(tmp_path / "tmp.fits")
        actual._data.pop("is_ul", None)
        flux_points._data.pop("is_ul", None)
        assert actual.gti.time_start[0] == gti.time_start[0]
        assert str(flux_points) == str(actual)

    def test_write_ecsv(self, tmp_path, flux_points):
        filename = tmp_path / "flux_points.ecsv"
        filename.touch()
        flux_points.write(
            filename,
            sed_type=flux_points.sed_type_init,
            overwrite=True,
        )
        actual = FluxPoints.read(filename)
        actual._data.pop("is_ul", None)
        flux_points._data.pop("is_ul", None)
        assert str(flux_points) == str(actual)

    def test_quantity_access(self, flux_points_likelihood):
        assert flux_points_likelihood.sqrt_ts
        assert flux_points_likelihood.ts
        assert flux_points_likelihood.stat
        assert_allclose(flux_points_likelihood.n_sigma_ul, 3)
        assert flux_points_likelihood.sed_type_init == "likelihood"

    def test_plot(self, flux_points):
        fig = plt.figure()
        ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
        ax.xaxis.set_units(u.eV)

        yunit = DEFAULT_UNIT[flux_points.sed_type_init]
        ax.yaxis.set_units(yunit)

        with mpl_plot_check():
            flux_points.plot(ax=ax)

    def test_plot_likelihood(self, flux_points_likelihood):
        plt.figure()
        with mpl_plot_check():
            flux_points_likelihood.plot_ts_profiles()

    def test_plot_likelihood_single_interval(self, flux_points_likelihood):
        lc_1d = FluxPoints.read(
            "$GAMMAPY_DATA/estimators/pks2155_hess_lc/pks2155_hess_lc.fits",
            format="lightcurve",
        )
        axis_new = get_rebinned_axis(
            lc_1d, method="fixed-bins", group_size=34, axis_name="time"
        )
        l1 = lc_1d.resample_axis(axis_new=axis_new)
        plt.figure()
        with mpl_plot_check():
            ax = l1.plot_ts_profiles(axis_name="time")
            assert "Time" in str(ax.xaxis.get_label())

    def test_plot_likelihood_error(self, flux_points_likelihood):
        del flux_points_likelihood._data["stat_scan"]

        with pytest.raises(AttributeError):
            fig = plt.figure()
            ax = fig.add_subplot()
            flux_points_likelihood.plot_ts_profiles(ax=ax)


@requires_data()
def test_plot_format_yaxis():
    path = "$GAMMAPY_DATA/tests/spectrum/flux_points/flux_points.fits"
    fp = FluxPoints.read(path)

    with mpl_plot_check():
        ax = fp.plot(sed_type="e2dnde")
        assert (
            ax.yaxis.get_label().get_text()
            == "e2dnde [$\\mathrm{erg\\,s^{-1}\\,cm^{-2}}$]"
        )

    with mpl_plot_check():
        ax = fp.plot(sed_type="dnde", energy_power=2)
        assert (
            ax.yaxis.get_label().get_text()
            == "e2 * dnde [$\\mathrm{TeV\\,s^{-1}\\,cm^{-2}}$]"
        )

    with mpl_plot_check():
        ax = fp.plot(sed_type="dnde")
        assert (
            ax.yaxis.get_label().get_text()
            == "dnde [$\\mathrm{TeV^{-1}\\,s^{-1}\\,cm^{-2}}$]"
        )

    with mpl_plot_check():
        ax = fp.plot(sed_type="dnde", energy_power=2.7)
        assert (
            ax.yaxis.get_label().get_text()
            == "e2.7 * dnde [$\\mathrm{TeV^{17/10}\\,s^{-1}\\,cm^{-2}}$]"
        )


@requires_data()
def test_flux_points_single_bin_dnde():
    path = make_path("$GAMMAPY_DATA/tests/spectrum/flux_points/diff_flux_points.fits")
    table = Table.read(path)

    table_single_bin = table[1:2]
    fp = FluxPoints.from_table(table_single_bin, sed_type="dnde")

    with pytest.raises(ValueError):
        _ = fp.flux_ref

    with mpl_plot_check():
        fp.plot(sed_type="e2dnde")

    with pytest.raises(ValueError):
        fp.to_table(sed_type="flux")

    table = fp.to_table(sed_type="dnde")

    assert_allclose(table["e_ref"], 153.992 * u.MeV, rtol=0.001)
    assert "e_min" not in table.colnames
    assert "e_max" not in table.colnames


@requires_data()
def test_compute_flux_points_dnde_fermi():
    """
    Test compute_flux_points_dnde on fermi source.
    """
    fermi_3fgl = SourceCatalog3FGL()
    source = fermi_3fgl["3FGL J0835.3-4510"]
    flux_points = source.flux_points
    table = source.flux_points_table

    for column in ["e2dnde", "e2dnde_errn", "e2dnde_errp", "e2dnde_ul"]:
        actual = table[column].quantity
        desired = getattr(flux_points, column).quantity.squeeze()
        assert_quantity_allclose(actual[:-1], desired[:-1], rtol=0.05)


@requires_data()
def test_plot_fp_no_ul():
    path = make_path("$GAMMAPY_DATA/tests/spectrum/flux_points/diff_flux_points.fits")
    table = Table.read(path)
    table.remove_column("dnde_ul")
    fp = FluxPoints.from_table(table, sed_type="dnde")

    with mpl_plot_check():
        fp.plot()


@requires_data()
def test_is_ul(tmp_path):
    catalog_4fgl = SourceCatalog4FGL("$GAMMAPY_DATA/catalogs/fermi/gll_psc_v20.fit.gz")
    src = catalog_4fgl["FGES J1553.8-5325"]
    fp = src.flux_points

    is_ul = fp._data["is_ul"].data.squeeze()

    assert_allclose(fp.is_ul.data.squeeze(), is_ul)
    table = fp.to_table()
    assert_allclose(table["is_ul"].data.data, is_ul)

    fp.sqrt_ts_threshold_ul = 100
    assert_allclose(fp.is_ul.data.squeeze(), np.ones(is_ul.shape, dtype=bool))
    table = fp.to_table()
    assert_allclose(table["is_ul"].data.data, np.ones(is_ul.shape, dtype=bool))

    table.write(tmp_path / "test_modif_ul_threshold.fits")
    table_read = Table.read(tmp_path / "test_modif_ul_threshold.fits")
    assert_allclose(table_read["is_ul"].data.data, np.ones(is_ul.shape, dtype=bool))
    fp_read = FluxPoints.from_table(table_read)
    assert_allclose(fp_read.is_ul.data.squeeze(), np.ones(is_ul.shape, dtype=bool))
    assert_allclose(fp_read.to_table()["is_ul"], fp_read.is_ul.data.squeeze())

    fp.is_ul = is_ul
    assert_allclose(fp.is_ul.data.squeeze(), is_ul)
    table = fp.to_table()
    assert_allclose(table["is_ul"].data.data, is_ul)


def test_flux_points_plot_no_error_bar():
    table = Table()
    pwl = PowerLawSpectralModel()
    e_ref = np.geomspace(1, 100, 7) * u.TeV

    table["e_ref"] = e_ref
    table["dnde"] = pwl(e_ref)
    table.meta["SED_TYPE"] = "dnde"

    flux_points = FluxPoints.from_table(table)
    with mpl_plot_check():
        _ = flux_points.plot(sed_type="dnde")


@requires_data()
def test_fp_no_is_ul():
    path = make_path("$GAMMAPY_DATA/tests/spectrum/flux_points/flux_points.fits")
    table = Table.read(path)
    table.remove_column("is_ul")
    table.remove_column("flux_ul")

    fp = FluxPoints.from_table(table)
    fp_table = fp.to_table()
    assert "is_ul" not in fp_table.colnames


def test_table_columns():
    table = Table()
    table["e_min"] = np.array([10, 20, 30, 40]) * u.TeV
    table["e_max"] = np.array([20, 30, 40, 50]) * u.TeV
    table["flux"] = np.array([42, 52, 62, 72]) / (u.s * u.cm * u.cm)
    table["other"] = np.array([1, 2, 3, 4])
    table["n_dof"] = np.array([1, 2, 1, 2])

    # Get values
    model = PowerLawSpectralModel()
    table["e_ref"] = FluxPoints._energy_ref_lafferty(
        model, table["e_min"], table["e_max"]
    )
    fp = FluxPoints.from_table(table, reference_model=model)

    assert fp.available_quantities == ["norm", "n_dof"]
    assert_allclose(fp.n_dof.data.ravel(), table["n_dof"])


def likelihood_sed_table(reference):
    """Table with a different norm_scan in each row, like in Fermipy SED files.

    The log-likelihoods are -100 - (norm - 2) ** 2 / 2 and -50 - (norm - 10) ** 2 / 50.
    """
    table = Table()
    table["e_min"] = [1000.0, 10000.0] * u.MeV
    table["e_max"] = [10000.0, 100000.0] * u.MeV
    table["e_ref"] = np.sqrt(table["e_min"].quantity * table["e_max"].quantity)
    model = PowerLawSpectralModel(
        index=2, amplitude="1e-13 cm-2 s-1 MeV-1", reference="1 GeV"
    )
    ref_flux = model.integral(table["e_min"].quantity, table["e_max"].quantity)
    ref_eflux = model.energy_flux(table["e_min"].quantity, table["e_max"].quantity)
    table["ref_dnde"] = model(table["e_ref"].quantity).value * u.Unit("ph/(MeV cm2 s)")
    table["ref_flux"] = ref_flux.to_value("cm-2 s-1") * u.Unit("ph/(cm2 s)")
    table["ref_eflux"] = ref_eflux.to_value("MeV cm-2 s-1") * u.Unit("MeV/(cm2 s)")
    table["norm"] = [2.0, 10.0]
    table["norm_err"] = [1.0, 5.0]
    table["norm_ul"] = [3.5, 17.5]
    table["ts"] = [4.0, 4.0]
    table["loglike"] = [-100.0, -50.0]
    table["norm_scan"] = [[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 5.0, 10.0, 15.0, 20.0]]
    if reference == "loglike":
        table["dloglike_scan"] = [[-2.0, -0.5, 0.0, -0.5, -2.0]] * 2
    else:
        table["loglike_null"] = [-102.0, -52.0]
        table["dloglike_scan"] = [[0.0, 1.5, 2.0, 1.5, 0.0]] * 2
    return table


@pytest.mark.parametrize("reference", ["loglike", "loglike_null"])
def test_read_likelihood_sed(tmp_path, reference):
    table = likelihood_sed_table(reference)
    fits.BinTableHDU(table, name="SED").writeto(tmp_path / "sed.fits")
    fp = FluxPoints.read(tmp_path / "sed.fits", sed_type="likelihood")

    nan = np.nan
    norm = [0, 1, 2, 3, 4, 5, 10, 15, 20]
    stat_scan = [
        [204, 201, 200, 201, 204, nan, nan, nan, nan],
        [104, nan, nan, nan, nan, 101, 100, 101, 104],
    ]
    assert_allclose(fp.stat_scan.geom.axes["norm"].center, norm)
    assert_allclose(fp.stat_scan.data.squeeze(), stat_scan)
    assert_allclose(fp.stat.data.squeeze(), [200, 100])
    if reference == "loglike_null":
        assert_allclose(fp.stat_null.data.squeeze(), [204, 104])

    fp_ul = fp.recompute_ul(n_sigma_ul=1.5)
    assert_allclose(fp_ul.norm_ul.data.squeeze(), [3.5, 17.5], rtol=1e-5)

    for filename in ["test.fits", "test.ecsv"]:
        fp.write(tmp_path / filename)
        actual = FluxPoints.read(tmp_path / filename)
        assert_allclose(actual.stat_scan.geom.axes["norm"].center, norm)
        assert_allclose(actual.stat_scan.data.squeeze(), stat_scan)


def test_likelihood_sed_norm_scan_round_off():
    """The norm 1.3 is in both scans, but differs by round-off."""
    table = likelihood_sed_table("loglike")
    norm, norm_err = np.array([[1.0], [2.0]]), np.array([[0.1], [0.2]])
    n_sigma = np.linspace(-4, 4, 17)
    table["norm"], table["norm_err"] = norm[:, 0], norm_err[:, 0]
    table["norm_scan"] = norm + norm_err * n_sigma
    table["dloglike_scan"] = [-0.5 * n_sigma**2] * 2
    fp = FluxPoints.from_table(table, sed_type="likelihood")

    axis = fp.stat_scan.geom.axes["norm"]
    assert axis.nbin == len(np.unique(table["norm_scan"].round(10)))
    assert_allclose(fp.recompute_ul(n_sigma_ul=2).norm_ul.data.squeeze(), [1.2, 2.4])

    for idx, stat in enumerate([200, 100]):
        fp_bin = fp.slice_by_idx({"energy": slice(idx, idx + 1)})
        stat_scan = fp_bin.stat_scan.data.squeeze()
        valid = np.isfinite(stat_scan)
        assert_allclose(axis.center[valid], table["norm_scan"][idx])
        assert_allclose(stat_scan[valid], stat + n_sigma**2)


def test_likelihood_sed_lightcurve_format():
    table = likelihood_sed_table("loglike")
    table_lc = Table({"time_min": [60000.0], "time_max": [60001.0]})
    table_lc.meta.update({"MJDREFI": 0, "MJDREFF": 0.0, "TIMESYS": "tt"})
    table_lc.meta.update({"TIMEUNIT": "d", "SED_TYPE": "likelihood"})
    for name in table.colnames:
        table_lc[name] = table[name][np.newaxis]

    lc = FluxPoints.from_table(table_lc, reference_model=PowerLawSpectralModel())
    fp = FluxPoints.from_table(table, sed_type="likelihood")
    assert lc.stat_scan.geom.axes.names == ["norm", "energy", "time"]
    assert_allclose(lc.stat_scan.data[0], fp.stat_scan.data)


def test_likelihood_sed_plot_ts_profiles():
    table = likelihood_sed_table("loglike")
    fp = FluxPoints.from_table(table, sed_type="likelihood")
    with mpl_plot_check():
        ax = fp.plot_ts_profiles(sed_type="dnde", vmin=-10)

    mesh = ax.collections[0]
    values = np.ma.filled(mesh.get_array().astype(float), np.nan).reshape((-1, 2)).T
    edges = mesh.get_coordinates()[:, 0, 1]
    dnde = np.sqrt(edges[1:] * edges[:-1])
    for value, dnde_ref, norm, norm_err in zip(
        values, fp.dnde_ref.squeeze().to_value("TeV-1 s-1 cm-2"), [2, 10], [1, 5]
    ):
        norm_plot = dnde / dnde_ref
        expected = -(((norm_plot - norm) / norm_err) ** 2)
        expected[norm_plot > norm + 2 * norm_err] = np.nan
        assert_allclose(value, expected, atol=1e-6)


@pytest.mark.parametrize("time_min", [[0, 1], [0, 3]], ids=["contiguous", "gap"])
def test_likelihood_lightcurve_plot_ts_profiles(time_min):
    table = likelihood_sed_table("loglike")
    table_lc = Table({"time_min": time_min, "time_max": np.add(time_min, 1)})
    table_lc.meta.update({"MJDREFI": 60000, "MJDREFF": 0.0, "TIMESYS": "tt"})
    table_lc.meta.update({"TIMEUNIT": "d", "SED_TYPE": "likelihood"})
    for name in table.colnames:
        column = table[name][:, np.newaxis]
        if name.startswith(("e_", "ref_")):  # one energy bin for both times
            column[1] = column[0]
        table_lc[name] = column

    lc = FluxPoints.from_table(table_lc, reference_model=PowerLawSpectralModel())
    with mpl_plot_check():
        ax = lc.plot_ts_profiles(sed_type="dnde", vmin=-10)

    mesh = ax.collections[0]
    n_time = 2 if time_min[1] == 1 else 3
    values = (
        np.ma.filled(mesh.get_array().astype(float), np.nan).reshape((-1, n_time)).T
    )
    edges = mesh.get_coordinates()[:, 0, 1]
    dnde_ref = lc.dnde_ref.squeeze().to_value("TeV-1 s-1 cm-2")
    norm_plot = (edges[1:] + edges[:-1]) / 2 / dnde_ref
    for value, norm, norm_err in zip(values[[0, -1]], [2, 10], [1, 5]):
        expected = -(((norm_plot - norm) / norm_err) ** 2)
        expected[norm_plot > norm + 2 * norm_err] = np.nan
        assert_allclose(value, expected, atol=1e-6)

    # nothing is plotted in the gap
    assert np.all(np.isnan(values[1:-1]))


def test_likelihood_sed_resample_axis():
    fp = FluxPoints.from_table(likelihood_sed_table("loglike"), sed_type="likelihood")
    axis = MapAxis.from_energy_edges([1, 100] * u.GeV)
    with pytest.raises(ValueError, match="different norm values"):
        fp.resample_axis(axis_new=axis)


@requires_data()
def test_resample_axis():
    lc_1d = FluxPoints.read(
        "$GAMMAPY_DATA/estimators/pks2155_hess_lc/pks2155_hess_lc.fits",
        format="lightcurve",
    )
    axis_new = get_rebinned_axis(
        lc_1d, method="fixed-bins", group_size=5, axis_name="time"
    )
    l1 = lc_1d.resample_axis(axis_new=axis_new)
    assert_allclose(l1.norm.data.ravel()[0:2], [1.56321943, 2.12845751], rtol=1e-3)
    assert_allclose(l1.norm_err.data.ravel()[0:2], [0.03904136, 0.03977413], rtol=1e-3)
    assert_allclose(l1.n_dof.data.ravel()[0], 5.0)
    assert l1.success.data.ravel()[0]

    axis_new = get_rebinned_axis(
        lc_1d, method="min-ts", ts_threshold=300, axis_name="time"
    )
    l1 = lc_1d.resample_axis(axis_new=axis_new)
    assert_allclose(l1.norm_err.data.ravel()[0:2], [0.072236, 0.092942], rtol=1e-3)
    assert_allclose(l1.ts.data.ravel()[0:2], [312.742222, 454.99609], rtol=1e-3)
    assert_allclose(l1.stat_null.data.ravel()[0:2], [319.8675, 462.329], rtol=1e-3)
    assert l1.success.data.ravel()[0]
    assert_allclose(l1.n_dof.data[0][0][0][0], 2)

    path = make_path("$GAMMAPY_DATA/tests/spectrum/flux_points/flux_points.fits")
    table = Table.read(path)
    fp = FluxPoints.from_table(table)
    with pytest.raises(ValueError):
        fp.resample_axis(axis_new=MapAxis.from_nodes([0, 1, 2]))


def test_flux_point_init():
    table = Table()
    table["norm"] = np.array([10, 20, 30, 40])
    table["e_min"] = np.array([10, 20, 30, 40]) * u.TeV
    table["e_max"] = np.array([20, 30, 40, 50]) * u.TeV
    norm_map = RegionNDMap.from_table(table=table, colname="norm", format="gadf-sed")

    maps = dict(norm=norm_map)
    # Get values
    model = PowerLawSpectralModel()
    table["e_ref"] = FluxPoints._energy_ref_lafferty(
        model, table["e_min"], table["e_max"]
    )
    fp = FluxPoints(maps, reference_model=model)

    assert fp.available_quantities == ["norm"]
    assert_allclose(fp.norm.data.ravel(), [10, 20, 30, 40])


@requires_data()
def test_recompute_ul():
    flux_points = FluxPoints.read(
        "$GAMMAPY_DATA/estimators/crab_hess_fp/crab_hess_fp.fits"
    )
    value_scan = flux_points.stat_scan.geom.axes["norm"].center
    idx = 0
    stat_scan = flux_points.stat_scan.data[idx].squeeze()

    with pytest.raises(
        ValueError,
        match="Statistic profile has no finite value therefore no best-fit value can be determined.",
    ):
        stat_profile_ul_scipy(value_scan, stat_scan, delta_ts=4)

    # As we have the above error, the recompute_ul should set this first value to NaN
    recomputed = flux_points.recompute_ul()
    assert_allclose(recomputed.norm_ul.data[0][0], np.nan)


@requires_data()
def test_squash_fluxpoints():
    fp1 = FluxPoints.read("$GAMMAPY_DATA/estimators/crab_hess_fp/crab_hess_fp.fits")
    energy_axis = fp1.geom.axes["energy"]
    squash_fp1 = squash_fluxpoints(flux_point=fp1, axis=energy_axis)
    assert squash_fp1.geom.axes.names == []
    assert len(fp1.stat.data) == 5
    assert len(squash_fp1.stat.data) == 1

    fp2 = FluxPoints.read(
        "$GAMMAPY_DATA/estimators/pks2155_hess_lc/pks2155_hess_lc.fits",
        format="lightcurve",
    )
    time_axis = fp2.geom.axes["time"]
    squash_fp2 = squash_fluxpoints(fp2, axis=time_axis)
    assert squash_fp2.geom.axes["energy"].nbin == 1
    assert len(fp2.stat.data) == 34
    assert len(squash_fp2.stat.data) == 1
