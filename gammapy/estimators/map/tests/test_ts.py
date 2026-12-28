# Licensed under a 3-clause BSD style license - see LICENSE.rst
from copy import deepcopy

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import Angle, SkyCoord
from numpy.testing import assert_allclose
from scipy.stats import pearsonr

from gammapy.datasets import Datasets, MapDataset, MapDatasetOnOff
from gammapy.estimators import ExcessMapEstimator, TSMapEstimator
from gammapy.estimators.utils import (
    approximate_profile_map,
    combine_flux_maps,
    get_combined_flux_maps,
    get_combined_significance_maps,
    get_flux_map_from_profile,
)
from gammapy.irf import EDispKernelMap, PSFMap
from gammapy.maps import Map, MapAxis, WcsGeom
from gammapy.modeling.models import (
    ConstantSpatialModel,
    DiskSpatialModel,
    GaussianSpatialModel,
    PointSpatialModel,
    PowerLawSpectralModel,
    SkyModel,
    TemplateSpatialModel,
)
from gammapy.utils.testing import requires_data, requires_dependency


@pytest.fixture(scope="session")
def fake_dataset():
    axis = MapAxis.from_energy_bounds(0.1, 10, 5, unit="TeV", name="energy")
    axis_true = MapAxis.from_energy_bounds(0.05, 20, 10, unit="TeV", name="energy_true")

    geom = WcsGeom.create(npix=50, binsz=0.02, axes=[axis])
    dataset = MapDataset.create(geom)
    dataset.psf = PSFMap.from_gauss(axis_true, sigma="0.05 deg")
    dataset.mask_safe += np.ones(dataset.data_shape, dtype=bool)
    dataset.background += 1
    dataset.exposure += 1e12 * u.cm**2 * u.s

    spatial_model = PointSpatialModel()
    spectral_model = PowerLawSpectralModel(amplitude="1e-10 cm-2s-1TeV-1", index=2)
    model = SkyModel(
        spatial_model=spatial_model, spectral_model=spectral_model, name="source"
    )
    dataset.models = [model]
    dataset.fake(random_state=42)
    return dataset


@pytest.fixture(scope="session")
def input_dataset():
    filename = "$GAMMAPY_DATA/tests/unbundled/poisson_stats_image/input_all.fits.gz"

    energy = MapAxis.from_energy_bounds("0.1 TeV", "1 TeV", 1)
    energy_true = MapAxis.from_energy_bounds("0.1 TeV", "1 TeV", 1, name="energy_true")

    counts2d = Map.read(filename, hdu="counts")
    counts = counts2d.to_cube([energy])
    exposure2d = Map.read(filename, hdu="exposure")
    exposure2d = Map.from_geom(exposure2d.geom, data=exposure2d.data, unit="cm2s")
    exposure = exposure2d.to_cube([energy_true])
    background2d = Map.read(filename, hdu="background")
    background = background2d.to_cube([energy])

    # add mask
    mask2d_data = np.ones_like(background2d.data).astype("bool")
    mask2d_data[0:40, :] = False
    mask2d = Map.from_geom(geom=counts2d.geom, data=mask2d_data)
    mask = mask2d.to_cube([energy])

    name = "test-dataset"
    return MapDataset(
        counts=counts,
        exposure=exposure,
        background=background,
        mask_safe=mask,
        name=name,
    )


@pytest.fixture(scope="session")
def fermi_dataset():
    size = Angle("3 deg", "3.5 deg")
    counts = Map.read("$GAMMAPY_DATA/fermi-3fhl-gc/fermi-3fhl-gc-counts-cube.fits.gz")
    counts = counts.cutout(counts.geom.center_skydir, size)

    background = Map.read(
        "$GAMMAPY_DATA/fermi-3fhl-gc/fermi-3fhl-gc-background-cube.fits.gz"
    )
    background = background.cutout(background.geom.center_skydir, size)

    exposure = Map.read(
        "$GAMMAPY_DATA/fermi-3fhl-gc/fermi-3fhl-gc-exposure-cube.fits.gz"
    )
    exposure = exposure.cutout(exposure.geom.center_skydir, size)

    psfmap = PSFMap.read(
        "$GAMMAPY_DATA/fermi-3fhl-gc/fermi-3fhl-gc-psf-cube.fits.gz", format="gtpsf"
    )
    edisp = EDispKernelMap.from_diagonal_response(
        energy_axis=counts.geom.axes["energy"],
        energy_axis_true=exposure.geom.axes["energy_true"],
    )

    return MapDataset(
        counts=counts,
        background=background,
        exposure=exposure,
        psf=psfmap,
        name="fermi-3fhl-gc",
        edisp=edisp,
    )


@requires_data()
def test_compute_ts_map(input_dataset):
    """Minimal test of compute_ts_image"""
    spatial_model = GaussianSpatialModel(sigma="0.1 deg")
    spectral_model = PowerLawSpectralModel(index=2)
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)
    ts_estimator = TSMapEstimator(
        kernel_model=kernel_model, threshold=1, selection_optional=[]
    )

    kernel = ts_estimator.estimate_kernel(dataset=input_dataset)
    assert_allclose(kernel.geom.width, 1.22 * u.deg)
    assert_allclose(kernel.data.sum(), 1.0)

    result = ts_estimator.run(input_dataset)
    assert_allclose(result["ts"].data[0, 99, 99], 1704.23, rtol=1e-2)
    assert_allclose(result["niter"].data[0, 99, 99], 7)
    assert_allclose(result["flux"].data[0, 99, 99], 1.02e-09, rtol=1e-2)
    assert_allclose(result["flux_err"].data[0, 99, 99], 3.84e-11, rtol=1e-2)
    assert_allclose(result["npred"].data[0, 99, 99], 4744.020361, rtol=1e-2)
    assert_allclose(result["npred_excess"].data[0, 99, 99], 1026.874063, rtol=1e-2)
    assert_allclose(result["npred_excess_err"].data[0, 99, 99], 38.470995, rtol=1e-2)

    assert result["flux"].unit == u.Unit("cm-2s-1")
    assert result["flux_err"].unit == u.Unit("cm-2s-1")

    # Check mask is correctly taken into account
    assert np.isnan(result["ts"].data[0, 30, 40])

    energy_axis = result["ts"].geom.axes["energy"]
    assert_allclose(energy_axis.edges.value, [0.1, 1])


@requires_dependency("numba")
@requires_data()
def test_compute_ts_map_jit(input_dataset):
    """Minimal test of compute_ts_image with jit compilation backend"""
    import gammapy.utils.compilation as compilation

    compilation.COMPILATION_BACKEND_DEFAULT = compilation.CompilationBackendEnum.jit

    spatial_model = GaussianSpatialModel(sigma="0.1 deg")
    spectral_model = PowerLawSpectralModel(index=2)
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)
    ts_estimator = TSMapEstimator(
        kernel_model=kernel_model, threshold=1, selection_optional=[]
    )

    kernel = ts_estimator.estimate_kernel(dataset=input_dataset)
    assert_allclose(kernel.geom.width, 1.22 * u.deg)
    assert_allclose(kernel.data.sum(), 1.0)

    result = ts_estimator.run(input_dataset)
    assert_allclose(result["ts"].data[0, 99, 99], 1704.23, rtol=1e-2)
    assert_allclose(result["niter"].data[0, 99, 99], 7)
    assert_allclose(result["flux"].data[0, 99, 99], 1.02e-09, rtol=1e-2)
    assert_allclose(result["flux_err"].data[0, 99, 99], 3.84e-11, rtol=1e-2)
    assert_allclose(result["npred"].data[0, 99, 99], 4744.020361, rtol=1e-2)
    assert_allclose(result["npred_excess"].data[0, 99, 99], 1026.874063, rtol=1e-2)
    assert_allclose(result["npred_excess_err"].data[0, 99, 99], 38.470995, rtol=1e-2)

    assert result["flux"].unit == u.Unit("cm-2s-1")
    assert result["flux_err"].unit == u.Unit("cm-2s-1")

    # Check mask is correctly taken into account
    assert np.isnan(result["ts"].data[0, 30, 40])

    energy_axis = result["ts"].geom.axes["energy"]
    assert_allclose(energy_axis.edges.value, [0.1, 1])

    compilation.COMPILATION_BACKEND_DEFAULT = compilation.CompilationBackendEnum.cython


@requires_data()
@requires_dependency("ray")
def test_compute_ts_map_parallel_ray(input_dataset):
    """Minimal test of compute_ts_image"""
    spatial_model = GaussianSpatialModel(sigma="0.1 deg")
    spectral_model = PowerLawSpectralModel(index=2)
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    ts_estimator = TSMapEstimator(
        kernel_model=kernel_model,
        threshold=1,
        selection_optional=[],
        parallel_backend="ray",
        n_jobs=2,
    )
    assert ts_estimator.parallel_backend == "ray"
    assert ts_estimator.n_jobs == 2

    result = ts_estimator.run(input_dataset)
    assert_allclose(result["ts"].data[0, 99, 99], 1704.23, rtol=1e-2)
    assert_allclose(result["niter"].data[0, 99, 99], 7)
    assert_allclose(result["flux"].data[0, 99, 99], 1.02e-09, rtol=1e-2)
    assert_allclose(result["flux_err"].data[0, 99, 99], 3.84e-11, rtol=1e-2)
    assert_allclose(result["npred"].data[0, 99, 99], 4744.020361, rtol=1e-2)
    assert_allclose(result["npred_excess"].data[0, 99, 99], 1026.874063, rtol=1e-2)
    assert_allclose(result["npred_excess_err"].data[0, 99, 99], 38.470995, rtol=1e-2)


@requires_data()
def test_compute_ts_map_parallel_multiprocessing(input_dataset):
    """Minimal test of compute_ts_image"""
    spatial_model = GaussianSpatialModel(sigma="0.1 deg")
    spectral_model = PowerLawSpectralModel(index=2)
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    ts_estimator = TSMapEstimator(
        kernel_model=kernel_model,
        threshold=1,
        selection_optional=[],
        n_jobs=3,
        parallel_backend="multiprocessing",
    )

    result = ts_estimator.run(input_dataset)

    assert ts_estimator.n_jobs == 3
    assert_allclose(result["ts"].data[0, 99, 99], 1704.23, rtol=1e-2)
    assert_allclose(result["niter"].data[0, 99, 99], 7)
    assert_allclose(result["flux"].data[0, 99, 99], 1.02e-09, rtol=1e-2)
    assert_allclose(result["flux_err"].data[0, 99, 99], 3.84e-11, rtol=1e-2)
    assert_allclose(result["npred"].data[0, 99, 99], 4744.020361, rtol=1e-2)
    assert_allclose(result["npred_excess"].data[0, 99, 99], 1026.874063, rtol=1e-2)
    assert_allclose(result["npred_excess_err"].data[0, 99, 99], 38.470995, rtol=1e-2)


@requires_data()
def test_compute_ts_map_psf(fermi_dataset):
    spatial_model = PointSpatialModel()
    spectral_model = PowerLawSpectralModel(amplitude="1e-22 cm-2 s-1 keV-1")
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    estimator = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="1 deg",
        selection_optional=["ul", "errn-errp"],
    )
    result = estimator.run(fermi_dataset)

    assert_allclose(result["ts"].data[0, 29, 29], 762.890201, rtol=2e-3)
    assert_allclose(result["niter"].data[0, 29, 29], 7)
    assert_allclose(result["flux"].data[0, 29, 29], 1.267113e-09, rtol=2e-3)
    assert_allclose(result["flux_err"].data[0, 29, 29], 7.766778e-11, rtol=2e-3)
    assert_allclose(result["flux_errp"].data[0, 29, 29], 7.984043e-11, rtol=2e-3)
    assert_allclose(result["flux_errn"].data[0, 29, 29], 7.439551e-11, rtol=2e-3)
    assert_allclose(result["flux_ul"].data[0, 29, 29], 1.429154e-09, rtol=2e-3)

    assert result["flux"].unit == u.Unit("cm-2s-1")
    assert result["flux_err"].unit == u.Unit("cm-2s-1")
    assert result["flux_ul"].unit == u.Unit("cm-2s-1")


@requires_data()
def test_compute_ts_map_energy(fermi_dataset):
    spatial_model = PointSpatialModel()
    spectral_model = PowerLawSpectralModel(amplitude="1e-22 cm-2 s-1 keV-1")
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    estimator = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="0.6 deg",
        energy_edges=[10, 100, 1000] * u.GeV,
        sum_over_energy_groups=False,
    )

    result = estimator.run(fermi_dataset)
    result.filter_success_nan = False

    assert_allclose(result.ts.data[1, 43, 30], 0.198733, atol=0.01)
    assert not result["success"].data[1, 43, 30]

    assert_allclose(result["ts"].data[:, 29, 29], [801.979345, 16.999203], rtol=1e-2)
    assert_allclose(
        result["flux"].data[:, 29, 29], [1.233119e-09, 3.590694e-11], rtol=1e-2
    )
    assert_allclose(
        result["flux_err"].data[:, 29, 29], [7.382305e-11, 1.338985e-11], rtol=1e-2
    )
    assert_allclose(result["niter"].data[:, 29, 29], [6, 6])

    energy_axis = result["ts"].geom.axes["energy"]
    assert_allclose(energy_axis.edges.to_value("GeV"), [10, 84.471641, 500], rtol=1e-4)

    fermi_dataset_maksed = fermi_dataset.copy()
    mask_safe = Map.from_geom(fermi_dataset.counts.geom, dtype=bool)
    mask_safe.data[:-3, :, :] = True

    fermi_dataset_maksed.mask_safe = mask_safe

    result = estimator.run(fermi_dataset_maksed)
    result.filter_success_nan = False

    assert_allclose(result.ts.data[1, 43, 30], 0.164831, atol=0.01)
    assert not result["success"].data[1, 43, 30]

    assert_allclose(result["ts"].data[:, 29, 29], [795.815842, 8.777864], rtol=1e-2)
    assert_allclose(
        result["flux"].data[:, 29, 29], [1.229988e-09, 3.866755e-11], rtol=1e-2
    )
    assert_allclose(
        result["flux_err"].data[:, 29, 29], [7.376775e-11, 1.856279e-11], rtol=1e-2
    )
    assert_allclose(result["niter"].data[:, 29, 29], [6, 6])

    energy_axis = result["ts"].geom.axes["energy"]
    assert_allclose(energy_axis.edges.to_value("GeV"), [10, 84.471641, 500], rtol=1e-4)


@requires_data()
def test_compute_ts_map_invalid(fermi_dataset):
    spatial_model = PointSpatialModel()
    spectral_model = PowerLawSpectralModel(amplitude="1e-22 cm-2 s-1 keV-1")
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    estimator = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="0.6 deg",
        energy_edges=[10, 100, 1000] * u.GeV,
        sum_over_energy_groups=False,
    )

    fermi_dataset_empty = fermi_dataset.copy()
    fermi_dataset_empty.background = None
    with pytest.raises(ValueError):
        result = estimator.run(fermi_dataset_empty)
    fermi_dataset_empty = fermi_dataset.copy()
    fermi_dataset_empty.background.data = 0
    with pytest.raises(ValueError):
        result = estimator.run(fermi_dataset_empty)

    fermi_dataset_empty = fermi_dataset.copy()
    mask_safe = Map.from_geom(fermi_dataset.counts.geom, dtype=bool)
    fermi_dataset_empty.mask_safe = mask_safe
    with pytest.raises(ValueError):
        result = estimator.run(fermi_dataset_empty)

    spatial_model = ConstantSpatialModel(value=0 / u.sr)
    spectral_model = PowerLawSpectralModel(amplitude="1e-22 cm-2 s-1 keV-1")
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    estimator = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="0.6 deg",
        energy_edges=[10, 100, 1000] * u.GeV,
        sum_over_energy_groups=False,
    )

    result = estimator.run(fermi_dataset)
    assert_allclose(result["ts"].data, 0)


@requires_data()
def test_compute_ts_map_downsampled(input_dataset):
    """Minimal test of compute_ts_image"""
    spatial_model = GaussianSpatialModel(sigma="0.11 deg")
    spectral_model = PowerLawSpectralModel(index=2)
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    ts_estimator = TSMapEstimator(
        kernel_model=kernel_model,
        downsampling_factor=2,
        kernel_width="1 deg",
        selection_optional=["ul"],
    )
    result = ts_estimator.run(input_dataset)

    assert_allclose(result["ts"].data[0, 99, 99], 1661.49, rtol=1e-2)
    assert_allclose(result["niter"].data[0, 99, 99], 7)
    assert_allclose(result["flux"].data[0, 99, 99], 1.065988e-09, rtol=1e-2)
    assert_allclose(result["flux_err"].data[0, 99, 99], 4.005628e-11, rtol=1e-2)
    assert_allclose(result["flux_ul"].data[0, 99, 99], 1.14818952e-09, rtol=1e-2)

    assert result["flux"].unit == u.Unit("cm-2s-1")
    assert result["flux_err"].unit == u.Unit("cm-2s-1")
    assert result["flux_ul"].unit == u.Unit("cm-2s-1")

    # Check mask is correctly taken into account
    assert np.isnan(result["ts"].data[0, 30, 40])


@requires_data()
def test_compute_ts_map_downsampled_sqrt_ts_across_zero(input_dataset):
    """sqrt(TS) is interpolated across zero when upsampling (see #3706)."""
    dataset = input_dataset.copy(name="background-only")
    random_state = np.random.default_rng(0)
    dataset.counts.data = random_state.poisson(dataset.background.data)

    spatial_model = GaussianSpatialModel(sigma="0.11 deg")
    spectral_model = PowerLawSpectralModel(index=2)
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    ts_estimator = TSMapEstimator(
        kernel_model=kernel_model,
        downsampling_factor=4,
        kernel_width="1 deg",
        selection_optional=[],
    )
    result = ts_estimator.run(dataset)

    sqrt_ts = result.sqrt_ts.data
    sqrt_ts = sqrt_ts[np.isfinite(sqrt_ts)]
    # for a normal distribution, 7.97% of the values are in [-0.1, 0.1]
    # (about 1% with a sign-independent interpolation of TS)
    assert_allclose(np.mean(np.abs(sqrt_ts) < 0.1), 0.08, atol=0.015)
    assert_allclose(result.ts.data, result.sqrt_ts.data**2, rtol=1e-6)


@pytest.mark.xfail
def test_ts_map_stat_scan(fake_dataset):
    kernel_model = fake_dataset.models["source"]

    dataset = fake_dataset.downsample(25)

    estimator_ref = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="0.3 deg",
        energy_edges=[200, 3500] * u.GeV,
        selection_optional=["errn-errp", "ul"],
    )

    estimator = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="0.3 deg",
        selection_optional=["stat_scan"],
        energy_edges=[200, 3500] * u.GeV,
    )

    maps_ref = estimator_ref.run(dataset)
    maps = estimator.run(dataset)
    success = maps.success.data

    assert maps.stat_scan.geom.data_shape == (1, 109, 2, 2)
    ts = np.abs(maps["stat_scan"].data.min(axis=1))
    assert_allclose(ts[success], maps_ref.ts.data[success], rtol=1e-3)

    dnde_ref = maps.dnde_ref.squeeze()
    assert maps.dnde_scan_values.unit == dnde_ref.unit

    ind_best = maps.stat_scan.data.argmin(axis=1)
    ij, ik, il = np.indices(ind_best.shape)
    norm = maps.dnde_scan_values.data[ij, ind_best, ik, il] / dnde_ref.value
    assert_allclose(norm[success], maps_ref.norm.data[success], rtol=1e-5)

    stat_scan_aprrox = approximate_profile_map(maps, sqrt_ts_threshold_ul="ignore")
    ts_aprrox = np.abs(stat_scan_aprrox.data.min(axis=1))
    assert_allclose(ts_aprrox[success], maps_ref.ts.data[success], rtol=1e-3)

    stat_scan_aprrox = approximate_profile_map(maps, sqrt_ts_threshold_ul=None)
    ts_aprrox = np.abs(stat_scan_aprrox.data.min(axis=1))
    assert_allclose(ts_aprrox[success], maps_ref.ts.data[success], rtol=1e-3)

    maps_from_scan = get_flux_map_from_profile(maps)
    assert_allclose(
        maps_from_scan.ts.data[success], maps_ref.ts.data[success], rtol=1e-3
    )

    combined_map = combine_flux_maps([maps, maps], method="profile")
    assert_allclose(combined_map.ts.data, 2 * ts, rtol=1e-4)
    assert_allclose(combined_map.norm.data[success], norm[success], rtol=5e-2)

    maps1 = deepcopy(maps)
    combined_map = combine_flux_maps([maps, maps1], method="gaussian_errors")
    assert_allclose(combined_map.ts.data[success], 2 * ts[success], rtol=1e-4)
    assert_allclose(combined_map.norm.data[success], norm[success], rtol=5e-2)

    combined_map = combine_flux_maps([maps, maps1], method="distrib")
    assert_allclose(combined_map.ts.data, 2 * ts, rtol=1e-4)
    assert_allclose(combined_map.norm.data[success], norm[success], rtol=5e-2)

    combined_results = get_combined_flux_maps(
        estimator, [dataset, dataset.copy()], method="distrib"
    )
    combined_map = combined_results["flux_maps"]
    assert len(combined_results["estimator_results"]) == 2
    assert_allclose(combined_map.ts.data, 2 * ts, rtol=1e-4)
    assert_allclose(combined_map.norm.data[success], norm[success], rtol=5e-2)

    combined_map = combine_flux_maps([maps, maps1], method="profile")
    assert_allclose(combined_map.ts.data, 2 * ts, rtol=1e-4)
    assert_allclose(combined_map.norm.data[success], norm[success], rtol=5e-2)

    maps1._reference_model.parameters["amplitude"].value = 1

    combined_map = combine_flux_maps([maps, maps1], method="distrib")
    assert_allclose(combined_map.ts.data, 2 * ts, rtol=1e-4)
    assert_allclose(combined_map.norm.data[success], norm[success], rtol=5e-2)

    combined_map = combine_flux_maps([maps, maps1], method="profile")
    assert_allclose(combined_map.ts.data, 2 * ts, rtol=1e-4)
    assert_allclose(combined_map.norm.data[success], norm[success], rtol=5e-2)

    assert_allclose(maps.norm.data[success], maps_ref.norm.data[success], rtol=1e-4)
    assert_allclose(
        maps.norm_errn.data[success], maps_ref.norm_errn.data[success], rtol=5e-2
    )
    assert_allclose(
        maps.norm_errp.data[success], maps_ref.norm_errp.data[success], rtol=5e-2
    )
    assert_allclose(
        maps.norm_ul.data[success], maps_ref.norm_ul.data[success], rtol=5e-2
    )
    with pytest.raises(ValueError):
        combine_flux_maps([maps, maps1], method="test")


def test_ts_map_stat_scan_different_energy(fake_dataset):
    kernel_model = fake_dataset.models["source"]

    dataset = fake_dataset.downsample(25)

    estimator = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="0.3 deg",
        energy_edges=[200, 3500] * u.GeV,
        selection_optional=["stat_scan"],
    )

    estimator_1 = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="0.3 deg",
        selection_optional=["stat_scan"],
        energy_edges=[0.2, 10] * u.TeV,
    )

    maps = estimator.run(dataset)
    maps_1 = estimator_1.run(dataset)

    combined_map = combine_flux_maps([maps_1, maps], method="profile")
    assert combined_map.ts.data.shape == (1, 2, 2)


def test_ts_map_asimov(fake_dataset):
    model = fake_dataset.models["source"]
    asimov_dataset = fake_dataset._to_asimov_dataset()

    asimov_dataset.models = []

    estimator = TSMapEstimator(
        model,
        kernel_width=None,
        energy_edges=[0.1, 10] * u.TeV,
        sum_over_energy_groups=False,
    )
    maps = estimator.run(asimov_dataset)

    expected_dnde = model.spectral_model.amplitude.value
    expected_flux = model.spectral_model.integral(0.1 * u.TeV, 10 * u.TeV).value

    assert_allclose(maps["dnde"].data[:, 25, 25], expected_dnde, rtol=5e-2)
    assert_allclose(maps["flux"].data[:, 25, 25], expected_flux, rtol=5e-2)

    estimator = TSMapEstimator(
        model,
        kernel_width=None,
        energy_edges=[0.1, 10] * u.TeV,
        sum_over_energy_groups=True,
    )
    maps = estimator.run(asimov_dataset)

    assert_allclose(maps["dnde"].data[:, 25, 25], expected_dnde, rtol=5e-2)
    assert_allclose(maps["flux"].data[:, 25, 25], expected_flux, rtol=5e-2)


def test_ts_map_with_model(fake_dataset):
    kernel_model = fake_dataset.models["source"]
    fake_dataset = fake_dataset.copy()

    fake_dataset.models = []

    estimator = TSMapEstimator(
        kernel_model=kernel_model,
        kernel_width="0.3 deg",
        selection_optional=["ul", "errn-errp"],
        energy_edges=[200, 3500] * u.GeV,
    )
    maps = estimator.run(fake_dataset)

    assert_allclose(maps["sqrt_ts"].data[:, 25, 25], 18.369942, atol=0.1)
    assert_allclose(maps["flux"].data[:, 25, 25], 3.513e-10, atol=1e-12)
    assert_allclose(maps["flux_err"].data[0, 0, 0], 2.413244e-11, rtol=1e-4)

    fake_dataset.models = [kernel_model]
    maps = estimator.run(fake_dataset)

    assert_allclose(maps["sqrt_ts"].data[:, 25, 25], -0.231187, atol=0.1)
    assert_allclose(maps["flux"].data[:, 25, 25], -5.899423e-12, atol=1e-12)

    # Try downsampling
    estimator = TSMapEstimator(
        kernel_model,
        kernel_width="0.3 deg",
        selection_optional=[],
        downsampling_factor=2,
        energy_edges=[200, 3500] * u.GeV,
    )
    maps = estimator.run(fake_dataset)
    assert_allclose(maps["sqrt_ts"].data[:, 25, 25], -0.007133, atol=1e-3)
    assert_allclose(maps["flux"].data[:, 25, 25], -2.015715e-13, atol=1e-12)


@requires_data()
def test_compute_ts_map_with_mask_fit(fake_dataset):
    """Test of compute_ts_image with mask_fit"""
    dataset = fake_dataset.copy()
    dataset.mask_fit = Map.from_geom(dataset.mask.geom, data=True)

    spatial_model = GaussianSpatialModel(sigma="0.1 deg")
    spectral_model = PowerLawSpectralModel(index=2)
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)
    ts_estimator = TSMapEstimator(
        kernel_model=kernel_model, kernel_width="0.3 deg", selection_optional=[]
    )

    maps = ts_estimator.run(dataset)
    assert_allclose(maps["ts"].data[:, 24, 24], 1001.568122, atol=1e-12)
    assert_allclose(maps["ts"].data[:, 25, 25], 995.89413131329, atol=1e-12)

    dataset.mask_fit.data[1:, 24, 24] = False
    maps = ts_estimator.run(dataset)
    assert_allclose(maps["ts"].data[:, 24, 24], 1018.013713, atol=1e-12)
    assert_allclose(maps["ts"].data[:, 25, 25], 1012.162491, atol=1e-12)

    dataset.background.data[:, 24, 24] = np.nan
    maps = ts_estimator.run(dataset)
    assert_allclose(maps["ts"].data[:, 24, 24], np.nan, atol=1e-12)
    assert_allclose(maps["ts"].data[:, 25, 25], 975.11571, atol=1e-12)


@requires_data()
def test_compute_ts_map_with_hole(fake_dataset):
    """Test of compute_ts_image with a null exposure at the center of the map"""
    holes_dataset = fake_dataset.copy("holes_dataset")
    i, j, _ = holes_dataset.exposure.geom.center_pix
    holes_dataset.exposure.data[:, np.int_(i), np.int_(j)] = 0.0

    spatial_model = GaussianSpatialModel(sigma="0.1 deg")
    spectral_model = PowerLawSpectralModel(index=2)
    kernel_model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)
    ts_estimator = TSMapEstimator(
        kernel_model=kernel_model, threshold=1, selection_optional=[]
    )

    kernel = ts_estimator.estimate_kernel(dataset=holes_dataset)
    assert_allclose(kernel.geom.width, 1.0 * u.deg)
    assert_allclose(kernel.data.sum(), kernel.data.shape[0])

    holes_dataset.exposure.data[...] = 0.0
    with pytest.raises(ValueError):
        kernel = ts_estimator.estimate_kernel(dataset=holes_dataset)


def test_ts_map_deprecated_model_argument():
    """Test that the deprecated model argument is mapped to kernel_model."""
    spatial_model = PointSpatialModel()
    spectral_model = PowerLawSpectralModel(index=2)
    model = SkyModel(spatial_model=spatial_model, spectral_model=spectral_model)

    from gammapy.utils.deprecation import GammapyDeprecationWarning

    with pytest.warns(GammapyDeprecationWarning):
        estimator = TSMapEstimator(model=model)

    assert estimator.kernel_model is model


def test_MapDatasetOnOff_error():
    """Test raise error when applying TSMapEStimator to MapDatasetOnOff"""
    axis = MapAxis.from_edges([1, 10] * u.TeV, name="energy")
    geom = WcsGeom.create(width=1, axes=[axis])
    dataset_on_off = MapDatasetOnOff.create(geom)

    ts_estimator = TSMapEstimator()
    with pytest.raises(TypeError):
        ts_estimator.run(dataset=dataset_on_off)


@requires_data()
def test_with_TemplateSpatialModel():
    # Test for bug reported in 4920
    dataset = MapDataset.read("$GAMMAPY_DATA/cta-1dc-gc/cta-1dc-gc.fits.gz")
    dataset = dataset.downsample(10)
    filename = "$GAMMAPY_DATA/catalogs/fermi/Extended_archive_v18/Templates/RXJ1713_2016_250GeV.fits.gz"
    model = TemplateSpatialModel.read(filename, normalize=False)
    model.position = SkyCoord(0, 0, unit="deg", frame="galactic")
    sky_model = SkyModel(spatial_model=model, spectral_model=PowerLawSpectralModel())
    dataset.models = sky_model
    estimator = TSMapEstimator(
        kernel_model=sky_model,
        energy_edges=[1.0, 5.0] * u.TeV,
        n_jobs=4,
    )

    result = estimator.run(dataset)
    assert_allclose(result["sqrt_ts"].data[0, 12, 16], 22.3658, rtol=1e-3)


def test_joint_ts_map(fake_dataset):
    kernel_model = fake_dataset.models["source"]
    fake_dataset = fake_dataset.copy()
    fake_dataset2 = fake_dataset.copy()

    fake_dataset.models = [kernel_model]
    fake_dataset2.models = [kernel_model]

    estimator = TSMapEstimator(
        kernel_model=kernel_model, selection_optional=[], sum_over_energy_groups=True
    )
    assert estimator.sum_over_energy_groups

    result = estimator.run(fake_dataset)
    assert_allclose(result["npred_excess"].data.sum(), 912.92157, rtol=1e-3)
    assert_allclose(result["sqrt_ts"].data[0, 10, 10], 1.462328, rtol=1e-3)

    result = get_combined_significance_maps(estimator, [fake_dataset, fake_dataset2])

    assert_allclose(result["npred_excess"].data.sum(), 2 * 912.92157, rtol=1e-3)
    assert_allclose(result["significance"].data[10, 10], 1.563892, rtol=1e-3)
    assert_allclose(
        result["df"].data, 2 * (~np.isnan(result["significance"].data)), rtol=1e-3
    )

    estimator = TSMapEstimator(
        kernel_model=kernel_model,
        threshold=1,
        selection_optional="all",
        sum_over_energy_groups=True,
    )
    result = estimator.run([fake_dataset, fake_dataset2])
    assert_allclose(result["sqrt_ts"].data[0, 10, 10], 2.068044, rtol=1e-3)


@requires_data()
def test_joint_ts_map_hawc():
    datasets = Datasets.read("$GAMMAPY_DATA/hawc/DL4/HAWC_pass4_public_Crab.yaml")
    datasets = Datasets(datasets[-2:])

    estimator = TSMapEstimator(
        kernel_width=2 * u.deg,
        sum_over_energy_groups=False,
        n_jobs=4,
    )
    result = estimator.run(datasets)
    assert_allclose(result["flux"].data[0, 59, 59], 4.034048e-12, rtol=1e-3)
    assert_allclose(result["sqrt_ts"].data[0, 59, 59], 12.277102, rtol=1e-3)

    estimator = TSMapEstimator(
        kernel_width=2 * u.deg,
        sum_over_energy_groups=False,
        selection_optional=["stat_scan"],
        n_jobs=4,
    )
    result = estimator.run(datasets)
    assert_allclose(result["flux"].data[0, 59, 59], 4.034048e-12, rtol=1e-3)
    assert_allclose(result["sqrt_ts"].data[0, 59, 59], 12.277102, rtol=1e-3)
    assert result.stat_scan.geom.data_shape == (1, 109, 120, 120)
    assert result.dnde_scan_values.geom.data_shape == (1, 109, 120, 120)
    assert_allclose(
        result["dnde_scan_values"].data[0, 0, 59, 59], -3.164557e-13, rtol=1e-3
    )
    assert_allclose(result["stat_scan"].data[0, 0, 59, 59], 5093.431946, rtol=1e-3)

    estimator = TSMapEstimator(
        kernel_width=2 * u.deg, sum_over_energy_groups=True, n_jobs=4
    )
    result = estimator.run(datasets)
    assert_allclose(result["flux"].data[0, 59, 59], 4.174005e-12, rtol=1e-3)
    assert_allclose(result["sqrt_ts"].data[0, 59, 59], 12.511975, rtol=1e-3)

    estimator = TSMapEstimator(
        kernel_width=2 * u.deg,
        sum_over_energy_groups=True,
        selection_optional=["stat_scan"],
        n_jobs=4,
    )
    result = estimator.run(datasets)
    assert_allclose(result["flux"].data[0, 59, 59], 4.174005e-12, rtol=1e-3)
    assert_allclose(result["sqrt_ts"].data[0, 59, 59], 12.511975, rtol=1e-3)
    assert result.stat_scan.geom.data_shape == (1, 109, 120, 120)
    assert result.dnde_scan_values.geom.data_shape == (1, 109, 120, 120)
    assert_allclose(
        result["dnde_scan_values"].data[0, 0, 59, 59], -3.164557e-13, rtol=1e-3
    )
    assert_allclose(result["stat_scan"].data[0, 0, 59, 59], 5948.732845, rtol=1e-3)

    estimator = TSMapEstimator(
        kernel_width=2 * u.deg,
        sum_over_energy_groups=True,
        selection_optional=["sensitivity"],
        n_jobs=4,
    )
    result = estimator.run(datasets)
    assert_allclose(result["norm_sensitivity"].data[0, 59, 59], 1.056892, rtol=1e-3)
    assert_allclose(result["flux_sensitivity"].data[0, 59, 59], 1.053547e-12, rtol=1e-3)
    assert_allclose(
        result["eflux_sensitivity"].data[0, 59, 59], 6.083196e-12, rtol=1e-3
    )
    assert_allclose(result["dnde_sensitivity"].data[0, 59, 59], 3.344594e-15, rtol=1e-3)
    assert_allclose(
        result["e2dnde_sensitivity"].data[0, 59, 59], 1.056892e-12, rtol=1e-3
    )


def test_tsmap_extended_source():
    energy_axis = MapAxis.from_energy_bounds(
        0.8 * u.TeV, 80 * u.TeV, nbin=2, name="energy"
    )
    energy_axis_true = MapAxis.from_energy_bounds(
        "0.1 TeV", "100 TeV", nbin=2, per_decade=True, name="energy_true"
    )

    center = SkyCoord(l=6.773950, b=-4.789072, unit="deg", frame="galactic")

    geom = WcsGeom.create(
        binsz=0.1, skydir=center, width=3 * u.deg, frame="galactic", axes=[energy_axis]
    )

    test = MapDataset.create(geom, energy_axis_true)
    test.exposure.data = 1
    test.background.data = 2
    test.counts.data = 3
    test.mask_safe.data = True
    test.psf = PSFMap.from_gauss(
        energy_axis_true,
        rad_axis=test.psf.psf_map.geom.axes["rad"],
        geom=test.psf.psf_map.geom.to_image(),
    )
    test.edisp = EDispKernelMap.from_gauss(
        energy_axis,
        energy_axis_true,
        sigma=0.1,
        bias=0,
        geom=test.edisp.edisp_map.geom.to_image(),
    )

    sigmas = np.arange(0.11, 0.6, 0.05) * u.deg
    for sigma in sigmas:
        ts_estimator = TSMapEstimator(
            SkyModel(
                spatial_model=GaussianSpatialModel(sigma=sigma),
                spectral_model=PowerLawSpectralModel(index=2),
            ),
            selection_optional=[],
            energy_edges=[0.8, 22] * u.TeV,
            n_jobs=1,
            kernel_width=10 * u.deg,
        )

        result = ts_estimator.run(test)

        ts_estimator2 = TSMapEstimator(
            SkyModel(
                spatial_model=GaussianSpatialModel(sigma=sigma),
                spectral_model=PowerLawSpectralModel(index=2),
            ),
            selection_optional=[],
            energy_edges=[0.8, 22] * u.TeV,
            n_jobs=1,
            kernel_width=None,
        )

        result2 = ts_estimator2.run(test)

        assert_allclose(
            result2["sqrt_ts"].data[0, 12, 16],
            result["sqrt_ts"].data[0, 12, 16],
            rtol=5e-2,
        )


@requires_data()
def test_excess_map_compatibility():
    dataset = MapDataset.read(
        "$GAMMAPY_DATA/cta-1dc-gc/cta-1dc-gc.fits.gz", name="cta_dataset"
    )

    dataset = dataset.downsample(factor=2)
    dataset.psf = None

    ndeg = "0.1 deg"

    est = ExcessMapEstimator(correlation_radius=ndeg)

    model = SkyModel(
        spectral_model=PowerLawSpectralModel(),
        spatial_model=DiskSpatialModel(r_0=ndeg),
    )

    ts_est_sum = TSMapEstimator(kernel_model=model, sum_over_energy_groups=True)

    ts_est = TSMapEstimator(kernel_model=model, sum_over_energy_groups=False)

    result = est.run(dataset=dataset)

    result_ts = ts_est.run(dataset)

    result_ts_sum = ts_est_sum.run(dataset)

    mask = np.isfinite(result["flux"].data) & np.isfinite(result_ts_sum["flux"].data)
    assert_allclose(
        pearsonr(result["flux"].data[mask], result_ts_sum["flux"].data[mask]).statistic,
        0.96,
        rtol=1e-2,
    )
    assert_allclose(
        np.median(result["flux"].data[mask] / result_ts_sum["flux"].data[mask]),
        0.97,
        rtol=1e-2,
    )

    mask = np.isfinite(result["flux"].data) & np.isfinite(result_ts["flux"].data)
    assert_allclose(
        pearsonr(result["flux"].data[mask], result_ts["flux"].data[mask]).statistic,
        0.85,
        rtol=1e-2,
    )
