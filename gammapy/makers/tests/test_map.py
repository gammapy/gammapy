# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
import numpy as np
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.coordinates import SkyCoord, EarthLocation
from astropy.table import Table
from astropy.time import Time
from regions import CircleSkyRegion
from gammapy.data import (
    GTI,
    DataStore,
    EventList,
    FixedPointingInfo,
    HDUIndexTable,
    Observation,
    ObservationFilter,
    ObservationTable,
    observatory_locations,
)
from gammapy.datasets import MapDataset, MapDatasetMetaData
from gammapy.datasets.map import RAD_AXIS_DEFAULT
from gammapy.irf import (
    Background2D,
    Background3D,
    EDispKernelMap,
    EDispMap,
    PSFMap,
    EffectiveAreaTable2D,
)
from gammapy.makers import FoVBackgroundMaker, MapDatasetMaker, SafeMaskMaker
from gammapy.maps import HpxGeom, Map, MapAxis, WcsGeom
from gammapy.utils.testing import requires_data, requires_dependency
from gammapy.utils.scripts import make_path


@pytest.fixture(scope="session")
def observations():
    data_store = DataStore.from_dir("$GAMMAPY_DATA/cta-1dc/index/gps/")
    obs_id = [110380, 111140]
    return data_store.get_observations(obs_id)


@pytest.fixture(scope="session")
def bkg_3d():
    filename = (
        "$GAMMAPY_DATA/cta-1dc/caldb/data/cta/1dc/bcf/South_z20_50h/irf_file.fits"
    )
    return Background3D.read(filename, hdu="BACKGROUND")


@pytest.fixture(scope="session")
def aeff():
    filename = (
        "$GAMMAPY_DATA/cta-1dc/caldb/data/cta/1dc/bcf/South_z20_50h/irf_file.fits"
    )
    return EffectiveAreaTable2D.read(filename, hdu="EFFECTIVE AREA")


@pytest.fixture(scope="session")
def fixed_pointing_info():
    filename = "$GAMMAPY_DATA/cta-1dc/data/baseline/gps/gps_baseline_110380.fits"
    return FixedPointingInfo.read(filename)


@pytest.fixture(scope="session")
def fixed_pointing_info_aligned():
    # Create Fixed Pointing Info aligned between sky and horizon coordinates
    # (removes rotation in FoV and results in predictable solid angles)
    fixed_icrs = SkyCoord(0 * u.deg, 0 * u.deg, frame="icrs")

    return FixedPointingInfo(fixed_icrs=fixed_icrs)


@pytest.fixture(scope="session")
def bkg_2d():
    offset_axis = MapAxis.from_bounds(0, 4, nbin=10, name="offset", unit="deg")
    energy_axis = MapAxis.from_energy_bounds("0.1 TeV", "10 TeV", nbin=20)
    bkg_2d = Background2D(axes=[energy_axis, offset_axis], unit="s-1 TeV-1 sr-1")
    coords = bkg_2d.axes.get_coord()
    value = np.exp(-0.5 * (coords["offset"] / (2 * u.deg)) ** 2)
    bkg_2d.data = (value * (coords["energy"] / (1 * u.TeV)) ** -2).to_value("")
    return bkg_2d


def fake_bkg_3d_custom(symmetry="constant", fov_align="RADEC"):
    if symmetry == "constant":
        data = np.ones((2, 3, 3))
        sky_edges = [-3, -1, 1, 3] * u.deg
    elif symmetry == "symmetric":
        data = np.ones((2, 3, 3))
        data[:, 1, 1] *= 2
        sky_edges = [-3, -1, 1, 3] * u.deg
    elif symmetry == "hirez_symmetric":
        data = np.ones((3, 3))
        data[1, 1] *= 2
        data = (  # Upscale 3x3 to 9x9 by simply repeating
            data.repeat(3, axis=0).repeat(3, axis=1)[np.newaxis, ...].repeat(2, axis=0)
        )
        sky_edges = np.linspace(-3, 3, 10) * u.deg
    elif symmetry == "asymmetric":
        data = np.indices((3, 3))[1] + 1
        data = np.stack(2 * [data])
        sky_edges = [-3, -1, 1, 3] * u.deg
    else:
        raise ValueError(f"Unknown value for symmetry: {symmetry}")

    energy_axis = MapAxis.from_energy_edges([0.1, 10, 1000] * u.TeV)
    fov_lon_axis = MapAxis.from_edges(sky_edges, name="fov_lon")
    fov_lat_axis = MapAxis.from_edges(sky_edges, name="fov_lat")
    return Background3D(
        axes=[energy_axis, fov_lon_axis, fov_lat_axis],
        data=data,
        unit=u.Unit("s-1 MeV-1 sr-1"),
        interp_kwargs=dict(bounds_error=False, fill_value=None, values_scale="log"),
        fov_alignment=fov_align,
        # allow extrapolation for symmetry tests
    )


def geom(
    ebounds,
    binsz=0.5,
    skydir=None,
    map_type=None,
):
    if not map_type:
        skydir = SkyCoord(0, -1, unit="deg", frame="galactic")
        energy_axis = MapAxis.from_edges(
            ebounds, name="energy", unit="TeV", interp="log"
        )
        return WcsGeom.create(
            skydir=skydir,
            binsz=binsz,
            width=(10, 5),
            frame="galactic",
            axes=[energy_axis],
        )
    elif map_type == "wcs-true":
        axis = MapAxis.from_edges(ebounds, name="energy_true", unit="TeV", interp="log")
        return WcsGeom.create(npix=(4, 3), binsz=2, axes=[axis], skydir=skydir)
    elif map_type == "wcs-reco":
        axis = MapAxis.from_edges(ebounds, name="energy", unit="TeV", interp="log")
        return WcsGeom.create(npix=(4, 3), binsz=2, axes=[axis], skydir=skydir)
    elif map_type == "hpx":
        axis = MapAxis.from_edges(ebounds, name="energy_true", unit="TeV", interp="log")
        return HpxGeom(256, axes=[axis])
    else:
        raise ValueError


@pytest.fixture(scope="session")
def geom_config_hpx():
    energy_axis = MapAxis.from_energy_bounds("0.5 TeV", "30 TeV", nbin=3)

    energy_axis_true = MapAxis.from_energy_bounds(
        "0.3 TeV", "30 TeV", nbin=3, per_decade=True, name="energy_true"
    )

    geom_hpx = HpxGeom.create(
        binsz=0.1, frame="galactic", axes=[energy_axis], region="DISK(0, 0, 5.)"
    )
    return {"geom": geom_hpx, "energy_axis_true": energy_axis_true}


@requires_data()
@pytest.mark.parametrize(
    "pars",
    [
        {
            # Default, same e_true and reco
            "geom": geom(ebounds=[0.1, 1, 10]),
            "e_true": None,
            "counts": 34366,
            "exposure": 9.995376e08,
            "exposure_image": 3.99815e11,
            "background": 27989.05,
            "binsz_irf": 0.5,
            "migra": None,
        },
        {
            # Test single energy bin
            "geom": geom(ebounds=[0.1, 10]),
            "e_true": None,
            "counts": 34366,
            "exposure": 5.843302e08,
            "exposure_image": 1.16866e11,
            "background": 30424.451,
            "binsz_irf": 0.5,
            "migra": None,
        },
        {
            # Test single energy bin with exclusion mask
            "geom": geom(ebounds=[0.1, 10]),
            "e_true": None,
            "exclusion_mask": Map.from_geom(geom(ebounds=[0.1, 10])),
            "counts": 34366,
            "exposure": 5.843302e08,
            "exposure_image": 1.16866e11,
            "background": 30424.451,
            "binsz_irf": 0.5,
            "migra": None,
        },
        {
            # Test for different e_true and e_reco bins
            "geom": geom(ebounds=[0.1, 1, 10]),
            "e_true": MapAxis.from_edges(
                [0.1, 0.5, 2.5, 10.0], name="energy_true", unit="TeV", interp="log"
            ),
            "counts": 34366,
            "exposure": 9.951827e08,
            "exposure_image": 5.971096e11,
            "background": 28760.283,
            "background_oversampling": 2,
            "binsz_irf": 0.5,
            "migra": None,
        },
        {
            # Test for different e_true and e_reco and spatial bins
            "geom": geom(ebounds=[0.1, 1, 10]),
            "e_true": MapAxis.from_edges(
                [0.1, 0.5, 2.5, 10.0], name="energy_true", unit="TeV", interp="log"
            ),
            "counts": 34366,
            "exposure": 9.951827e08,
            "exposure_image": 5.971096e11,
            "background": 28760.283,
            "background_oversampling": 2,
            "binsz_irf": 1.0,
            "migra": None,
        },
        {
            # Test for different e_true and e_reco and use edispmap
            "geom": geom(ebounds=[0.1, 1, 10]),
            "e_true": MapAxis.from_edges(
                [0.1, 0.5, 2.5, 10.0], name="energy_true", unit="TeV", interp="log"
            ),
            "counts": 34366,
            "exposure": 9.951827e08,
            "exposure_image": 5.971096e11,
            "background": 28760.283,
            "background_oversampling": 2,
            "binsz_irf": 0.5,
            "migra": MapAxis.from_edges(
                np.linspace(0.0, 3.0, 100), name="migra", unit=""
            ),
        },
    ],
)
def test_map_maker(pars, observations):
    stacked = MapDataset.create(
        geom=pars["geom"],
        energy_axis_true=pars["e_true"],
        binsz_irf=pars["binsz_irf"],
        migra_axis=pars["migra"],
    )

    maker = MapDatasetMaker(background_oversampling=pars.get("background_oversampling"))
    safe_mask_maker = SafeMaskMaker(methods=["offset-max"], offset_max="2 deg")

    for obs in observations:
        cutout = stacked.cutout(position=obs.get_pointing_icrs(obs.tmid), width="4 deg")
        dataset = maker.run(cutout, obs)
        dataset = safe_mask_maker.run(dataset, obs)
        stacked.stack(dataset)

    counts = stacked.counts
    assert counts.unit == ""
    assert_allclose(counts.data.sum(), pars["counts"], rtol=1e-5)

    exposure = stacked.exposure
    assert exposure.unit == "m2 s"
    assert_allclose(exposure.data.mean(), pars["exposure"], rtol=3e-3)

    background = stacked.npred_background()
    assert background.unit == ""
    assert_allclose(background.data.sum(), pars["background"], rtol=1e-4)

    image_dataset = stacked.to_image()

    counts = image_dataset.counts
    assert counts.unit == ""
    assert_allclose(counts.data.sum(), pars["counts"], rtol=1e-4)

    exposure = image_dataset.exposure
    assert exposure.unit == "m2 s"
    assert_allclose(exposure.data.sum(), pars["exposure_image"], rtol=1e-3)

    background = image_dataset.npred_background()
    assert background.unit == ""
    assert_allclose(background.data.sum(), pars["background"], rtol=1e-4)


@requires_data()
def test_map_maker_obs(observations):
    # Test for different spatial geoms and etrue, ereco bins

    geom_reco = geom(ebounds=[0.1, 1, 10])
    e_true = MapAxis.from_edges(
        [0.1, 0.5, 2.5, 10.0], name="energy_true", unit="TeV", interp="log"
    )

    reference = MapDataset.create(
        geom=geom_reco, energy_axis_true=e_true, binsz_irf=1.0
    )

    maker_obs = MapDatasetMaker()

    map_dataset = maker_obs.run(reference, observations[0])
    assert map_dataset.counts.geom == geom_reco
    assert map_dataset.npred_background().geom == geom_reco
    assert isinstance(map_dataset.edisp, EDispKernelMap)
    assert map_dataset.edisp.edisp_map.data.shape == (3, 2, 5, 10)
    assert map_dataset.edisp.exposure_map.data.shape == (3, 1, 5, 10)
    assert map_dataset.psf.psf_map.data.shape == (3, 66, 5, 10)
    assert map_dataset.psf.exposure_map.data.shape == (3, 1, 5, 10)
    assert_allclose(map_dataset.gti.time_delta, 1800.0 * u.s)


@requires_data()
def test_map_maker_obs_with_migra(observations):
    # Test for different spatial geoms and etrue, ereco bins
    migra = MapAxis.from_edges(np.linspace(0, 2.0, 50), unit="", name="migra")
    geom_reco = geom(ebounds=[0.1, 1, 10])
    e_true = MapAxis.from_edges(
        [0.1, 0.5, 2.5, 10.0], name="energy_true", unit="TeV", interp="log"
    )

    reference = MapDataset.create(
        geom=geom_reco, energy_axis_true=e_true, migra_axis=migra, binsz_irf=1.0
    )

    maker_obs = MapDatasetMaker()

    map_dataset = maker_obs.run(reference, observations[0])
    assert map_dataset.counts.geom == geom_reco
    assert isinstance(map_dataset.edisp, EDispMap)
    assert map_dataset.edisp.edisp_map.data.shape == (3, 49, 5, 10)
    assert map_dataset.edisp.exposure_map.data.shape == (3, 1, 5, 10)


@requires_data()
def test_make_meta_table(observations):
    maker_obs = MapDatasetMaker()
    map_dataset_meta_table = maker_obs.make_meta_table(observation=observations[0])

    assert_allclose(map_dataset_meta_table["RA_PNT"], 267.68121338)
    assert_allclose(map_dataset_meta_table["DEC_PNT"], -29.6075)
    assert_allclose(map_dataset_meta_table["OBS_ID"], 110380)
    assert map_dataset_meta_table["OBS_MODE"] == "POINTING"

    meta = maker_obs._make_metadata(map_dataset_meta_table)
    assert meta.obs_info[0].observation_mode == "POINTING"
    assert meta.obs_info[0].telescope == "CTA"
    assert meta.obs_info[0].obs_id == 110380
    assert_allclose(meta.pointing[0].radec_mean.dec.value, -29.6075)


@requires_data()
def test_make_map_no_count(observations):
    dataset = MapDataset.create(geom((0.1, 1, 10)))
    maker_obs = MapDatasetMaker(selection=["exposure"])
    map_dataset = maker_obs.run(dataset, observation=observations[0])

    assert map_dataset.counts is not None
    assert_allclose(map_dataset.counts.data, 0)
    assert map_dataset.counts.geom == dataset.counts.geom


@requires_data()
@requires_dependency("healpy")
def test_map_dataset_maker_hpx(geom_config_hpx, observations):
    reference = MapDataset.create(**geom_config_hpx, binsz_irf=5 * u.deg)

    maker = MapDatasetMaker()
    safe_mask_maker = SafeMaskMaker(
        offset_max="2.5 deg", methods=["aeff-default", "offset-max"]
    )

    dataset = maker.run(reference, observation=observations[0])
    dataset = safe_mask_maker.run(dataset, observation=observations[0]).to_masked()

    assert_allclose(dataset.counts.data.sum(), 4264)
    assert_allclose(dataset.background.data.sum(), 2964.5369, rtol=1e-5)
    assert_allclose(dataset.exposure.data[4, 1000], 5.987e09, rtol=1e-4)

    coords = SkyCoord([0, 3], [0, 0], frame="galactic", unit="deg")
    coords = {"skycoord": coords, "energy": 1 * u.TeV}
    assert_allclose(dataset.mask_safe.get_by_coord(coords), [True, False])

    kernel = dataset.edisp.get_edisp_kernel()

    assert_allclose(kernel.data.sum(axis=1)[3], 1, rtol=0.01)


def test_interpolate_map_dataset():
    energy = MapAxis.from_energy_bounds("1 TeV", "300 TeV", nbin=5, name="energy")
    energy_true = MapAxis.from_nodes(
        np.logspace(-1, 3, 20), name="energy_true", interp="log", unit="TeV"
    )

    # make dummy map IRFs
    geom_allsky = WcsGeom.create(
        npix=(5, 3), proj="CAR", binsz=60, axes=[energy], skydir=(0, 0)
    )
    geom_allsky_true = geom_allsky.drop("energy").to_cube([energy_true])

    # background
    geom_background = WcsGeom.create(
        skydir=(0, 0), width=(5, 5), binsz=0.2 * u.deg, axes=[energy]
    )
    value = 30
    bkg_map = Map.from_geom(geom_background, unit="")
    bkg_map.data = value * np.ones(bkg_map.data.shape)

    # effective area - with a gradient that also depends on energy
    aeff_map = Map.from_geom(geom_allsky_true, unit="cm2 s")
    ra_arr = np.arange(aeff_map.data.shape[1])
    dec_arr = np.arange(aeff_map.data.shape[2])
    for i in np.arange(aeff_map.data.shape[0]):
        aeff_map.data[i, :, :] = (
            (i + 1) * 10 * np.meshgrid(dec_arr, ra_arr)[0]
            + 10 * np.meshgrid(dec_arr, ra_arr)[1]
            + 10
        )
    aeff_map.meta["TELESCOP"] = "HAWC"

    # psf map
    width = 0.2 * u.deg
    rad_axis = MapAxis.from_nodes(np.linspace(0, 2, 50), name="rad", unit="deg")
    psf_map = PSFMap.from_gauss(energy_true, rad_axis, width)

    # edispmap
    edispmap = EDispKernelMap.from_gauss(
        energy, energy_true, sigma=0.1, bias=0.0, geom=geom_allsky
    )

    # events and gti
    nr_ev = 10
    ev_t = Table()
    gti_t = Table()

    ev_t["EVENT_ID"] = np.arange(nr_ev)
    ev_t["TIME"] = nr_ev * [Time("2011-01-01 00:00:00", scale="utc", format="iso")]
    ev_t["RA"] = np.linspace(-1, 1, nr_ev) * u.deg
    ev_t["DEC"] = np.linspace(-1, 1, nr_ev) * u.deg
    ev_t["ENERGY"] = np.logspace(0, 2, nr_ev) * u.TeV

    gti_t["START"] = [Time("2010-12-31 00:00:00", scale="utc", format="iso")]
    gti_t["STOP"] = [Time("2011-01-02 00:00:00", scale="utc", format="iso")]

    events = EventList(ev_t)
    gti = GTI(gti_t)

    # define observation
    obs = Observation(
        obs_id=0,
        gti=gti,
        aeff=aeff_map,
        edisp=edispmap,
        psf=psf_map,
        bkg=bkg_map,
        events=events,
        obs_filter=None,
        pointing=FixedPointingInfo(fixed_icrs=SkyCoord(0 * u.deg, 0 * u.deg)),
    )

    # define analysis geometry
    geom_target = WcsGeom.create(
        skydir=(0, 0), width=(5, 5), binsz=0.1 * u.deg, axes=[energy]
    )

    maker = MapDatasetMaker(
        selection=["exposure", "counts", "background", "edisp", "psf"]
    )
    dataset = MapDataset.create(
        geom=geom_target, energy_axis_true=energy_true, rad_axis=rad_axis, name="test"
    )
    dataset = maker.run(dataset, obs)
    assert dataset.psf.exposure_map
    assert_allclose(dataset.psf.exposure_map.data, 1.0)
    assert dataset.edisp.exposure_map
    assert_allclose(dataset.edisp.exposure_map.data, 0.0)

    # test counts
    assert dataset.counts.data.sum() == nr_ev

    # test background
    assert np.floor(np.sum(dataset.npred_background().data)) == np.sum(bkg_map.data)
    coords_bg = {"skycoord": SkyCoord("0 deg", "0 deg"), "energy": energy.center[0]}
    assert_allclose(
        dataset.npred_background().get_by_coord(coords_bg)[0], 7.5, atol=1e-4
    )

    # test effective area
    coords_aeff = {
        "skycoord": SkyCoord("0 deg", "0 deg"),
        "energy_true": energy_true.center[0],
    }
    assert_allclose(
        aeff_map.get_by_coord(coords_aeff)[0],
        dataset.exposure.interp_by_coord(coords_aeff)[0],
        atol=1e-3,
    )

    # test edispmap
    pdfmatrix_preinterp = edispmap.get_edisp_kernel(
        position=SkyCoord("0 deg", "0 deg")
    ).pdf_matrix
    pdfmatrix_postinterp = dataset.edisp.get_edisp_kernel(
        position=SkyCoord("0 deg", "0 deg")
    ).pdf_matrix
    assert_allclose(pdfmatrix_preinterp, pdfmatrix_postinterp, atol=1e-7)

    # test psfmap
    geom_psf = geom_target.drop("energy").to_cube([energy_true])
    psfkernel_preinterp = psf_map.get_psf_kernel(
        position=SkyCoord("0 deg", "0 deg"), geom=geom_psf, max_radius=2 * u.deg
    ).data
    psfkernel_postinterp = dataset.psf.get_psf_kernel(
        position=SkyCoord("0 deg", "0 deg"), geom=geom_psf, max_radius=2 * u.deg
    ).data
    assert_allclose(psfkernel_preinterp, psfkernel_postinterp, atol=1e-4)

    # test running maker with dataset
    maker = MapDatasetMaker(selection=["exposure", "edisp", "psf"])
    dataset = maker.run(dataset, dataset)


@requires_data()
def test_minimal_datastore():
    """Check that a standard analysis runs on a minimal datastore."""

    energy_axis = MapAxis.from_energy_bounds(
        1, 10, nbin=3, per_decade=False, unit="TeV", name="energy"
    )
    geom = WcsGeom.create(
        skydir=(83.633, 22.014),
        binsz=0.5,
        width=(2, 2),
        frame="icrs",
        proj="CAR",
        axes=[energy_axis],
    )

    data_store = DataStore.from_dir("$GAMMAPY_DATA/tests/minimal_datastore")

    observations = data_store.get_observations()
    maker = MapDatasetMaker()
    offset_max = 2.3 * u.deg
    maker_safe_mask = SafeMaskMaker(methods=["offset-max"], offset_max=offset_max)
    circle = CircleSkyRegion(
        center=SkyCoord("83.63 deg", "22.14 deg"), radius=0.2 * u.deg
    )
    exclusion_mask = ~geom.region_mask(regions=[circle])
    maker_fov = FoVBackgroundMaker(method="fit", exclusion_mask=exclusion_mask)

    stacked = MapDataset.create(geom=geom, name="crab-stacked")
    for obs in observations:
        dataset = maker.run(stacked, obs)
        dataset = maker_safe_mask.run(dataset, obs)
        dataset = maker_fov.run(dataset)
        stacked.stack(dataset)

    assert_allclose(stacked.exposure.data.sum(), 6.01909e10)
    assert_allclose(stacked.counts.data.sum(), 1446)
    assert_allclose(stacked.background.data.sum(), 1445.9841)
    assert stacked.meta.creation.creator.split()[0] == "Gammapy"


@requires_data()
def test_dataset_hawc():
    # create the energy reco axis
    energy_axis = MapAxis.from_edges(
        [1.00, 1.78, 3.16, 5.62, 10.0, 17.8, 31.6, 56.2, 100, 177, 316] * u.TeV,
        name="energy",
        interp="log",
    )

    # and energy true axis
    energy_axis_true = MapAxis.from_energy_bounds(
        1e-3, 1e4, nbin=140, unit="TeV", name="energy_true"
    )

    # create a geometry around the Crab location
    geom = WcsGeom.create(
        skydir=SkyCoord(ra=83.63, dec=22.01, unit="deg", frame="icrs"),
        width=3 * u.deg,
        axes=[energy_axis],
        binsz=0.1,
    )

    maker = MapDatasetMaker(
        selection=["counts", "background", "exposure", "edisp", "psf"]
    )
    safemask_maker = SafeMaskMaker(methods=["aeff-max"], aeff_percent=10)

    results = {}
    results["GP"] = [6.53623241669e16, 58, 0.72202391]
    results["NN"] = [6.57154247837e16, 62, 0.76743538]

    for which in ["GP", "NN"]:
        # paths and file names
        data_path = "$GAMMAPY_DATA/hawc/crab_events_pass4/"
        hdu_filename = "hdu-index-table-" + which + "-Crab.fits.gz"
        obs_filename = "obs-index-table-" + which + "-Crab.fits.gz"

        # We want the last event lass for speed
        obs_table = ObservationTable.read(data_path + obs_filename)
        hdu_table = HDUIndexTable.read(data_path + hdu_filename, hdu=9)
        data_store = DataStore(hdu_table=hdu_table, obs_table=obs_table)

        observations = data_store.get_observations()

        # create empty dataset that will contain the data
        geom_exposure = geom.to_image().to_cube([energy_axis_true])
        geom_psf = geom.to_image().to_cube([RAD_AXIS_DEFAULT, energy_axis])
        geom_edisp = geom.to_cube([energy_axis_true])

        dataset_empty = MapDataset.from_geoms(
            geom=geom,
            name="nHit-9",
            geom_exposure=geom_exposure,
            geom_psf=geom_psf,
            geom_edisp=geom_edisp,
        )

        # run the maker
        dataset = maker.run(dataset_empty, observations[0])
        dataset.exposure.meta["livetime"] = "1 s"
        dataset = safemask_maker.run(dataset)

        assert_allclose(dataset.exposure.data.sum(), results[which][0])
        assert_allclose(dataset.counts.data.sum(), results[which][1])
        assert_allclose(dataset.background.data.sum(), results[which][2])


@requires_data()
def test_run_background_2d(observations):
    filename = "$GAMMAPY_DATA/tests/irf/bkg_2d_full_example.fits"
    bkg = Background2D.read(filename)
    # TODO: better example file for 2d bkg
    bkg.axes[0]._unit = "TeV"
    bkg.axes[1]._unit = "deg"
    bkg._unit = "s-1 TeV-1 sr-1"

    obs = observations[0]

    obs.bkg = bkg

    geom_reco = geom(ebounds=[0.1, 1, 10])
    e_true = MapAxis.from_edges(
        [0.1, 0.5, 2.5, 10.0], name="energy_true", unit="TeV", interp="log"
    )

    reference = MapDataset.create(
        geom=geom_reco, energy_axis_true=e_true, binsz_irf=1.0
    )
    maker_obs = MapDatasetMaker(selection=["background"], background_pad_offset=True)

    map_dataset = maker_obs.run(reference, obs)
    assert_allclose(map_dataset.background.data.sum(), 17636.60091226549)


@requires_data()
def test_make_background_2d(bkg_2d, fixed_pointing_info):
    axis = MapAxis.from_edges([0.1, 1, 10], name="energy", unit="TeV", interp="log")

    skydir = fixed_pointing_info.fixed_icrs
    geom = WcsGeom.create(
        npix=(3, 3), binsz=4.0, axes=[axis], skydir=skydir.galactic, frame="galactic"
    )

    test_obs = Observation.create(
        pointing=fixed_pointing_info,
        location=EarthLocation(lon=0, lat=0),
        tstart=Time("2020-01-01T20:00:00"),
        livetime=42 * u.second,
        irfs={"bkg": bkg_2d},
    )

    bkg = MapDatasetMaker.make_background(
        geom=geom,
        observation=test_obs,
        fov_rotation_step=1.0 * u.deg,
        pad_offset=False,
    )

    assert_allclose(bkg.data[:, 1, 1], [1.869025, 0.186903], rtol=1e-5)


@requires_data()
@pytest.mark.parametrize(
    "pars",
    [
        {
            "map_type": "wcs-reco",
            "ebounds": [0.1, 1, 10],
            "shape": (2, 3, 4),
            "sum": 1051.960299,
        },
        {
            "map_type": "wcs-reco",
            "ebounds": [0.1, 10],
            "shape": (1, 3, 4),
            "sum": 1051.960299,
        },
        # TODO: make this work for HPX
        # 'HpxGeom' object has no attribute 'separation'
        # {
        #     'geom': geom(map_type='hpx', ebounds=[0.1, 1, 10]),
        #     'shape': '???',
        #     'sum': '???',
        # },
    ],
)
def test_make_background_3d(bkg_3d, pars, fixed_pointing_info):
    test_obs = Observation.create(
        pointing=fixed_pointing_info,
        location=EarthLocation(lon=0, lat=0),
        tstart=Time("2020-01-01T20:00:00"),
        livetime=42 * u.second,
        irfs={"bkg": bkg_3d},
    )
    m = MapDatasetMaker.make_background(
        geom=geom(
            map_type=pars["map_type"],
            ebounds=pars["ebounds"],
            skydir=fixed_pointing_info.fixed_icrs,
        ),
        observation=test_obs,
        fov_rotation_step=1.0 * u.deg,
        oversampling=10,
    )

    assert m.data.shape == pars["shape"]
    assert m.unit == ""
    assert_allclose(m.data.sum(), pars["sum"], rtol=1e-5)


def make_background_irf_with_symmetry(fpi, symmetry="constant"):
    axis = MapAxis.from_edges([0.1, 1, 10], name="energy", unit="TeV", interp="log")
    test_obs = Observation.create(
        pointing=fpi,
        location=EarthLocation(lon=0, lat=0),
        tstart=Time("2020-01-01T20:00:00"),
        livetime=42 * u.second,
        irfs={"bkg": fake_bkg_3d_custom(symmetry)},
    )

    return MapDatasetMaker.make_background(
        geom=WcsGeom.create(npix=(3, 3), binsz=4, axes=[axis], skydir=fpi.fixed_icrs),
        observation=test_obs,
        fov_rotation_step=1.0 * u.deg,
    )


@requires_data()
def test_make_background_irf_constant(fixed_pointing_info_aligned):
    m = make_background_irf_with_symmetry(
        fpi=fixed_pointing_info_aligned, symmetry="constant"
    )
    for d in m.data:
        assert_allclose(d[1, :], d[1, 0])  # Constant along lon
        assert_allclose(d[0, 1], d[2, 1])  # Symmetric along lat
        with pytest.raises(AssertionError):
            # Not constant along lat due to changes in
            # solid angle (great circle)
            assert_allclose(d[:, 1], d[0, 1])


@requires_data()
def test_make_background_irf_sym(fixed_pointing_info_aligned):
    m = make_background_irf_with_symmetry(
        fpi=fixed_pointing_info_aligned, symmetry="symmetric"
    )
    for d in m.data:
        assert_allclose(d[1, 0], d[1, 2], rtol=1e-4)  # Symmetric along lon
        assert_allclose(d[0, 1], d[2, 1], rtol=1e-4)  # Symmetric along lat


@requires_data()
def test_make_background_irf_asym(fixed_pointing_info_aligned):
    m = make_background_irf_with_symmetry(
        fpi=fixed_pointing_info_aligned, symmetry="asymmetric"
    )
    for d in m.data:
        # TODO:
        #  Dimensions of skymap data are [energy, lat, lon] (and is
        #  represented as [lon, lat, energy] in the api, but the bkg irf
        #  dimensions are currently [energy, lon, lat] - Will be changed in
        #  the future (perhaps when IRFs use the skymaps class)
        assert_allclose(d[1, 0], d[1, 2], rtol=1e-4)  # Symmetric along lon
        assert_allclose(d[0, 1] * 9, d[2, 1], rtol=1e-4)  # Asymmetric along lat
        with pytest.raises(AssertionError):
            assert_allclose(d[0, 1], d[2, 1], rtol=1e-4)  # Symmetric along lat


@requires_data()
def test_make_background_irf_altaz_align(fixed_pointing_info):
    axis = MapAxis.from_edges([0.1, 1, 10], name="energy", unit="TeV", interp="log")

    obstime = Time("2020-01-01T20:00:00")
    test_geom = WcsGeom.create(
        npix=(10, 10),
        binsz=0.1,
        axes=[axis],
        skydir=fixed_pointing_info.fixed_icrs,
    )

    obs = Observation.create(
        pointing=fixed_pointing_info,
        location=observatory_locations["ctao_south"],
        tstart=obstime,
        livetime=42000 * u.second,
        irfs={"bkg": fake_bkg_3d_custom("asymmetric", "ALTAZ")},
    )
    map_long_altaz = MapDatasetMaker.make_background(
        geom=test_geom,
        observation=obs,
        fov_rotation_step=20.0 * u.deg,
    )
    obs = Observation.create(
        pointing=fixed_pointing_info,
        location=observatory_locations["ctao_south"],
        tstart=obstime + 20979 * u.second,
        livetime=42 * u.second,
        irfs={"bkg": fake_bkg_3d_custom("asymmetric", "ALTAZ")},
    )
    map_short_altaz = MapDatasetMaker.make_background(
        geom=test_geom,
        observation=obs,
        fov_rotation_step=20.0 * u.deg,
    )
    obs = Observation.create(
        pointing=fixed_pointing_info,
        location=observatory_locations["ctao_south"],
        tstart=obstime,
        livetime=42000 * u.second,
        irfs={"bkg": fake_bkg_3d_custom("asymmetric", "RADEC")},
    )
    map_long_radec = MapDatasetMaker.make_background(
        geom=test_geom,
        observation=obs,
        fov_rotation_step=20.0 * u.deg,
    )
    obs = Observation.create(
        pointing=fixed_pointing_info,
        location=observatory_locations["ctao_south"],
        tstart=obstime - 21 * u.second,
        livetime=42 * u.second,
        irfs={"bkg": fake_bkg_3d_custom("asymmetric", "ALTAZ")},
    )
    map_short_altaz_norotation = MapDatasetMaker.make_background(
        geom=test_geom,
        observation=obs,
        fov_rotation_step=360.0 * u.deg,
    )
    obs = Observation.create(
        pointing=fixed_pointing_info,
        location=observatory_locations["ctao_south"],
        tstart=obstime - 2100 * u.second,
        livetime=4200 * u.second,
        irfs={"bkg": fake_bkg_3d_custom("asymmetric", "ALTAZ")},
    )
    map_altaz_long_norotation = MapDatasetMaker.make_background(
        geom=test_geom,
        observation=obs,
        fov_rotation_step=360.0 * u.deg,
    )
    # Check that background normalisations are consistent
    assert_allclose(np.sum(map_long_altaz.data), np.sum(map_long_radec.data), rtol=1e-2)
    assert np.isclose(
        np.sum(map_long_altaz.data), 1000 * np.sum(map_short_altaz.data), rtol=1e-2
    )
    # Check that results differ when considering short and long observations with
    # AltAz aligned IRFs
    assert_allclose(
        map_long_altaz.data[0, 0, :4], [252123, 250654, 249086, 247564.0], rtol=1e-2
    )
    assert_allclose(
        map_short_altaz.data[0, 0, :4],
        [260.9476, 258.2620, 255.6040, 252.973375],
        rtol=1e-5,
    )

    # Check that results differ when considering RaDec or AltAz aligned IRFs
    assert_allclose(
        map_long_radec.data[0, 0, :4], [197029, 197029, 197029, 197029.0], rtol=1e-5
    )

    # Check that results are independent of the observation duration with AltAz
    # aligned IRFs when the FoV rotation is ignored
    assert_allclose(
        map_altaz_long_norotation.data,
        map_short_altaz_norotation.data * 100,
        rtol=1e-2,
    )


@requires_data()
@pytest.mark.parametrize(
    "pars",
    [
        {
            "geom": geom(ebounds=[0.1, 1, 10], map_type="wcs-true"),
            "shape": (2, 3, 4),
            "sum": 8.103974e08,
        },
        {
            "geom": geom(ebounds=[0.1, 10], map_type="wcs-true"),
            "shape": (1, 3, 4),
            "sum": 2.387916e08,
        },
        # TODO: make this work for HPX
        # 'HpxGeom' object has no attribute 'separation'
        # {
        #     'geom': geom(map_type='hpx', ebounds=[0.1, 1, 10]),
        #     'shape': '???',
        #     'sum': '???',
        # },
    ],
)
def test_make_exposure(aeff, pars):
    test_obs = Observation.create(
        pointing=FixedPointingInfo(fixed_icrs=SkyCoord(2, 1, unit="deg")),
        location=EarthLocation(lon=0, lat=0),
        livetime=42 * u.second,
        irfs={"aeff": aeff},
    )
    m = MapDatasetMaker.make_exposure(geom=pars["geom"], observation=test_obs)
    assert m.data.shape == pars["shape"]
    assert m.unit == "m2 s"
    assert_allclose(m.data.sum(), pars["sum"], rtol=1e-5)


@requires_data()
def test_meta_data_creation(observations):
    reference = MapDataset.create(geom=geom(ebounds=[0.1, 1, 10]))
    maker = MapDatasetMaker()
    dataset0 = maker.run(reference, observations[0])
    dataset1 = maker.run(reference, observations[1])

    assert dataset0.meta.obs_info[0].obs_id == 110380
    assert dataset1.meta.obs_info[0].obs_id == 111140

    # test stacking
    dataset0.stack(dataset1)
    stacked_meta = MapDatasetMetaData._from_meta_table(dataset0.meta_table)
    assert stacked_meta.obs_info[0].obs_id == 110380
    assert stacked_meta.obs_info[1].obs_id == 111140


@requires_data()
def test_map_dataset_maker_swgo():
    times = Time([59249.83472222222, 62802.21805555555], format="mjd", scale="tt")
    tref = Time(51544.00074287037, format="mjd", scale="tt")

    gti = GTI.from_time_intervals([times], reference_time=tref)

    path = make_path("$GAMMAPY_DATA/tests/format/swgo/")

    datastore = DataStore.from_dir(path, "hdu-index.fits.gz", "obs-index.fits.gz")

    observation_groups = datastore.get_observation_groups("EVENT_TYPE")

    observation_groups_redu = datastore.get_observations(obs_id=[3, 2])
    assert observation_groups_redu.ids == ["3", "2"]
    observation_groups_redu = datastore.get_observation_groups(
        "EVENT_TYPE", obs_id=[3, 2]
    )

    event_type = datastore.obs_table["EVENT_TYPE"][3]
    assert observation_groups_redu["EVENT_TYPE_" + event_type].ids[0] == "3"

    event_type = datastore.obs_table["EVENT_TYPE"][2]
    assert observation_groups_redu["EVENT_TYPE_" + event_type].ids[0] == "2"

    selection_mask = np.array([1, 0, 1, 0, 1, 1], dtype=bool)
    observation_groups_redu = datastore.get_observation_groups(
        "EVENT_TYPE", obs_id=[2, 3], selection=selection_mask
    )
    assert observation_groups_redu["EVENT_TYPE_" + event_type].ids[0] == "2"
    assert len(observation_groups_redu) == 1

    event_type = datastore.obs_table["EVENT_TYPE"][0]
    selection_mask = datastore.obs_table["EVENT_TYPE"] == event_type
    observations_redu = datastore.get_observations(
        obs_id=datastore.obs_ids, selection=selection_mask
    )

    assert observations_redu.ids == observation_groups["EVENT_TYPE_" + event_type].ids

    obs = observations_redu[0]
    obs.gti = gti

    with pytest.raises(ValueError):
        obs.gti = gti

    energy_axis = MapAxis.from_energy_bounds(
        0.3 * u.TeV, 300 * u.TeV, 10, per_decade=True
    )
    energy_true_axis = MapAxis.from_energy_bounds(
        0.1 * u.TeV, 1000 * u.TeV, 10, per_decade=True, name="energy_true"
    )

    geom = obs.aeff.geom.to_image().to_cube([energy_axis])

    rad_axis = obs.psf.psf_map.geom.axes["rad"]
    geom_psf = obs.psf.psf_map.geom.to_image().to_cube([rad_axis, energy_true_axis])
    geom_edisp = obs.edisp.edisp_map.geom.to_image().to_cube(
        [energy_axis, energy_true_axis]
    )
    geom_exposure = geom.to_image().to_cube([energy_true_axis])

    dataset_empty = MapDataset.from_geoms(
        geom,
        geom_exposure=geom_exposure,
        geom_psf=geom_psf,
        geom_edisp=geom_edisp,
    )

    maker = MapDatasetMaker(selection=["background", "exposure", "edisp", "psf"])
    dataset = maker.run(dataset_empty, obs)

    assert dataset.exposure.data.shape == (40, 180, 1)
    assert dataset.psf.psf_map.data.shape == (40, 500, 180, 1)
    assert dataset.edisp.edisp_map.data.shape == (40, 30, 180, 1)
    assert dataset.background.data.shape == (30, 180, 1)


@requires_data()
def test_map_maker_phase_filter():
    # A PHASE event filter keeps a fraction of the observation time: the IRF
    # background must follow the same fraction as the exposure
    data_store = DataStore.from_dir("$GAMMAPY_DATA/cta-1dc/index/gps")
    energy_axis = MapAxis.from_energy_bounds(0.5, 50, 3, unit="TeV")
    energy_true_axis = MapAxis.from_energy_bounds(
        0.3, 80, 5, unit="TeV", name="energy_true"
    )
    phase_filter = {
        "type": "custom",
        "opts": dict(parameter="PHASE", values=(0.2, 0.8)),
    }
    maker = MapDatasetMaker(selection=["counts", "exposure", "background"])

    datasets = []
    for event_filters in [[], [phase_filter]]:
        obs = data_store.obs(111630)
        obs.obs_filter = ObservationFilter(event_filters=event_filters)
        geom = WcsGeom.create(
            skydir=obs.get_pointing_icrs(obs.tmid),
            width=2 * u.deg,
            binsz=0.1,
            axes=[energy_axis],
        )
        empty = MapDataset.create(geom, energy_axis_true=energy_true_axis)
        datasets.append(maker.run(empty, obs))

    full, phased = datasets
    assert_allclose(phased.exposure.data, 0.6 * full.exposure.data, rtol=1e-6)
    assert_allclose(phased.background.data, 0.6 * full.background.data, rtol=1e-6)
    assert phased.counts.data.sum() < full.counts.data.sum()


@requires_data()
def test_dataset_hawc_phase_filter():
    # With map IRFs (HAWC), the exposure and the background must follow the
    # fraction of time kept by a PHASE event filter
    energy_axis = MapAxis.from_edges(
        [1.00, 1.78, 3.16, 5.62, 10.0, 17.8, 31.6, 56.2, 100, 177, 316] * u.TeV,
        name="energy",
        interp="log",
    )
    energy_axis_true = MapAxis.from_energy_bounds(
        1e-3, 1e4, nbin=140, unit="TeV", name="energy_true"
    )
    geom = WcsGeom.create(
        skydir=SkyCoord(ra=83.63, dec=22.01, unit="deg", frame="icrs"),
        width=3 * u.deg,
        axes=[energy_axis],
        binsz=0.1,
    )
    empty = MapDataset.from_geoms(
        geom, geom_exposure=geom.to_image().to_cube([energy_axis_true])
    )
    maker = MapDatasetMaker(selection=["counts", "exposure", "background"])
    phase_filter = {
        "type": "custom",
        "opts": dict(parameter="PHASE", values=(0.2, 0.8)),
    }

    data_path = "$GAMMAPY_DATA/hawc/crab_events_pass4/"
    obs_table = ObservationTable.read(data_path + "obs-index-table-GP-Crab.fits.gz")
    hdu_table = HDUIndexTable.read(data_path + "hdu-index-table-GP-Crab.fits.gz", hdu=9)
    data_store = DataStore(hdu_table=hdu_table, obs_table=obs_table)

    datasets = []
    for event_filters in [[], [phase_filter]]:
        obs = data_store.get_observations()[0]
        events = obs.events
        rng = np.random.default_rng(0)
        events.table["PHASE"] = rng.uniform(0, 1, len(events.table))
        obs._events = events
        obs.obs_filter = ObservationFilter(event_filters=event_filters)
        datasets.append(maker.run(empty, obs))

    full, phased = datasets
    assert_allclose(phased.exposure.data, 0.6 * full.exposure.data, rtol=1e-6)
    assert_allclose(phased.background.data, 0.6 * full.background.data, rtol=1e-6)
    assert phased.counts.data.sum() < full.counts.data.sum()
