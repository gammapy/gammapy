# Licensed under a 3-clause BSD style license - see LICENSE.rst
import logging
import os
from pathlib import Path
import pytest
import numpy as np
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.io import fits
from gammapy.data import DataStore
from gammapy.data.data_store import DataStoreMaker
from gammapy.irf import (
    Background3D,
    EffectiveAreaTable2D,
    EnergyDependentMultiGaussPSF,
    EnergyDispersion2D,
)
from gammapy.utils.scripts import make_path
from gammapy.utils.testing import requires_data, assert_quantity_allclose


@pytest.fixture()
def data_store():
    return DataStore.from_dir("$GAMMAPY_DATA/hess-dl3-dr1/")


@requires_data()
def test_data_store_hd_hap(data_store):
    """Test HESS HAP-HD data access."""
    obs = data_store.obs(obs_id=23523)

    assert obs.events.__class__.__name__ == "EventList"
    assert obs.gti.__class__.__name__ == "GTI"
    assert obs.aeff.__class__.__name__ == "EffectiveAreaTable2D"
    assert obs.edisp.__class__.__name__ == "EnergyDispersion2D"
    assert obs.psf.__class__.__name__ == "PSF3D"


@requires_data()
def test_data_store_apply_gti_filter(data_store):
    obs = data_store.obs(obs_id=23523)
    assert not obs.apply_gti_filter
    assert len(obs.events.table) == 7613

    obs = data_store.obs(obs_id=23523, apply_gti_filter=True)
    assert obs.apply_gti_filter
    assert len(obs.events.table) == 7612

    observations = data_store.get_observations([23523, 23526], apply_gti_filter=True)
    assert all(obs.apply_gti_filter for obs in observations)
    assert [len(obs.events.table) for obs in observations] == [7612, 7578]

    groups = data_store.get_observation_groups(
        "OBJECT", obs_id=[23523, 23526], apply_gti_filter=True
    )
    assert all(obs.apply_gti_filter for obs in groups["OBJECT_Crab Nebula"])


@requires_data()
def test_data_store_from_dir():
    """Test the `from_dir` method."""
    data_store_rel_path = DataStore.from_dir(
        "$GAMMAPY_DATA/hess-dl3-dr1/", "hdu-index.fits.gz", "obs-index.fits.gz"
    )

    data_store_abs_path = DataStore.from_dir(
        "$GAMMAPY_DATA/hess-dl3-dr1/",
        "$GAMMAPY_DATA/hess-dl3-dr1/hdu-index.fits.gz",
        "$GAMMAPY_DATA/hess-dl3-dr1/obs-index.fits.gz",
    )

    assert "Data store" in data_store_rel_path.info(show=False)
    assert "Data store" in data_store_abs_path.info(show=False)


@requires_data()
def test_data_store_from_file(tmpdir):
    filename = "$GAMMAPY_DATA/hess-dl3-dr1/hdu-index.fits.gz"
    index_hdu = fits.open(make_path(filename))["HDU_INDEX"]

    filename = "$GAMMAPY_DATA/hess-dl3-dr1/obs-index.fits.gz"
    obs_hdu = fits.open(make_path(filename))["OBS_INDEX"]

    hdulist = fits.HDUList()
    hdulist.append(index_hdu)
    hdulist.append(obs_hdu)

    filename = tmpdir / "test-index.fits"
    hdulist.writeto(str(filename))

    data_store = DataStore.from_file(filename)

    assert data_store.obs_table["OBS_ID"][0] == 20136


@requires_data()
def test_data_store_get_observations(data_store, caplog):
    """Test loading data and IRF files via the DataStore"""
    observations = data_store.get_observations([23523, 23592])
    assert observations[0].obs_id == 23523
    observations = data_store.get_observations()
    assert len(observations) == 105

    with pytest.raises(ValueError):
        data_store.get_observations([11111, 23592])

    with caplog.at_level(logging.WARNING):
        observations = data_store.get_observations([11111, 23523], skip_missing=True)
        assert observations[0].obs_id == 23523
        assert "Skipping missing obs_id: 11111" in [_.message for _ in caplog.records]
    with caplog.at_level(logging.INFO):
        observations = data_store.get_observations([11111, 23523], skip_missing=True)
        assert "Observations selected: 1 out of 2." in [
            _.message for _ in caplog.records
        ]


@requires_data()
def test_broken_links_data_store(data_store):
    # Test that data_store without complete IRFs are properly loaded
    hdu_table = data_store.hdu_table
    index = np.nonzero(hdu_table["OBS_ID"] == 23526)[0][0]
    hdu_table.remove_row(index)
    hdu_table._hdu_type_stripped = np.array([_.strip() for _ in hdu_table["HDU_TYPE"]])
    observations = data_store.get_observations(
        [23523, 23526], required_irf=["aeff", "edisp"]
    )
    assert len(observations) == 1

    with pytest.raises(ValueError):
        _ = data_store.get_observations([23523], required_irf=["xyz"])


@requires_data()
def test_data_store_copy_obs(tmp_path, data_store):
    data_store.copy_obs([23523, 23592], tmp_path, overwrite=True)

    substore = DataStore.from_dir(tmp_path)

    assert str(substore.hdu_table.base_dir) == str(tmp_path)
    assert len(substore.obs_table) == 2

    desired = data_store.obs(23523)
    actual = substore.obs(23523)

    assert str(actual.events.table) == str(desired.events.table)


@requires_data()
def test_data_store_copy_obs_subset(tmp_path, data_store):
    # Copy only certain HDU classes
    data_store.copy_obs([23523, 23592], tmp_path, hdu_class=["events"])

    substore = DataStore.from_dir(tmp_path)
    assert len(substore.hdu_table) == 2


@pytest.mark.xfail
@requires_data()
class TestDataStoreChecker:
    def setup_method(self):
        self.data_store = DataStore.from_dir("$GAMMAPY_DATA/cta-1dc/index/gps")

    def test_check_all(self):
        records = list(self.data_store.check())
        assert len(records) == 32


@pytest.fixture()
def data_store_dc1(monkeypatch):
    paths = [
        f"$GAMMAPY_DATA/cta-1dc/data/baseline/gps/gps_baseline_{obs_id:06d}.fits"
        for obs_id in [110380, 111140, 111630, 111159]
    ]
    caldb_path = Path(os.environ["GAMMAPY_DATA"]) / Path("cta-1dc/caldb")
    monkeypatch.setenv("CALDB", str(caldb_path))
    return DataStore.from_events_files(paths)


@requires_data()
def test_data_store_from_events(data_store_dc1):
    # data_store_dc1 fixture is needed to set CALDB
    # Test that `DataStore.from_events_files` works.
    # The real tests for `DataStoreMaker` are below.
    path = "$GAMMAPY_DATA/cta-1dc/data/baseline/gps/gps_baseline_110380.fits"
    data_store = DataStore.from_events_files([path])
    assert len(data_store.obs_table) == 1
    assert len(data_store.hdu_table) == 6
    assert data_store.obs_table.meta["MJDREFI"] == 51544

    path2 = "$GAMMAPY_DATA/hess-dl3-dr1/data/hess_dl3_dr1_obs_id_025511.fits.gz"
    with pytest.raises(RuntimeError):
        _ = DataStore.from_events_files([path, path2])


@requires_data()
def test_read_events_cta_1dc(data_store_dc1):
    path = make_path("$GAMMAPY_DATA/cta-1dc/data/baseline/gps/gps_baseline_110380.fits")
    info = DataStoreMaker.read_events_info(path)

    assert info["OBS_ID"] == 110380
    assert_quantity_allclose(info["TSTART"], 664502400.0 * u.s)
    assert_quantity_allclose(info["TSTOP"], 664504192.0 * u.s)
    assert_quantity_allclose(info["ONTIME"], 1800.0 * u.s)
    assert_quantity_allclose(info["LIVETIME"], 1764.0 * u.s)
    assert_allclose(info["DEADC"], 0.98000001907)
    assert info["TELESCOP"] == "CTA"
    assert_quantity_allclose(info["RA_PNT"], 267.68121338 * u.deg)
    assert_quantity_allclose(info["DEC_PNT"], -29.6075 * u.deg)
    assert info["DATE-OBS"] == "2021-01-21"
    assert info["TIME-OBS"] == "11:58:51"
    assert info["DATE-END"] == "2021-01-21"
    assert info["TIME-END"] == "12:28:51"
    assert info["N_TELS"] == 0
    assert info["OBJECT"] == "Galactic Plane Survey"
    assert info["EVENT_COUNT"] == 106217
    assert info["CALDB"] == "1dc"
    assert info["IRF"] == "South_z20_50h"


@requires_data()
def test_read_events_info_hess():
    path = make_path(
        "$GAMMAPY_DATA/hess-dl3-dr1/data/hess_dl3_dr1_obs_id_020136.fits.gz"
    )
    info = DataStoreMaker.read_events_info(path)

    assert info["DATE-OBS"] == "2004-03-26"
    assert info["TIME-OBS"] == "02:57:46.184"
    assert info["DATE-END"] == "2004-03-26"


@requires_data()
def test_data_store_maker_obs_table(data_store_dc1):
    table = data_store_dc1.obs_table
    assert table.__class__.__name__ == "ObservationTable"
    assert len(table) == 4
    assert len(table.colnames) == 27
    assert table["CALDB"][0] == "1dc"
    assert table["IRF"][0] == "South_z20_50h"

    path = Path(table["IRF_FILENAME"][0])
    # checking str(path) would convert to windows path conventions on windows
    assert "$CALDB/data/cta/1dc/bcf/South_z20_50h/irf_file.fits" in repr(path)


@requires_data()
def test_data_store_maker_hdu_table(data_store_dc1):
    table = data_store_dc1.hdu_table
    assert table.__class__.__name__ == "HDUIndexTable"
    assert len(table) == 24
    hdu_class = ["events", "gti", "aeff_2d", "edisp_2d", "psf_3gauss", "bkg_3d"]
    assert list(data_store_dc1.hdu_table["HDU_CLASS"]) == 4 * hdu_class

    path = Path(table["FILE_DIR"][2])
    # checking str(path) would convert to windows path conventions on windows
    assert "$CALDB/data/cta/1dc/bcf/South_z20_50h" in repr(path)


@requires_data()
def test_data_store_maker_observation(data_store_dc1):
    """Check that one observation can be accessed OK"""

    obs = data_store_dc1.obs(110380)
    assert obs.obs_id == 110380

    assert obs.events.time[0].iso == "2021-01-21 12:00:03.045"
    assert obs.gti.time_start[0].iso == "2021-01-21 12:00:00.000"

    assert isinstance(obs.aeff, EffectiveAreaTable2D)
    assert isinstance(obs.bkg, Background3D)
    assert isinstance(obs.edisp, EnergyDispersion2D)
    assert isinstance(obs.psf, EnergyDependentMultiGaussPSF)


@requires_data("gammapy-data")
def test_data_store_fixed_rad_max():
    data_store = DataStore.from_dir("$GAMMAPY_DATA/joint-crab/dl3/magic")
    observations = data_store.get_observations(
        [5029748], required_irf=["aeff", "edisp"]
    )

    assert len(observations) == 1
    obs = observations[0]

    assert obs.rad_max is not None
    assert obs.rad_max.quantity.shape == (1, 1)
    assert u.allclose(obs.rad_max.quantity, np.sqrt(0.02) * u.deg)

    # test it also works with edisp (removing aeff)
    obs = data_store.get_observations([5029748], required_irf=["aeff", "edisp"])[0]
    obs.aeff = None
    assert obs.rad_max is not None
    assert obs.rad_max.quantity.shape == (1, 1)
    assert u.allclose(obs.rad_max.quantity, 0.1414213 * u.deg)

    # removing the last irf means we have no rad_max info
    obs = data_store.get_observations([5029748], required_irf=["aeff", "edisp"])[0]
    obs.aeff = None
    obs.edisp = None
    assert obs.rad_max is None


@requires_data()
def test_data_store_header_info_in_meta(data_store):
    """Test information from the obs index header is propagated into meta"""
    obs = data_store.obs(obs_id=23523)

    assert obs.meta.obs_info is not None
    # TODO: restructure test once all elements are in place


@requires_data()
def test_data_store_bad_name():
    with pytest.raises(IOError):
        DataStore.from_dir("$GAMMAPY_DATA/hess-dl3-dr1/", "hdu-index.fits.gz", "bad")


@requires_data()
def test_data_store_doubled_id(caplog):
    """Test that doubled id in obs_id causes corresponding log.warning message"""

    # Using example provided in Issue #5943:
    datastore = DataStore.from_dir("$GAMMAPY_DATA/hess-dl3-dr1")
    datastore.get_observations(obs_id=[23523, 23523])
    assert "List of obs_id is not unique! Multiples are: [23523]" in [
        _.message for _ in caplog.records
    ]


@requires_data()
def test_data_store_from_dir_no_obs_index(caplog, tmpdir):
    """Test the `from_dir` method."""

    # Create small data_store and remove obs-index table
    DataStore.from_dir("$GAMMAPY_DATA/hess-dl3-dr1/").copy_obs([23523, 23592], tmpdir)
    os.remove(tmpdir / "obs-index.fits.gz")

    data_store = DataStore.from_dir(tmpdir)

    obs = data_store.obs(23523)
    observations = data_store.get_observations()

    assert data_store.obs_table is None
    assert "No observation index table." in data_store.info(show=False)

    assert_allclose(obs.meta.location.lon.deg, 16.500222)
    assert len(observations) == 2

    test_dir = tmpdir / "test"
    os.mkdir(test_dir)
    data_store.copy_obs([23523], test_dir)
    data_store_copy = DataStore.from_dir(test_dir)
    assert len(data_store_copy.obs_ids) == 1
    assert data_store_copy.obs_table is None


@requires_data()
def test_data_store_required_irf_pointlike_fixed_rad_max():
    """Check behavior of the "point-like" option for data_store"""
    store = DataStore.from_dir("$GAMMAPY_DATA/joint-crab/dl3/magic")
    obs = store.get_observations([5029748], required_irf="point-like")
    assert len(obs) == 1
    assert u.allclose(obs[0].rad_max.quantity, np.sqrt(0.02) * u.deg)

    obs = store.get_observations([5029748], required_irf=["aeff", "edisp"])
    assert len(obs) == 1
    assert u.allclose(obs[0].rad_max.quantity, np.sqrt(0.02) * u.deg)


@requires_data()
def test_data_store_required_irf_pointlike_variable_rad_max():
    """Check behavior of the "point-like" option for data_store"""
    store = DataStore.from_dir("$GAMMAPY_DATA/magic/rad_max/data/")
    obs = store.get_observations(
        [5029747, 5029748], required_irf=["aeff", "edisp", "rad_max"]
    )
    assert len(obs) == 2
    assert obs[0].rad_max is not None

    obs = store.get_observations([5029747, 5029748], required_irf="point-like")
    assert len(obs) == 2
    assert obs[0].rad_max.quantity is not None


@requires_data()
def test_data_store_no_events():
    """Check behavior of the "point-like" option for data_store"""

    data_path = "$GAMMAPY_DATA/hawc/crab_events_pass4/"
    hdu_filename = "hdu-index-table-GP-no-events.fits.gz"
    obs_filename = "obs-index-table-GP-no-events.fits.gz"
    data_store = DataStore.from_dir(
        data_path, hdu_table_filename=hdu_filename, obs_table_filename=obs_filename
    )

    observations = data_store.get_observations(
        required_irf=["aeff", "psf", "edisp"], require_events=False
    )
    assert len(observations) == 3
    for obs in observations:
        assert not obs.events
        assert not obs.gti
