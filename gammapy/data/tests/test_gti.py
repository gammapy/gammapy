# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.io import fits
from astropy.table import QTable, Table
from astropy.time import Time
from gammapy.data import GTI
from gammapy.utils.testing import assert_time_allclose, requires_data


def make_gti(mets, time_ref="2010-01-01"):
    """Create GTI from a dict of MET (assumed to be in seconds) and a reference time."""
    time_ref = Time(time_ref)
    times = {name: time_ref + met for name, met in mets.items()}
    table = Table(times)
    return GTI(table, reference_time=time_ref)


def test_gti_table_validation():
    start = Time([53090.123451203704], format="mjd", scale="tt")
    stop = Time([53090.14291879629], format="mjd", scale="tt")

    table = QTable([start, stop], names=["START", "STOP"])
    validated = GTI._validate_table(table)
    assert validated == table

    bad_table = QTable([start, stop], names=["bad", "STOP"])
    with pytest.raises(ValueError):
        GTI._validate_table(bad_table)

    with pytest.raises(TypeError):
        GTI._validate_table([start, stop])

    bad_table = QTable([[1], [2]], names=["START", "STOP"])
    with pytest.raises(TypeError):
        GTI._validate_table(bad_table)

    # a zero-length interval is accepted
    table = QTable([start, start], names=["START", "STOP"])
    assert GTI._validate_table(table) == table

    bad_table = QTable([stop, start], names=["START", "STOP"])
    with pytest.raises(ValueError, match="1 interval\\(s\\) with STOP < START"):
        GTI._validate_table(bad_table)


def test_simple_gti():
    time_ref = Time("2010-01-01")
    gti = make_gti({"START": [0, 2] * u.s, "STOP": [1, 3] * u.s}, time_ref=time_ref)

    assert_allclose(gti.time_start.mjd - time_ref.mjd, [0, 2.3148146e-5])
    assert_allclose(
        (gti.time_stop - time_ref).to_value("d"), [1.15740741e-05, 3.4722222e-05]
    )
    assert_allclose(gti.time_delta.to_value("s"), [1, 1])
    assert_allclose(gti.time_sum.to_value("s"), 2.0)


@requires_data()
def test_gti_hess():
    gti = GTI.read("$GAMMAPY_DATA/hess-dl3-dr1/data/hess_dl3_dr1_obs_id_020136.fits.gz")

    str_gti = str(gti)
    assert "Start: 101962602.0 s MET" in str_gti
    assert "Stop: 2004-03-26T03:25:48.184 (time standard: TT)" in str_gti
    assert "GTI" in str_gti

    assert len(gti.table) == 1

    assert gti.time_delta[0].unit == "s"
    assert_allclose(gti.time_delta[0].value, 1682)
    assert_allclose(gti.time_sum.value, 1682)

    expected = Time(53090.123451203704, format="mjd", scale="tt")
    assert_time_allclose(gti.time_start[0], expected)

    expected = Time(53090.14291879629, format="mjd", scale="tt")
    assert_time_allclose(gti.time_stop[0], expected)


@requires_data()
def test_gti_fermi():
    gti = GTI.read("$GAMMAPY_DATA/fermi-3fhl-gc/fermi-3fhl-gc-events.fits.gz")
    assert "GTI" in str(gti)
    assert len(gti.table) == 39042

    assert gti.time_delta[0].unit == "s"
    assert_allclose(gti.time_delta[0].value, 651.598893)
    assert_allclose(gti.time_sum.value, 1.831396e08)

    expected = Time(54682.65603794185, format="mjd", scale="tt")
    assert_time_allclose(gti.time_start[0], expected)

    expected = Time(54682.66357959571, format="mjd", scale="tt")
    assert_time_allclose(gti.time_stop[0], expected)


@requires_data()
@pytest.mark.parametrize(
    "time_interval, expected_length, expected_times",
    [
        (
            Time(
                ["2008-08-04T16:21:00", "2008-08-04T19:10:00"],
                format="isot",
                scale="tt",
            ),
            2,
            Time(
                ["2008-08-04T16:21:00", "2008-08-04T19:10:00"],
                format="isot",
                scale="tt",
            ),
        ),
        (
            Time([54682.68125, 54682.79861111], format="mjd", scale="tt"),
            2,
            Time([54682.68125, 54682.79861111], format="mjd", scale="tt"),
        ),
        (
            Time([10.0, 100000.0], format="mjd", scale="tt"),
            39042,
            Time([54682.65603794185, 57236.96833546296], format="mjd", scale="tt"),
        ),
        (Time([10.0, 20.0], format="mjd", scale="tt"), 0, None),
    ],
)
def test_select_time(time_interval, expected_length, expected_times):
    gti = GTI.read("$GAMMAPY_DATA/fermi-3fhl-gc/fermi-3fhl-gc-events.fits.gz")

    gti_selected = gti.select_time(time_interval)

    assert len(gti_selected.table) == expected_length

    if expected_length != 0:
        expected_times.format = "mjd"
        assert_time_allclose(gti_selected.time_start[0], expected_times[0], atol=1e-6)
        assert_time_allclose(gti_selected.time_stop[-1], expected_times[1], atol=1e-6)

    gti_selected_inverted = gti.select_time(time_interval, inverted=True)

    # the selection and its inverse split the total GTI duration
    # (time_sum is not defined for an empty GTI)
    time_sum_selected = gti_selected.time_sum if expected_length else 0 * u.s
    assert_allclose(
        (time_sum_selected + gti_selected_inverted.time_sum).to_value("s"),
        gti.time_sum.to_value("s"),
        rtol=1e-9,
    )


def test_select_time_inverted_crops_overlapping_gti():
    time_ref = Time("2010-01-01")
    gti = make_gti(
        {"START": [0, 200] * u.s, "STOP": [100, 300] * u.s}, time_ref=time_ref
    )

    gti_selected = gti.select_time(time_ref + [40, 60] * u.s, inverted=True)

    assert_allclose(gti_selected.met_start.to_value("s"), [0, 60, 200], atol=1e-6)
    assert_allclose(gti_selected.met_stop.to_value("s"), [40, 100, 300], atol=1e-6)


@pytest.mark.parametrize("inverted", [False, True])
def test_select_time_reference_time(inverted):
    time_ref = Time("2010-01-01")
    gti = make_gti(
        {"START": [0, 200] * u.s, "STOP": [100, 300] * u.s}, time_ref=time_ref
    )

    gti_selected = gti.select_time(time_ref + [50, 150] * u.s, inverted=inverted)

    assert_time_allclose(gti_selected.time_ref, time_ref)


def test_gti_delete_intervals():
    gti = GTI.create(
        Time(
            [
                "2020-01-01 01:00:00.000",
                "2020-01-01 02:00:00.000",
                "2020-01-01 03:00:00.000",
                "2020-01-01 05:00:00.000",
            ]
        ),
        Time(
            [
                "2020-01-01 01:45:00.000",
                "2020-01-01 02:45:00.000",
                "2020-01-01 03:45:00.000",
                "2020-01-01 05:45:00.000",
            ]
        ),
    )
    interval = Time(["2020-01-01 02:20:00.000", "2020-01-01 05:20:00.000"])
    interval2 = Time(["2020-01-01 05:30:00.000", "2020-01-01 08:20:00.000"])
    interval3 = Time(["2020-01-01 05:50:00.000", "2020-01-01 09:20:00.000"])

    gti_trim = gti.delete_interval(interval)

    assert len(gti_trim.table) == 3

    assert_time_allclose(
        gti_trim.table["START"],
        Time(
            [
                "2020-01-01 01:00:00.000",
                "2020-01-01 02:00:00.000",
                "2020-01-01 05:20:00.000",
            ]
        ),
    )
    assert_time_allclose(
        gti_trim.table["STOP"],
        Time(
            [
                "2020-01-01 01:45:00.000",
                "2020-01-01 02:20:00.000",
                "2020-01-01 05:45:00.000",
            ]
        ),
    )

    gti_trim2 = gti_trim.delete_interval(interval2)
    assert_time_allclose(
        gti_trim2.table["STOP"],
        Time(
            [
                "2020-01-01 01:45:00.000",
                "2020-01-01 02:20:00.000",
                "2020-01-01 05:30:00.000",
            ]
        ),
    )

    gti_trim3 = gti_trim2.delete_interval(interval3)
    assert_time_allclose(
        gti_trim3.table["STOP"],
        Time(
            [
                "2020-01-01 01:45:00.000",
                "2020-01-01 02:20:00.000",
                "2020-01-01 05:30:00.000",
            ]
        ),
    )


@pytest.mark.parametrize(
    "interval, expected_start, expected_stop",
    [
        # deleted interval within a GTI: the GTI is split in two
        ([40, 60], [0, 60, 200], [40, 100, 300]),
        # deleted interval overlapping the start of a GTI: the GTI is cropped
        ([150, 250], [0, 250], [100, 300]),
        # deleted interval containing a GTI: the GTI is removed
        ([150, 350], [0], [100]),
        # deleted interval in a gap: the GTIs are unchanged
        ([120, 180], [0, 200], [100, 300]),
    ],
)
def test_gti_delete_interval_cases(interval, expected_start, expected_stop):
    time_ref = Time("2010-01-01")
    gti = make_gti(
        {"START": [0, 200] * u.s, "STOP": [100, 300] * u.s}, time_ref=time_ref
    )

    gti_trim = gti.delete_interval(time_ref + interval * u.s)

    assert_allclose(gti_trim.met_start.to_value("s"), expected_start, atol=1e-6)
    assert_allclose(gti_trim.met_stop.to_value("s"), expected_stop, atol=1e-6)
    assert_time_allclose(gti_trim.time_ref, time_ref)

    # the input GTI is not modified
    assert_allclose(gti.met_start.to_value("s"), [0, 200], atol=1e-6)
    assert_allclose(gti.met_stop.to_value("s"), [100, 300], atol=1e-6)


def test_gti_stack():
    time_ref = Time("2010-01-01")
    gti1 = make_gti({"START": [0, 2] * u.s, "STOP": [1, 3] * u.s}, time_ref=time_ref)
    gt1_pre_stack = gti1.copy()
    gti2 = make_gti(
        {"START": [4] * u.s, "STOP": [5] * u.s}, time_ref=time_ref + 10 * u.s
    )

    gti1.stack(gti2)

    assert len(gti1.table) == 3
    assert_time_allclose(gt1_pre_stack.time_ref, gti1.time_ref)

    assert_allclose(gti1.met_start.value, [0, 2, 14])
    assert_allclose(gti1.met_stop.value, [1, 3, 15])


def test_gti_union():
    gti = make_gti({"START": [5, 6, 1, 2] * u.s, "STOP": [8, 7, 3, 4] * u.s})

    gti = gti.union()

    assert_allclose(gti.met_start.value, [1, 5])
    assert_allclose(gti.met_stop.value, [4, 8])


def test_gti_create():
    start = u.Quantity([1, 2], "min")
    stop = u.Quantity([1.5, 2.5], "min")
    time_ref = Time("2010-01-01 00:00:00.0")

    gti = GTI.create(start, stop, time_ref)

    assert len(gti.table) == 2
    assert_allclose(gti.time_ref.mjd, time_ref.tt.mjd)
    start_met = (gti.time_start - gti.time_ref).to_value("s")
    assert_allclose(start_met, start.to_value("s"))


def test_gti_write(tmp_path):
    time_ref = Time("2010-01-01", scale="tt")
    time_ref.format = "mjd"
    gti = make_gti({"START": [5, 6, 1, 2] * u.s, "STOP": [8, 7, 3, 4] * u.s}, time_ref)

    gti.write(tmp_path / "tmp.fits")
    new_gti = GTI.read(tmp_path / "tmp.fits")

    assert_time_allclose(new_gti.time_start, gti.time_start)
    assert_time_allclose(new_gti.time_stop, gti.time_stop)
    assert_time_allclose(new_gti.time_ref, gti.time_ref)


def test_gti_from_time():
    """Test astropy time is supported as input for GTI.create"""
    start = Time("2020-01-01T20:00:00")
    stop = Time("2020-01-01T20:15:00")
    ref = Time("2020-01-01T00:00:00")
    gti = GTI.create(start, stop, ref)

    assert_time_allclose(gti.table["START"], start)
    assert_time_allclose(gti.table["STOP"], stop)


def test_gti_creation_metadata():
    time_ref = Time("2010-01-01")
    gti = make_gti({"START": [0, 2] * u.s, "STOP": [1, 3] * u.s}, time_ref=time_ref)

    hdu = gti.to_table_hdu(format="gadf")
    assert "MJDREFI" in hdu.header


def test_gti_select_time_no_overlap():
    t_ref = Time("2020-01-01T00:00:00")
    gti = GTI.create(start=[0, 100] * u.s, stop=[50, 150] * u.s, reference_time=t_ref)

    selected = gti.select_time([t_ref + 1000 * u.s, t_ref + 2000 * u.s])

    assert len(selected.table) == 0
    assert isinstance(selected.time_start, Time)
    assert isinstance(selected.time_stop, Time)
    assert_allclose(selected.time_sum.to_value("s"), 0)
    assert len(selected.met_start) == 0
    assert "Number of GTIs: 0" in str(selected)


def test_gti_select_time_crop():
    t_ref = Time("2020-01-01T00:00:00")
    gti = GTI.create(start=[0, 100] * u.s, stop=[50, 150] * u.s, reference_time=t_ref)

    selected = gti.select_time([t_ref + 10 * u.s, t_ref + 120 * u.s])

    assert isinstance(selected.time_start, Time)
    assert_allclose(selected.met_start.to_value("s"), [10, 100])
    assert_allclose(selected.met_stop.to_value("s"), [50, 120])


def test_gti_from_time_intervals_empty():
    with pytest.raises(ValueError, match="time_intervals is empty"):
        GTI.from_time_intervals([])


def test_gti_read_empty_table(tmp_path, caplog):
    t_ref = Time("2020-01-01T00:00:00")
    gti = GTI.create(start=[] * u.s, stop=[] * u.s, reference_time=t_ref)
    gti.write(tmp_path / "gti.fits")

    with caplog.at_level("WARNING"):
        gti_read = GTI.read(tmp_path / "gti.fits")

    assert "has zero rows: the observation has no live time" in caplog.text
    assert len(gti_read.table) == 0
    assert_allclose(gti_read.time_sum.to_value("s"), 0)


def test_gti_read_missing_hdu(tmp_path):
    from gammapy.data.data_store import MissingRequiredHDU

    fits.HDUList([fits.PrimaryHDU()]).writeto(tmp_path / "no_gti.fits")

    with pytest.raises(MissingRequiredHDU, match="GTI HDU 'GTI' is required"):
        GTI.read(tmp_path / "no_gti.fits")


def test_gti_union_empty():
    t_ref = Time("2020-01-01T00:00:00")
    gti = GTI.create(start=[] * u.s, stop=[] * u.s, reference_time=t_ref)

    union = gti.union()

    assert len(union.table) == 0
    assert_allclose(union.time_sum.to_value("s"), 0)
    assert union.time_ref == t_ref


def test_gti_table_validation_empty_not_time():
    table = Table({"START": [], "STOP": []})
    with pytest.raises(TypeError, match="Column START is not a Time object"):
        GTI(table)
