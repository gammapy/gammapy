# Licensed under a 3-clause BSD style license - see LICENSE.rst
from collections import namedtuple
import numpy as np
import astropy.units as u
from astropy.coordinates import CIRS, AltAz, Angle, SkyCoord, angular_separation
from astropy.table import Table
from astropy.units import Quantity, Unit
from gammapy.utils.fits import earth_location_from_dict
from gammapy.utils.scripts import make_path
from gammapy.utils.testing import Checker
from gammapy.utils.time import time_ref_from_dict

import warnings

__all__ = ["ObservationTable"]

# Earth rotation period with respect to the celestial intermediate origin
SIDEREAL_DAY = 86164.0989 * u.s


def _check_columns(table, names, mode):
    """Raise a clear error if columns needed for a sky selection are missing."""
    missing = [name for name in names if name not in table.colnames]
    if missing:
        raise ValueError(
            f"Cannot select {mode} observations around a sky position: the "
            f"observation table has no column {missing}. Required columns for "
            f"the {mode} mode: {names}."
        )


def _drift_metadata(table):
    """Time reference and site of the observation table, with clear errors."""
    try:
        location = earth_location_from_dict(table.meta)
        time_ref = time_ref_from_dict(table.meta)
    except KeyError as error:
        raise ValueError(
            "Cannot select DRIFT observations around a sky position: the "
            f"observation table header has no {error} keyword. Required keywords: "
            "the site (GEOLON, GEOLAT, ALTITUDE) and the time reference "
            "(MJDREFI, MJDREFF)."
        ) from None
    return location, time_ref


def _min_separation_pointing(table, center):
    """Separation between the center and the fixed sky pointing position."""
    _check_columns(table, ["RA_PNT", "DEC_PNT"], mode="POINTING")
    return table.pointing_radec.separation(center)


def _min_separation_drift(table, center):
    """Minimal separation between the center and a drift-scan pointing.

    The pointing is fixed in the horizontal frame: in the celestial frame of
    date (CIRS), it moves along a circle of constant declination, with a right
    ascension increasing with the Earth rotation between ``TSTART`` and
    ``TSTOP``. The minimal separation is computed on the arc of right ascension
    covered, whatever its length. Its accuracy, about 0.01 deg, is limited by the
    annual aberration and the nutation during the observation.
    """
    _check_columns(table, ["ALT_PNT", "AZ_PNT", "TSTART", "TSTOP"], mode="DRIFT")
    location, time_ref = _drift_metadata(table)

    time_start = time_ref + Quantity(table["TSTART"], "s")
    duration = Quantity(table["TSTOP"] - table["TSTART"], "s")

    frame = CIRS(obstime=time_start)
    pointing = SkyCoord(
        alt=Quantity(table["ALT_PNT"], "deg"),
        az=Quantity(table["AZ_PNT"], "deg"),
        frame=AltAz(obstime=time_start, location=location),
    ).transform_to(frame)
    center = center.transform_to(frame)

    sweep = (duration / SIDEREAL_DAY).to_value("") * 360
    # right ascension of the center, counted from the start of the arc
    delta = (center.ra - pointing.ra).wrap_at("360d").deg

    covered = (sweep >= 360) | (delta <= sweep)
    delta_ra = np.where(covered, 0, np.minimum(delta - sweep, 360 - delta))
    separation = angular_separation(
        0 * u.deg, pointing.dec, delta_ra * u.deg, center.dec
    )
    return Angle(separation).to("deg")


def _is_drift(table):
    """Mask of the drift-scan observations, from the OBS_MODE column."""
    if "OBS_MODE" not in table.colnames:
        return np.zeros(len(table), dtype=bool)
    return np.array(
        [str(mode).strip().upper() == "DRIFT" for mode in table["OBS_MODE"]]
    )


class ObservationTable(Table):
    """Observation table.

    Data format specification: :ref:`gadf:obs-index`.
    """

    def __init__(self, data=None, table=None, copy=False, meta=None, **kwargs):
        """Constructor for internal observation table.

        Parameters
        ----------
        table : `~astropy.table.Table`, optional
            Astropy table to initialize observation table.
        copy : bool, optional
            Copy the input column data and make a deep copy of the input meta.
            Default is False.
        meta : dict, optional
            Dictionary of metadata to update the ``table`` object.
        """
        if data is not None and isinstance(data, Table):
            warnings.warn(
                "The `data` argument is deprecated and will be removed in a future release. "
                "Please use the `table` argument instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if table is None:
                table = data

        input_data = table if table is not None else data
        if table is not None and not isinstance(table, Table):
            raise TypeError("The input `table` is not an `astropy.table.Table`.")

        if meta is None and hasattr(input_data, "meta"):
            meta = input_data.meta.copy()

        super().__init__(data=input_data, copy=copy, meta=meta, **kwargs)

        if table is not None:
            self._validate_columns()

    def _validate_columns(self):
        """Check that the table contains the OBS_ID column."""
        required_columns = ["OBS_ID"]
        for column in required_columns:
            if column not in self.colnames:
                raise ValueError(f"Missing mandatory column: {column}.")

    @classmethod
    def read(cls, filename, **kwargs):
        """Read an observation table from file.

        Parameters
        ----------
        filename : `pathlib.Path` or str
            Filename.
        **kwargs : dict, optional
            Keyword arguments passed to `~astropy.table.Table.read`.
        """
        return super().read(make_path(filename), **kwargs)

    @property
    def pointing_radec(self):
        """Pointing positions in ICRS as a `~astropy.coordinates.SkyCoord` object."""
        return SkyCoord(self["RA_PNT"], self["DEC_PNT"], unit="deg", frame="icrs")

    @property
    def pointing_galactic(self):
        """Pointing positions in Galactic coordinates as a `~astropy.coordinates.SkyCoord` object."""
        return SkyCoord(
            self["GLON_PNT"], self["GLAT_PNT"], unit="deg", frame="galactic"
        )

    @property
    def time_ref(self):
        """Time reference as a `~astropy.time.Time` object."""
        return time_ref_from_dict(self.meta)

    @property
    def time_start(self):
        """Observation start time as a `~astropy.time.Time` object."""
        return self.time_ref + Quantity(self["TSTART"], "second")

    @property
    def time_stop(self):
        """Observation stop time as a `~astropy.time.Time` object."""
        return self.time_ref + Quantity(self["TSTOP"], "second")

    def select_obs_id(self, obs_id):
        """Get `~gammapy.data.ObservationTable` containing only ``obs_id``.

        Raises KeyError if observation is not available.

        Parameters
        ----------
        obs_id : int or list of int
            Observation ids.
        """
        try:
            self.indices["OBS_ID"]
        except IndexError:
            self.add_index("OBS_ID")

        try:
            return self.__class__(self.loc.with_index("OBS_ID")[obs_id])
        except AttributeError:
            return self.__class__(self.loc["OBS_ID", obs_id])

    def summary(self):
        """Summary information string."""
        obs_name = self.meta.get(
            "OBSERVATORY_NAME", "N/A"
        )  # This is not GADF compliant
        if "N/A" in obs_name:
            obs_name = self.meta.get(
                "OBSERVATORY_NAME", self.meta.get("OBSERVER", "N/A")
            )

        return (
            f"Observation table:\n"
            f"Observatory name: {obs_name!r}\n"
            f"Number of observations: {len(self)}\n"
        )

    def select_range(self, selection_variable, value_range, inverted=False):
        """Make an observation table, applying some selection.

        Generic function to apply a 1D box selection (min, max) to a
        table on any variable that is in the observation table and can
        be cast into a `~astropy.units.Quantity` object.

        If the range length is 0 (min = max), the selection is applied
        to the exact value indicated by the min value. This is useful
        for selection of exact values, for instance in discrete
        variables like the number of telescopes.

        If the inverted flag is activated, the selection is applied to
        keep all elements outside the selected range.

        Parameters
        ----------
        selection_variable : str
            Name of variable to apply a cut (it should exist on the table).
        value_range : `~astropy.units.Quantity`-like
            Allowed range of values (min, max). The type should be
            consistent with the selection_variable.
        inverted : bool, optional
            Invert selection: keep all entries outside the (min, max) range.
            Default is False.

        Returns
        -------
        obs_table : `~gammapy.data.ObservationTable`
            Observation table after selection.
        """
        value_range = Quantity(value_range)

        # read values into a quantity in case units have to be taken into account
        value = Quantity(self[selection_variable])

        mask = (value_range[0] <= value) & (value < value_range[1])

        if np.allclose(value_range[0].value, value_range[1].value):
            mask = value_range[0] == value

        if inverted:
            mask = np.invert(mask)

        return self[mask]

    def select_time_range(self, time_range, partial_overlap=False, inverted=False):
        """Make an observation table, applying a time selection.

        Apply a 1D box selection (min, max) to a
        table on any time variable that is in the observation table.
        It supports absolute times in `~astropy.time.Time` format.

        If the inverted flag is activated, the selection is applied to
        keep all elements outside the selected range.

        Parameters
        ----------
        time_range : `~astropy.time.Time`
            Allowed time range (min, max).
        partial_overlap : bool, optional
            Include partially overlapping observations. Default is False.
        inverted : bool, optional
            Invert selection: keep all entries outside the (min, max) range.
            Default is False.

        Returns
        -------
        obs_table : `~gammapy.data.ObservationTable`
            Observation table after selection.
        """
        tstart = self.time_start
        tstop = self.time_stop

        if not partial_overlap:
            mask1 = time_range[0] <= tstart
            mask2 = time_range[1] >= tstop
        else:
            mask1 = time_range[0] <= tstop
            mask2 = time_range[1] >= tstart

        mask = mask1 & mask2

        if inverted:
            mask = np.invert(mask)

        return self[mask]

    def select_sky_circle(self, center, radius, inverted=False):
        """Make an observation table, applying a cone selection.

        An observation is kept if the separation between the cone center and
        the observation pointing direction is smaller than ``radius``:

        - for observations pointing at a fixed sky position (default), the
          separation with the pointing position ``RA_PNT``, ``DEC_PNT``;
        - for drift-scan observations (``OBS_MODE`` equal to ``DRIFT``), e.g. with
          HAWC, SWGO or KM3NeT, the pointing is fixed in the horizontal frame
          (``ALT_PNT``, ``AZ_PNT``) and sweeps the sky with the Earth rotation.
          The minimal separation reached between ``TSTART`` and ``TSTOP`` is
          used, whatever the duration of the observation. It needs the site
          (``GEOLON``, ``GEOLAT``, ``ALTITUDE``) and the time reference in the
          table header. The good time intervals are not known from the table:
          an observation is kept if the center was within the cone at any time
          between ``TSTART`` and ``TSTOP``.

        The value of ``radius`` depends on the instrument and on the analysis,
        and is set by the user, the field of view being energy-dependent:

        - point-like source: the radius of the useful field of view, e.g. about
          2.5 deg for an IACT, a maximal zenith angle of about 45 deg for HAWC
          or SWGO with a pointing at zenith, or 90 deg for KM3NeT up-going events
          with a pointing at nadir;
        - extended source, to keep the observations covering at least a part of
          it: the radius of the field of view plus the radius of the source
          (see the ``border`` option of
          `~gammapy.data.ObservationTable.select_observations`);
        - extended source, to keep the observations covering it entirely at some
          time: the radius of the field of view minus the radius of the source.

        If the inverted flag is activated, the selection is applied to
        keep all elements outside the selected range.

        Parameters
        ----------
        center : `~astropy.coordinates.SkyCoord`
            Cone center coordinate.
        radius : `~astropy.coordinates.Angle`
            Cone opening angle: the maximal separation allowed between the center
            and the observation pointing direction, with the same meaning for all
            observing modes.
        inverted : bool, optional
            Invert selection: keep all entries outside the cone. Default is False.

        Returns
        -------
        obs_table : `~gammapy.data.ObservationTable`
            Observation table after selection.
        """
        drift = _is_drift(self)
        separation = Angle(np.zeros(len(self)), "deg")

        if np.any(~drift):
            separation[~drift] = _min_separation_pointing(self[~drift], center)
        if np.any(drift):
            separation[drift] = _min_separation_drift(self[drift], center)

        mask = separation < Angle(radius)
        if inverted:
            mask = np.invert(mask)
        return self[mask]

    def select_observations(self, selections=None):
        """Select subset of observations from a list of selection criteria.

        Returns a new observation table representing the subset.

        There are 3 main kinds of selection criteria, according to the
        value of the **type** keyword in the **selection** dictionary:

        - circular region

        - time intervals (min, max)

        - intervals (min, max) on any other parameter present in the
          observation table, that can be cast into an
          `~astropy.units.Quantity` object

        Allowed selection criteria are interpreted using the following
        keywords in the **selection** dictionary under the **type** key.

        - ``sky_circle`` is a circular region centered in the coordinate
          marked by the **lon** and **lat** keywords, and radius **radius**

        - ``time_box`` is a 1D selection criterion acting on the observation
          start time (**TSTART**); the interval is set via the
          **time_range** keyword; uses
          `~gammapy.data.ObservationTable.select_time_range`

        - ``par_box`` is a 1D selection criterion acting on any
          parameter defined in the observation table that can be casted
          into an `~astropy.units.Quantity` object; the parameter name
          and interval can be specified using the keywords **variable** and
          **value_range** respectively; min = max selects exact
          values of the parameter; uses
          `~gammapy.data.ObservationTable.select_range`

        In all cases, the selection can be inverted by activating the
        **inverted** flag, in which case, the selection is applied to keep all
        elements outside the selected range.

        A few examples of selection criteria are given below.

        Parameters
        ----------
        selections : list of dict, optional
            Dictionary of selection criteria. Default is None.

        Returns
        -------
        obs_table : `~gammapy.data.ObservationTable`
            Observation table after selection.

        Examples
        --------
        >>> from gammapy.data import ObservationTable
        >>> obs_table = ObservationTable.read(
        ...     "$GAMMAPY_DATA/hess-dl3-dr1/obs-index.fits.gz"
        ... )
        >>> from astropy.coordinates import Angle
        >>> selection = dict(
        ...     type="sky_circle",
        ...     frame="galactic",
        ...     lon=Angle(0, "deg"),
        ...     lat=Angle(0, "deg"),
        ...     radius=Angle(5, "deg"),
        ...     border=Angle(2, "deg"),
        ... )
        >>> selected_obs_table = obs_table.select_observations(selection)

        >>> from astropy.time import Time
        >>> time_range = Time(["2012-01-01T01:00:00", "2012-01-01T02:00:00"])
        >>> selection = dict(type="time_box", time_range=time_range)
        >>> selected_obs_table = obs_table.select_observations(selection)

        >>> value_range = Angle([60.0, 70.0], "deg")
        >>> selection = dict(
        ...     type="par_box", variable="ALT_PNT", value_range=value_range
        ... )
        >>> selected_obs_table = obs_table.select_observations(selection)

        >>> selection = dict(type="par_box", variable="OBS_ID", value_range=[2, 5])
        >>> selected_obs_table = obs_table.select_observations(selection)

        >>> selection = dict(type="par_box", variable="N_TELS", value_range=[4, 4])
        >>> selected_obs_table = obs_table.select_observations(selection)
        """
        if isinstance(selections, dict):
            selections = [selections]

        obs_table = self
        for selection in selections:
            obs_table = obs_table._apply_simple_selection(selection)

        return obs_table

    def _apply_simple_selection(self, selection):
        """Select subset of observations from a single selection criterion."""
        selection = selection.copy()
        type = selection.pop("type")
        if type == "sky_circle":
            lon = Angle(selection.pop("lon"), "deg")
            lat = Angle(selection.pop("lat"), "deg")
            radius = Angle(selection.pop("radius"), "deg")
            radius += Angle(selection.pop("border", 0), "deg")
            center = SkyCoord(lon, lat, frame=selection.pop("frame"))
            return self.select_sky_circle(center, radius, **selection)
        elif type == "time_box":
            time_range = selection.pop("time_range")
            return self.select_time_range(time_range, **selection)
        elif type == "par_box":
            variable = selection.pop("variable")
            return self.select_range(variable, **selection)
        else:
            raise ValueError(f"Invalid selection type: {type}")


class ObservationTableChecker(Checker):
    """Event list checker.

    Data format specification: ref:`gadf:iact-events`.

    Parameters
    ----------
    obs_table : `~gammapy.data.ObservationTable`
        Observation table.
    """

    CHECKS = {
        "meta": "check_meta",
        "columns": "check_columns",
        # "times": "check_times",
        # "coordinates_galactic": "check_coordinates_galactic",
        # "coordinates_altaz": "check_coordinates_altaz",
    }

    # accuracy = {"angle": Angle("1 arcsec"), "time": Quantity(1, "microsecond")}

    # https://gamma-astro-data-formats.readthedocs.io/en/latest/events/events.html#mandatory-header-keywords
    meta_required = [
        "HDUCLASS",
        "HDUDOC",
        "HDUVERS",
        "HDUCLAS1",
        "HDUCLAS2",
        # https://gamma-astro-data-formats.readthedocs.io/en/latest/general/time.html#time-formats
        "MJDREFI",
        "MJDREFF",
        "TIMEUNIT",
        "TIMESYS",
        "TIMEREF",
        # https://gamma-astro-data-formats.readthedocs.io/en/latest/general/coordinates.html#coords-location
        "GEOLON",
        "GEOLAT",
        "ALTITUDE",
    ]

    _col = namedtuple("col", ["name", "unit"])
    columns_required = [
        _col(name="OBS_ID", unit=""),
        _col(name="RA_PNT", unit="deg"),
        _col(name="DEC_PNT", unit="deg"),
        _col(name="TSTART", unit="s"),
        _col(name="TSTOP", unit="s"),
    ]

    def __init__(self, obs_table):
        self.obs_table = obs_table

    @staticmethod
    def _record(level="info", msg=None):
        return {"level": level, "hdu": "obs-index", "msg": msg}

    def check_meta(self):
        m = self.obs_table.meta

        meta_missing = sorted(set(self.meta_required) - set(m))
        if meta_missing:
            yield self._record(
                level="error", msg=f"Missing meta keys: {meta_missing!r}"
            )

        if m.get("HDUCLAS1", "") != "INDEX":
            yield self._record(level="error", msg="HDUCLAS1 must be INDEX")
        if m.get("HDUCLAS2", "") != "OBS":
            yield self._record(level="error", msg="HDUCLAS2 must be OBS")

    def check_columns(self):
        t = self.obs_table

        if len(t) == 0:
            yield self._record(level="error", msg="Observation table has zero rows")

        for name, unit in self.columns_required:
            if name not in t.colnames:
                yield self._record(level="error", msg=f"Missing table column: {name!r}")
            else:
                if Unit(unit) != (t[name].unit or ""):
                    yield self._record(
                        level="error", msg=f"Invalid unit for column: {name!r}"
                    )
