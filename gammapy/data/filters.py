# Licensed under a 3-clause BSD style license - see LICENSE.rst
import copy
import html
import logging
import numpy as np

__all__ = ["ObservationFilter"]

log = logging.getLogger(__name__)


def _events_in_gti_mask(events, gti):
    """Mask of the events lying within the GTIs.

    Each GTI row is a time interval with an inclusive start and an exclusive stop,
    as for ``select_time``. The GTI rows may be unsorted or overlapping.

    Parameters
    ----------
    events : `~gammapy.data.EventListBase`
        Event list.
    gti : `~gammapy.data.GTI`
        Good time intervals.

    Returns
    -------
    mask : `~numpy.ndarray`
        Boolean mask, True for the events within the GTI.
    """
    time_ref = gti.time_ref
    time = (events.time - time_ref).to_value("s")
    start = gti.met_start.to_value("s")
    stop = gti.met_stop.to_value("s")

    mask = np.zeros(len(time), dtype=bool)
    if len(start) == 0:
        return mask

    # Sort the intervals by start time; for each event, the latest stop among the
    # intervals starting before it tells whether one of them contains the event
    order = np.argsort(start, kind="stable")
    start = start[order]
    stop_max = np.maximum.accumulate(stop[order])

    idx = np.searchsorted(start, time, side="right") - 1
    started = idx >= 0
    mask[started] = time[started] < stop_max[idx[started]]
    return mask


class ObservationFilter:
    """Holds and applies filters to observation data.

    Parameters
    ----------
    time_filter : `astropy.time.Time`, optional
        Start and stop time of the selected time interval. Currently, we only support
        a single time interval. Default is None.
    event_filters : list of dict, optional
        An event filter dictionary needs two keys:

        - **type** : str, one of the keys in `~gammapy.data.ObservationFilter.EVENT_FILTER_TYPES`
        - **opts** : dict, it is passed on to the method of the `~gammapy.data.EventListBase`
          class that corresponds to the filter type
          (see `~gammapy.data.ObservationFilter.EVENT_FILTER_TYPES`)

        The filtered event list will be an intersection of all filters. A union
        of filters is not supported yet. Default is None.

    inverted_time : bool, optional
        Whether to invert selection i.e. to keep all entries outside the time range.
        Default is False.
    apply_gti : bool, optional
        Whether to keep only the events lying within the good time intervals (GTI)
        of the observation. Default is False.

    Examples
    --------
    >>> from gammapy.data import ObservationFilter, DataStore, Observation
    >>> from astropy.time import Time
    >>> from astropy.coordinates import Angle
    >>>
    >>> time_filter = Time(["2021-03-27T20:10:00", "2021-03-27T20:20:00"])
    >>> phase_filter = {
    ...     "type": "custom",
    ...     "opts": dict(parameter="PHASE", band=(0.2, 0.8)),
    ... }
    >>>
    >>> my_obs_filter = ObservationFilter(
    ...     time_filter=time_filter, event_filters=[phase_filter]
    ... )
    >>>
    >>> ds = DataStore.from_dir("$GAMMAPY_DATA/cta-1dc/index/gps")
    >>> my_obs = ds.obs(obs_id=111630)
    >>> my_obs.obs_filter = my_obs_filter
    """

    EVENT_FILTER_TYPES = dict(sky_region="select_region", custom="select_parameter")

    def __init__(
        self, time_filter=None, event_filters=None, inverted_time=False, apply_gti=False
    ):
        self.time_filter = time_filter
        self.event_filters = event_filters or []
        self.inverted_time = inverted_time
        self.apply_gti = apply_gti

    def _repr_html_(self):
        try:
            return self.to_html()
        except AttributeError:
            return f"<pre>{html.escape(str(self))}</pre>"

    @property
    def livetime_fraction(self):
        """Fraction of the livetime kept when applying the event_filters."""
        return self._check_filter_phase(self.event_filters)

    def filter_events(self, events, gti=None):
        """Apply filters to an event list.

        Parameters
        ----------
        events : `~gammapy.data.EventListBase`
            Event list to which the filters will be applied.
        gti : `~gammapy.data.GTI`, optional
            Good time intervals. If ``apply_gti`` is True, only the events lying
            within them are kept. Default is None, which applies no GTI filtering.

        Returns
        -------
        filtered_events : `~gammapy.data.EventListBase`
            The filtered event list.
        """
        filtered_events = self._filter_by_time(events)

        if self.apply_gti and gti is not None and filtered_events is not None:
            mask = _events_in_gti_mask(filtered_events, gti)
            filtered_events = filtered_events.select_row_subset(mask)

        for f in self.event_filters:
            method_str = self.EVENT_FILTER_TYPES[f["type"]]
            filtered_events = getattr(filtered_events, method_str)(**f["opts"])

        return filtered_events

    def filter_gti(self, gti):
        """Apply filters to a GTI table.

        Parameters
        ----------
        gti : `~gammapy.data.GTI`
            GTI table to which the filters will be applied.

        Returns
        -------
        filtered_gti : `~gammapy.data.GTI`
            The filtered GTI table.
        """
        return self._filter_by_time(gti)

    def _filter_by_time(self, data):
        """Return a new time filtered data object.

        Calls the `select_time` method of the data object.
        """
        if self.time_filter:
            return data.select_time(self.time_filter, self.inverted_time)
        else:
            return data

    def copy(self):
        """Copy the `ObservationFilter` object."""
        return copy.deepcopy(self)

    @staticmethod
    def _check_filter_phase(event_filter):
        if not event_filter:
            return 1
        for f in event_filter:
            if f.get("opts").get("parameter") == "PHASE":
                band = f.get("opts").get("band")
                return band[1] - band[0]
            else:
                return 1
