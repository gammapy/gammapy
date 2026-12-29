# Licensed under a 3-clause BSD style license - see LICENSE.rst
import copy
import html
import logging

__all__ = ["ObservationFilter"]

log = logging.getLogger(__name__)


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
        - **opts** : dict, passed on to the method of `~gammapy.data.EventList`
          that corresponds to the filter type:

          - ``"sky_region"``: `~gammapy.data.EventList.select_region`, with ``regions``
            (and optionally ``wcs``);
          - ``"custom"``: `~gammapy.data.EventList.select_parameter`, with ``parameter``
            (column name), ``values`` and ``is_range``. By default (``is_range=True``),
            ``values=(min, max)`` keeps the events with ``min <= value < max``. With
            ``is_range=False``, ``values`` is a list and the events whose value is
            equal to one of them are kept, e.g. a list of telescope IDs.

        A ``"PHASE"`` filter must select a phase range, ``values=(min, max)`` with
        ``is_range=True``: the livetime is then multiplied by the fraction of the
        phases kept (see ``livetime_fraction``).

        The filtered event list will be an intersection of all filters. A union
        of filters is not supported yet. Default is None.

    inverted_time : bool, optional
        Whether to invert selection i.e. to keep all entries outside the time range.
        Default is False.

    Examples
    --------
    >>> from gammapy.data import ObservationFilter, DataStore, Observation
    >>> from astropy.time import Time
    >>> from astropy.coordinates import Angle
    >>>
    >>> time_filter = Time(["2021-03-27T20:10:00", "2021-03-27T20:20:00"])
    >>> phase_filter = {
    ...     "type": "custom",
    ...     "opts": dict(parameter="PHASE", values=(0.2, 0.8)),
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

    def __init__(self, time_filter=None, event_filters=None, inverted_time=False):
        self.time_filter = time_filter
        self.event_filters = event_filters or []
        self.inverted_time = inverted_time

    def _repr_html_(self):
        try:
            return self.to_html()
        except AttributeError:
            return f"<pre>{html.escape(str(self))}</pre>"

    @property
    def livetime_fraction(self):
        """Fraction of the livetime kept when applying the event_filters.

        It is the length of the intersection of the phase ranges of the "PHASE"
        event filters, and 1 without such a filter.
        """
        return self._check_filter_phase(self.event_filters)

    def filter_events(self, events):
        """Apply filters to an event list.

        Parameters
        ----------
        events : `~gammapy.data.EventList`
            Event list to which the filters will be applied.

        Returns
        -------
        filtered_events : `~gammapy.data.EventList`
            The filtered event list.
        """
        filtered_events = self._filter_by_time(events)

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
        # The event filters are applied one after the other: the kept phases
        # are the intersection of the phase ranges.
        phase_min, phase_max = 0, 1
        for f in event_filter or []:
            opts = f.get("opts", {})
            if opts.get("parameter") != "PHASE":
                continue
            if "values" not in opts:
                raise ValueError(
                    "A PHASE event filter needs a 'values' option with the phase "
                    f"range, got options {list(opts)}."
                )
            if not opts.get("is_range", True):
                raise ValueError(
                    "A PHASE event filter must select a phase range (is_range=True)."
                )
            values = opts["values"]
            phase_min = max(phase_min, values[0])
            phase_max = min(phase_max, values[1])
        return max(phase_max - phase_min, 0)
