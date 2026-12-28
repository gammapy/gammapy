"""
H.E.S.S. with Gammapy
=====================

Explore H.E.S.S. event lists and IRFs.


Introduction
------------

`H.E.S.S. <https://hess-experiment.eu/>`__ is an array of
gamma-ray telescopes located in Namibia. Gammapy is regularly used and
fully supports H.E.S.S. high level data analysis, after export to the
current `open data level 3
format <https://gamma-astro-data-formats.readthedocs.io/>`__.

The H.E.S.S. data is private, and H.E.S.S. analysis is mostly documented
and discussed in the internal Wiki pages and in
H.E.S.S.-internal communication channels. However, in 2018, a small
sub-set of archival H.E.S.S. data was publicly released, called the
`H.E.S.S. DL3 DR1 <https://hess-experiment.eu/releases/>`__, the data
level 3, data release number 1. This dataset is 50 MB in size and is
used in many Gammapy analysis tutorials, and can be downloaded via the instructions
:ref:`here <quickstart-setup>`.

This notebook is a quick introduction to this specific DR1 release. It
briefly describes H.E.S.S. data and instrument responses and show a
simple exploration of the data with the creation of theta-squared plot.

H.E.S.S. members can find details on the DL3 FITS production on this
`Wiki
page <https://cchesswiki.in2p3.fr/en/hess/working_groups/analysis_and_reconstruction_working_group/ar_active_tasks/hess_fits_data>`__
and access more detailed tutorials in the BitBucket `hess-open-tools` repository.

DL3 DR1
-------

This is how to access data and IRFs from the H.E.S.S. data level 3, data
release 1.

"""

import astropy.units as u
from astropy.time import Time

# %matplotlib inline
import matplotlib.pyplot as plt
from IPython.display import display
from gammapy.data import DataStore


######################################################################
# A useful way to organize the relevant files are the index tables. The
# observation index table contains information on each particular run,
# such as the pointing, or the run ID. The HDU index table has a row per
# relevant file (i.e., events, effective area, psf…) and contains the path
# to said file. Together they can be loaded into a Datastore by indicating
# the directory in which they can be found, in this case
# `$GAMMAPY_DATA/hess-dl3-dr1`:
#

######################################################################
# Create and get info on the data store

data_store = DataStore.from_dir("$GAMMAPY_DATA/hess-dl3-dr1")

data_store.info()

######################################################################
# Preview an excerpt from the observation table

display(data_store.obs_table[:2][["OBS_ID", "DATE-OBS", "RA_PNT", "DEC_PNT", "OBJECT"]])

######################################################################
# Get a single observation

obs = data_store.obs(23523)

######################################################################
# Select and peek events

obs.events.select_offset([0, 2.5] * u.deg).peek()
plt.show()

######################################################################
# Good time intervals
# ~~~~~~~~~~~~~~~~~~~
#
# The good time intervals (GTI) of an observation define the time
# intervals used for the analysis, e.g. to compute the live time.
#

print(obs.gti)

######################################################################
# The events of an observation are expected to lie within its GTI, but
# nothing enforces it in the data. The ``events_gti`` check of the
# observation counts the events lying outside the GTI:
#

# for record in obs.check(checks=["events_gti"]):
#    print(record)

######################################################################
# By default, the events are not filtered by the GTI. The filtering can be
# activated when the observations are loaded, with the ``apply_gti_filter``
# option of `~gammapy.data.DataStore.obs` or
# `~gammapy.data.DataStore.get_observations`, or afterwards with
# `~gammapy.data.Observation.set_gti_filter`:
#

obs_filtered = data_store.obs(23523, apply_gti_filter=True)
print(f"Number of events: {len(obs.events.table)}")
print(f"Number of events within the GTI: {len(obs_filtered.events.table)}")

######################################################################
# A bad time interval, e.g. a cloud passing in the field of view, can be
# removed from the GTI with `~gammapy.data.GTI.delete_interval`. The new GTI
# is then set with `~gammapy.data.Observation.set_gti`, which also activates
# the filtering of the events, so that the events stay consistent with the
# GTI used in the analysis:
#

time_start = obs_filtered.gti.time_start[0]
bad_interval = Time([time_start + 300 * u.s, time_start + 900 * u.s])
obs_filtered.set_gti(obs_filtered.gti.delete_interval(bad_interval))

print(obs_filtered.gti)
print(f"Number of events after the removal: {len(obs_filtered.events.table)}")

######################################################################
# Peek the effective area

obs.aeff.peek()
plt.show()

######################################################################
# Peek the energy dispersion

obs.edisp.peek()
plt.show()

######################################################################
# Peek the psf
obs.psf.peek()
plt.show()

######################################################################
# Peek the background rate
obs.bkg.to_2d().plot()
plt.show()


######################################################################
# Exercises
# ---------
#
# -  Find the `OBS_ID` for the runs of the Crab nebula
# -  Compute the expected number of background events in the whole RoI for
#    `OBS_ID=23523` in the 1 TeV to 3 TeV energy band, from the
#    background IRF.
#


######################################################################
# Next steps
# ----------
#
# Now you know how to access and work with H.E.S.S. data. All other
# tutorials and documentation apply to H.E.S.S. and CTAO or any other IACT
# that provides DL3 data and IRFs in the standard format.
#
# You can see the following tutorials for more detailed analysis using H.E.S.S. data
#
# -  :doc:`/tutorials/starting/analysis_1`
# -  :doc:`/tutorials/starting/analysis_2`
# -  :doc:`/tutorials/analysis-1d/spectral_analysis`
# -  :doc:`/tutorials/analysis-1d/extended_source_spectral_analysis`
# -  :doc:`/tutorials/analysis-2d/ring_background`
#
