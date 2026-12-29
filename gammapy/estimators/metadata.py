# Licensed under a 3-clause BSD style license - see LICENSE.rst
import logging
from enum import Enum
from typing import ClassVar, Literal, Optional
from scipy import stats
from gammapy.utils.metadata import (
    METADATA_FITS_KEYS,
    CreatorMetaData,
    MetaData,
    TargetMetaData,
)

__all__ = ["FluxMetaData"]


def _n_sigma_ul_to_ul_conf(n_sigma_ul):
    """Convert ``n_sigma_ul`` to the GADF ``UL_CONF`` keyword.

    The GADF defines an upper limit as a one-sided confidence interval, so
    ``UL_CONF`` is a one-sided confidence level, e.g. 0.95 for ``n_sigma_ul=1.645``.
    """
    return float(round(stats.norm.cdf(n_sigma_ul), 7))


def _ul_conf_to_n_sigma_ul(ul_conf):
    """Convert the GADF one-sided ``UL_CONF`` keyword to ``n_sigma_ul``."""
    return float(round(stats.norm.ppf(ul_conf), 3))


FLUX_METADATA_FITS_KEYS = {
    "flux": {
        "sed_type": "SED_TYPE",
        "sed_type_init": "SEDTYPEI",
        "n_sigma": "N_SIGMA",
        "n_sigma_ul": {
            "input": lambda header: (
                _ul_conf_to_n_sigma_ul(header["UL_CONF"])
                if header.get("UL_CONF") is not None
                else None
            ),
            "output": lambda value: {"UL_CONF": _n_sigma_ul_to_ul_conf(value)},
        },
        "sqrt_ts_threshold_ul": "STSTHUL",
        "n_sigma_sensitivity": "NSIGMSEN",
    },
}

METADATA_FITS_KEYS.update(FLUX_METADATA_FITS_KEYS)

log = logging.getLogger(__name__)


class SEDTYPEEnum(str, Enum):
    dnde = "dnde"
    flux = "flux"
    eflux = "eflux"
    e2dnde = "e2dnde"
    likelihood = "likelihood"


class FluxMetaData(MetaData):
    """Metadata containing information about the FluxPoints and FluxMaps.

    Attributes
    ----------
    sed_type : {"dnde", "flux", "eflux", "e2dnde", "likelihood"}, optional
        SED type.
    sed_type_init : {"dnde", "flux", "eflux", "e2dnde", "likelihood"}, optional
        SED type of the initial data.
    n_sigma : float, optional
        Significance threshold above which upper limits should be used.
    n_sigma_ul : float, optional
        Significance value used for the upper limit computation.
    sqrt_ts_threshold_ul : float, optional
        Threshold on the square root of the likelihood value above which upper limits should be used.
    n_sigma_sensitivity : float, optional
        Sigma number for which the flux sensitivity is computed
    target : `~gammapy.utils.TargetMetaData`, optional
        General metadata information about the target.
    creation : `~gammapy.utils.CreatorMetaData`, optional
        The creation metadata.
    optional : dict, optional
        additional optional metadata.

    Note : these quantities are serialized in FITS header with the keywords stored in the dictionary FLUX_METADATA_FITS_KEYS
    """

    _tag: ClassVar[Literal["flux"]] = "flux"
    sed_type: Optional[SEDTYPEEnum] = None
    sed_type_init: Optional[SEDTYPEEnum] = None
    n_sigma: Optional[float] = None
    n_sigma_ul: Optional[float] = None
    sqrt_ts_threshold_ul: Optional[float] = None
    n_sigma_sensitivity: Optional[float] = None
    target: Optional[TargetMetaData] = None
    # TODO: add obs_ids: Optional[List[int]] and instrument: Optional[str], or a List[ObsInfoMetaData]
    # TODO : add dataset_names: Optional[List[str]]
    creation: Optional[CreatorMetaData] = CreatorMetaData()
    optional: Optional[dict] = None
