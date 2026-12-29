# Licensed under a 3-clause BSD style license - see LICENSE.rst

import numpy as np
from scipy.stats import ncx2, chi2
from gammapy.utils.deprecation import deprecated_renamed_argument
from gammapy.utils.roots import find_roots

__all__ = ["aic", "aicc", "sigma_to_ts", "ts_to_sigma"]


@deprecated_renamed_argument("n_sigma_asimov", None, "2.2")
def sigma_to_ts(n_sigma, df=1, n_sigma_asimov=0):
    """Convert number of sigma to delta ts.

    Assumes that the TS follows a chi2 distribution according to Wilks theorem [1].
    This is valid only if:

    - the two hypotheses tested can be defined in the same parameters space
    - the true value is not at the boundary of this parameters space.

    Parameters
    ----------
    n_sigma : float
        Significance in number of sigma.
    df : int, optional
        Number of degree of freedom. Default is 1.
    n_sigma_asimov : float, optional
        Significance in number of sigma in the Asimov dataset.
        Should only be used for sensitivity computations. Default is 0.
        Deprecated since v2.2.
    Returns
    -------
    ts : float
        Test statistic value.

    References
    ----------
    .. [1] Wilks theorem: https://en.wikipedia.org/wiki/Wilks%27_theorem
    """
    # invert ts_to_sigma step
    p_value = chi2.sf(n_sigma**2, df=1)
    ts = chi2.isf(p_value, df=df)

    return ts


def sigma_to_ts_sensitivity(n_sigma, df=1):
    """Convert median significance to an Asimov test statistic.

    Under the regular Wald approximation [1]_ [2]_, the test statistic
    follows a non-central chi-square distribution under the alternative
    hypothesis. Its noncentrality parameter is estimated by the test
    statistic evaluated on an Asimov dataset. The null distribution is
    a central chi-square distribution with the same degrees of freedom.

    Parameters
    ----------
    n_sigma : float
        Target median significance in non-negative Gaussian sigma, using
        the two-sided convention ``p = 2 * norm.sf(n_sigma)``.
    df : int, optional
        Number of degree of freedom. Default is 1.

    Returns
    -------
    ts : float
        Asimov test statistic, interpreted as the noncentrality parameter.
        Returns zero for targets below the minimum attainable median
        significance.

    References
    ----------
    .. [1] Wald (1943): https://www.pp.rhul.ac.uk/~cowan/stat/wald1943.pdf

    .. [2] Cowan et al. (2011), European Physical Journal C, 71, 1554.
        doi:10.1140/epjc/s10052-011-1554-0.
    """
    # invert ts_to_sigma step
    p_value = chi2.sf(n_sigma**2, df=1)
    q_med = chi2.isf(p_value, df=df)

    def f(nc):
        return ncx2.ppf(0.5, df=df, nc=nc) - q_med

    # f rises monotonically with nc
    # if f(nc=0) is already positive there is no root to find
    if f(0.0) >= 0:
        return 0.0

    # solve for nc = ts
    roots, _ = find_roots(f, 0, q_med)
    return roots[0]


@deprecated_renamed_argument("ts_asimov", None, "2.2")
def ts_to_sigma(ts, df=1, ts_asimov=0):
    """Convert delta ts to number of sigma.

    Assumes that the TS follows a chi2 distribution according to Wilks theorem [1].
    This is valid only if:

    - the two hypotheses tested can be defined in the same parameters space
    - the true value is not at the boundary of this parameters space.

    Parameters
    ----------
    ts : float
        Test statistic value.
    df : int, optional
        Number of degree of freedom. Default is 1.
    ts_asimov : float, optional
        TS value in the Asimov dataset.
        Should only be used for sensitivity computations. Default is 0.
        Deprecated since v2.2.
    Returns
    -------
    n_sigma : float
        Significance in number of sigma.

    References
    ----------
    .. [1] Wilks theorem: https://en.wikipedia.org/wiki/Wilks%27_theorem
    """
    p_value = chi2.sf(ts, df=df)
    return np.sqrt(chi2.isf(p_value, df=1))


def ts_to_sigma_sensitivity(ts, df=1):
    """Convert an Asimov test statistic to median significance.

    Under the regular Wald approximation [1]_ [2]_, the test statistic
    follows a non-central chi-square distribution under the alternative
    hypothesis. Its noncentrality parameter is estimated by the test
    statistic evaluated on an Asimov dataset. The null distribution is
    a central chi-square distribution with the same degrees of freedom.

    Parameters
    ----------
    ts : float
        Non-negative Asimov test statistic, interpreted as the
        noncentrality parameter. Only use for sensitivity computations.
    df : int, optional
        Number of degree of freedom. Default is 1.

    Returns
    -------
    n_sigma : float
        Median significance in Gaussian sigma, using the two-sided
        convention ``n_sigma = norm.isf(p / 2)``.

    References
    ----------
    .. [1] Wald (1943): https://www.pp.rhul.ac.uk/~cowan/stat/wald1943.pdf

    .. [2] Cowan et al. (2011), European Physical Journal C, 71, 1554.
        doi:10.1140/epjc/s10052-011-1554-0.
    """
    q_med = ncx2.ppf(0.5, df=df, nc=ts)

    p_value = chi2.sf(q_med, df=df)
    return np.sqrt(chi2.isf(p_value, df=1))


def aic(stat, n_parameters):
    """Akaike Information Criterion (AIC).

    The AIC [1]_ of a model fitted by maximum likelihood is:

    .. math:: \\mathrm{AIC} = -2 \\ln \\hat{L} + 2 k

    where :math:`k` is the number of free parameters. The fit statistics of
    Gammapy (``cash``, ``wstat``, ``chi2``) are equal to :math:`-2 \\ln \\hat{L}`
    up to a constant that depends only on the data, so the best-fit statistic
    can be used in place of :math:`-2 \\ln \\hat{L}`: only differences of AIC
    between models fitted on the same data are meaningful.

    The AIC is a frequentist criterion: it is valid only for a maximum
    likelihood fit without priors or penalties. See :ref:`stats_model_comparison`
    for its use and limits.

    Parameters
    ----------
    stat : float or `~numpy.ndarray`
        Best-fit statistic value, without the priors and penalties.
    n_parameters : int or `~numpy.ndarray`
        Number of free parameters of the model.

    Returns
    -------
    aic : float or `~numpy.ndarray`
        Akaike Information Criterion.

    References
    ----------
    .. [1] Akaike (1974), IEEE Transactions on Automatic Control, 19, 716.
        doi:10.1109/TAC.1974.1100705.

    Examples
    --------
    >>> from gammapy.stats import aic
    >>> print(aic(stat=[25.3, 20.1], n_parameters=[2, 3]))
    [29.3 26.1]
    """
    return np.asarray(stat) + 2 * np.asarray(n_parameters)


def aicc(stat, n_parameters, n_data):
    """Akaike Information Criterion corrected for small samples (AICc).

    The AICc [1]_ [2]_ adds a correction to the AIC (see `~gammapy.stats.aic`):

    .. math:: \\mathrm{AICc} = \\mathrm{AIC} + \\frac{2 k (k + 1)}{n - k - 1}

    where :math:`k` is the number of free parameters and :math:`n` the number
    of independent data points. The correction is exact for independent
    Gaussian data and vanishes for large :math:`n`. It is intended for fits of
    a few independent data points, such as a light curve fitted with a
    `~gammapy.datasets.FluxPointsDataset`. Spectral flux points are not
    independent: they are estimated with a common reference model and the
    energy dispersion, so the AICc does not apply to them.

    The AICc is a frequentist criterion: it is valid only for a maximum
    likelihood fit without priors or penalties. See :ref:`stats_model_comparison`
    for its use and limits.

    Parameters
    ----------
    stat : float or `~numpy.ndarray`
        Best-fit statistic value, without the priors and penalties.
    n_parameters : int or `~numpy.ndarray`
        Number of free parameters of the model.
    n_data : int or `~numpy.ndarray`
        Number of independent data points used in the fit.

    Returns
    -------
    aicc : float or `~numpy.ndarray`
        Corrected Akaike Information Criterion.

    References
    ----------
    .. [1] Hurvich & Tsai (1989), Biometrika, 76, 297.
        doi:10.1093/biomet/76.2.297.

    .. [2] Liddle (2007), Monthly Notices of the Royal Astronomical Society,
        377, L74. arXiv:astro-ph/0701113.

    Examples
    --------
    >>> from gammapy.stats import aicc
    >>> print(aicc(stat=[25.3, 20.1], n_parameters=[2, 3], n_data=10))
    [31.01428571 30.1       ]
    """
    n_parameters = np.asarray(n_parameters)
    n_data = np.asarray(n_data)

    if np.any(n_data - n_parameters - 1 <= 0):
        raise ValueError(
            "The AICc needs more data points than free parameters plus one, "
            f"got n_data={n_data} and n_parameters={n_parameters}."
        )

    correction = 2 * n_parameters * (n_parameters + 1) / (n_data - n_parameters - 1)
    return aic(stat, n_parameters) + correction
