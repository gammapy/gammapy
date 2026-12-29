.. _stats:

Statistics in Gammapy
=====================

.. toctree::
    :hidden:

    fit_statistics
    wstat_derivation

This page describes the main functions to handle statistics and probability computation within Gammapy. The detailed
description of the used Likelihood functions is given in :ref:`fit-statistics`.

Statistical utility functions
-----------------------------

`gammapy.stats` holds statistical estimators, fit statistics and algorithms
commonly used in gamma-ray astronomy.

It is mostly concerned with the evaluation of one or several observations that
count events in a given region and time window, i.e. with Poisson-distributed
counts measurements.


.. _stats_notation:

Notations
^^^^^^^^^

For statistical analysis we use the following variable names following mostly the
notation in [LiMa1983]_. For the `~gammapy.datasets.MapDataset` attributes we chose more verbose
equivalents:

================= ====================== ====================================================
Variable          Dataset attribute name Definition
================= ====================== ====================================================
``n_on``          ``counts``             Observed counts
``n_off``         ``counts_off``         Observed counts in the off region
``n_bkg``         ``background``         Estimated background counts, defined as ``alpha * n_off``
``n_sig``		  ``excess``			 Estimated signal counts defined as ``n_on`` - ``n_bkg``
``mu_on``         ``npred``              Predicted counts
``mu_off``        ``npred_off``          Predicted counts in the off region
``mu_bkg``        ``npred_background``   Predicted background counts in the on region
``mu_sig``        ``npred_signal``       Predicted signal counts
``a_on``          ``acceptance``         Relative background exposure
``a_off``         ``acceptance_off``     Relative background exposure in the off region
``alpha``         ``alpha``              Background efficiency ratio ``a_on`` / ``a_off``
================= ====================== ====================================================


The on measurement, assumed to contain signal and background counts, :math:`n_{\mathrm{on}}` follows
a Poisson random variable with expected value
:math:`\mu_{\mathrm{on}} = \mu_{\mathrm{sig}} + \mu_{\mathrm{bkg}}`.

The off measurement is assumed to contain only background counts, with an acceptance to background
:math:`a_{\mathrm{off}}`. This off measurement can be used to estimate the number of background counts in the
on region: :math:`n_{\mathrm{bkg}} = \alpha\ n_{\mathrm{off}}` with :math:`\alpha = a_{\mathrm{on}}/a_{\mathrm{off}}` the ratio of
on and off acceptances.

Therefore, :math:`n_{\mathrm{off}}` follows a Poisson distribution with expected
value :math:`\mu_{\mathrm{off}} = \mu_{\mathrm{bkg}} / \alpha`.

The expectation or predicted values :math:`\mu_X` are in general derived using maximum
likelihood estimation.


Counts and fit statistics
^^^^^^^^^^^^^^^^^^^^^^^^^

Gamma-ray measurements are counts, :math:`n_{\mathrm{on}}`, containing both signal and background events.

Estimation of number of signal events or of quantities in physical models is done through
Poisson likelihood functions, the fit statistics. In Gammapy, they are all log-likelihood
functions normalized like chi-squares, i.e. if :math:`L` is the likelihood function used,
they follow the expression :math:`2 \times \log L`.

When the expected number of background events, :math:`\mu_{\mathrm{bkg}}` is known, the statistic function
is ``Cash`` (see :ref:`cash`). When the number of background events is unknown, one has to
use a background estimate :math:`n_{\mathrm{bkg}}` taken from an off measurement where only background events
are expected. In this case, the statistic function is ``WStat`` (see :ref:`wstat`).

These statistic functions are at the heart of the model fitting approach in Gammapy. They are
used to estimate the best fit values of model parameters and their associated confidence intervals.

They are used also to estimate the excess counts significance, i.e. the probability that
a given number of measured events :math:`n_{\mathrm{on}}` actually contains some signal events :math:`n_{\mathrm{sig}}`,
as well as the errors associated to this estimated number of signal counts.

Estimation of the predicted number of counts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The formula are be found in this section: :ref:`npred`.

.. _ts:

Estimating TS
^^^^^^^^^^^^^

A classical approach to modeling and fitting relies on hypothesis testing. One wants to estimate whether
an hypothesis :math:`H_1` is statistically preferred over the reference, or null-hypothesis, :math:`H_0`.

The maximum log-likelihood ratio test provides a way to estimate the p-value of the data following :math:`H_1`
rather than :math:`H_0`, when the two hypotheses are nested.
We note this ratio :math:`\lambda = \frac{\max L(X|{H_1})}{\max L(X|H_0)}`

The Wilks theorem shows that under some hypothesis, :math:`2 \log \lambda` asymptotically follows a :math:`\chi^2`
distribution with :math:`n_{\mathrm{dof}}` degrees of freedom, where :math:`n_{\mathrm{dof}}` is the difference of free parameters
between :math:`H_1` and :math:`H_0`.

With the definition the fit statistics :math:`-2 \log \lambda` is simply the difference of the fit statistic values for
the two hypotheses, the delta TS (short for test statistic). Hence, :math:`\Delta TS` follows :math:`\chi^2`
distribution with :math:`n_{\mathrm{dof}}` degrees of freedom. This can be used to convert :math:`\Delta TS` into a "classical
significance" using the following recipe:

.. code::

    from scipy.stats import chi2, norm

    def sigma_to_ts(sigma, df=1):
        """Convert sigma to delta ts"""
        p_value = 2 * norm.sf(sigma)
        return chi2.isf(p_value, df=df)

    def ts_to_sigma(ts, df=1):
        """Convert delta ts to sigma"""
        p_value = chi2.sf(ts, df=df)
        return norm.isf(0.5 * p_value)

In particular, with only one degree of freedom (e.g. flux amplitude), one
can estimate the statistical significance in terms of number of :math:`\sigma`
as :math:`\sqrt{\Delta TS}`.


In case the excess is negative, which can happen if the background is overestimated
the following convention is used:

.. math::

    \sqrt{\Delta TS} = \left \{
    \begin{array}{ll}
      -\sqrt{\Delta TS} & : \text{if}\, \text{Excess} < 0 \\
      \sqrt{\Delta TS} & : \text{else}
    \end{array}
    \right.

Counts statistics classes
-------------------------

To estimate the excess counts significance and errors, Gammapy uses two classes for Poisson counts with
and without known background: `~gammapy.stats.CashCountsStatistic` and `~gammapy.stats.WStatCountsStatistic`

They are described in detail in the page: :doc:`/user-guide/stats/fit_statistics`.

We show below how to use them.

Cash counts statistic
^^^^^^^^^^^^^^^^^^^^^

Excess and Significance
~~~~~~~~~~~~~~~~~~~~~~~

Assume one measured :math:`n_{\mathrm{on}} = 13` counts in a region where one suspects a source might be present.
if the expected number of background events is known (here e.g. :math:`\mu_{\mathrm{bkg}}=5.5`), one can use
the Cash statistic to estimate the signal or excess number, its statistical significance
as well as the confidence interval on the true signal counts number value.

.. testcode::

    from gammapy.stats import CashCountsStatistic
    stat = CashCountsStatistic(n_on=13, mu_bkg=5.5)
    print(f"Excess  : {stat.n_sig:.2f}")
    print(f"Error   : {stat.error:.2f}")
    print(f"TS      : {stat.ts:.2f}")
    print(f"sqrt(TS): {stat.sqrt_ts:.2f}")
    print(f"p-value : {stat.p_value:.4f}")

.. testoutput::

    Excess  : 7.50
    Error   : 3.61
    TS      : 7.37
    sqrt(TS): 2.71
    p-value : 0.0033

The error is the symmetric error obtained from the covariance of the statistic function, here :math:`\sqrt{n_{\mathrm{on}}}`.
The `sqrt_ts` is the square root of the :math:`TS`, multiplied by the sign of the excess,
which is equivalent to the Li & Ma significance for known background. The p-value is now computed taking into
account only positive fluctuations.

To see how the :math:`TS`, relates to the statistic function, we plot below the profile of the Cash
statistic as a function of the expected signal events number.

.. plot:: user-guide/stats/plot_cash_significance.py

Excess errors
~~~~~~~~~~~~~

You can also compute the confidence interval for the true excess based on the statistic value:
If you are interested in 68% (1 :math:`\sigma`) and 95% (2 :math:`\sigma`) confidence ranges:

.. testcode::

    from gammapy.stats import CashCountsStatistic
    count_statistic = CashCountsStatistic(n_on=13, mu_bkg=5.5)
    excess = count_statistic.n_sig
    errn = count_statistic.compute_errn(1.)
    errp = count_statistic.compute_errp(1.)
    print(f"68% confidence range: {excess - errn:.3f} < mu < {excess + errp:.3f}")

.. testoutput::

    68% confidence range: 4.220 < mu < 11.446

.. testcode::

    errn_2sigma = count_statistic.compute_errn(2.)
    errp_2sigma = count_statistic.compute_errp(2.)
    print(f"95% confidence range: {excess - errn_2sigma:.3f} < mu < {excess + errp_2sigma:.3f}")

.. testoutput::

    95% confidence range: 1.556 < mu < 16.102

The 68% confidence interval (1 :math:`\sigma`) is obtained by finding the expected signal values for which the TS
variation is 1. The 95% confidence interval (2 :math:`\sigma`) is obtained by finding the expected signal values
for which the TS variation is :math:`2^2 = 4`.

On the following plot, we show how the 1 :math:`\sigma` and 2 :math:`\sigma` confidence errors
relate to the Cash statistic profile.

.. plot:: user-guide/stats/plot_cash_errors.py

WStat counts statistic
^^^^^^^^^^^^^^^^^^^^^^

Excess and Significance
~~~~~~~~~~~~~~~~~~~~~~~

To measure the significance of an excess, one can directly use the TS of the measurement with and
without the excess. Taking the square root of the result yields the so-called Li & Ma significance
[LiMa1983]_ (see equation 17).

As an example, assume you measured :math:`n_{\mathrm{on}} = 13` counts in a region where
you suspect a source might be present and :math:`n_{\mathrm{off}} = 11` counts in a
background control region where you assume no source is present and that is
:math:`a_{\mathrm{off}}/a_{\mathrm{on}}=2` times larger than the on-region.

Here's how you compute the statistical significance of your detection:

.. testcode::

    from gammapy.stats import WStatCountsStatistic
    stat = WStatCountsStatistic(n_on=13, n_off=11, alpha=1./2)
    print(f"Excess  : {stat.n_sig:.2f}")
    print(f"sqrt(TS): {stat.sqrt_ts:.2f}")

.. testoutput::

    Excess  : 7.50
    sqrt(TS): 2.09

.. plot:: user-guide/stats/plot_wstat_significance.py

Excess errors
~~~~~~~~~~~~~

You can also compute the confidence interval for the true excess based on the statistic value:

If you are interested in 68% (1 :math:`\sigma`) and 95% (1 :math:`\sigma`) confidence errors:

.. testcode::

    from gammapy.stats import WStatCountsStatistic
    count_statistic = WStatCountsStatistic(n_on=13, n_off=11, alpha=1./2)
    excess = count_statistic.n_sig
    errn = count_statistic.compute_errn(1.)
    errp = count_statistic.compute_errp(1.)
    print(f"68% confidence range: {excess - errn:.3f} < mu < {excess + errp:.3f}")

.. testoutput::

    68% confidence range: 3.750 < mu < 11.736

.. testcode::

    errn_2sigma = count_statistic.compute_errn(2.)
    errp_2sigma = count_statistic.compute_errp(2.)
    print(f"95% confidence range: {excess - errn_2sigma:.3f} < mu < {excess + errp_2sigma:.3f}")

.. testoutput::

    95% confidence range: 0.311 < mu < 16.580


As above, the 68% confidence interval (1 :math:`\sigma`) is obtained by finding the expected signal values for which the TS
variation is 1. The 95% confidence interval (2 :math:`\sigma`) is obtained by finding the expected signal values
for which the TS variation is :math:`2^2 = 4`.

On the following plot, we show how the 1 :math:`\sigma` and 2 :math:`\sigma` confidence errors
relate to the WStat statistic profile.

.. plot:: user-guide/stats/plot_wstat_errors.py

.. _stats_model_comparison:

Model comparison
----------------

Comparing models means deciding which of several candidate models, fitted on the **same data**
(same datasets, same masks, same fit statistic), is preferred. There are two frameworks, which
answer different questions and must not be mixed:

* the **frequentist** framework applies to maximum likelihood fits, **without priors or
  penalties** on the parameters;
* the **Bayesian** framework applies when the model includes priors: the priors are then part of
  the model being compared.

Frequentist approach
^^^^^^^^^^^^^^^^^^^^

The criteria below assume that the models are fitted with `~gammapy.modeling.Fit`, i.e. by
maximising the likelihood. If a parameter has a prior or a penalty, the fit maximises the
posterior and none of these criteria is valid: use the Bayesian approach instead.

The fit statistics of Gammapy (see :ref:`fit-statistics`) are equal to
:math:`-2 \ln L` up to a constant that depends only on the data. The criteria below are therefore
computed from the best-fit statistic values, and only their **differences** between models fitted
on the same data are meaningful.

Nested models: likelihood ratio test
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two models are nested when the simpler one (null hypothesis) is a special case of the other
(alternative hypothesis), obtained by fixing :math:`\Delta k` of its parameters, e.g. a power law
is an exponential cutoff power law with :math:`\lambda = 0`. The test statistic is the
difference of the best-fit statistics:

.. math:: TS = \mathrm{stat}_{\mathrm{null}} - \mathrm{stat}_{\mathrm{alt}}

Under the null hypothesis, it follows a :math:`\chi^2` distribution with :math:`\Delta k`
degrees of freedom (Wilks' theorem), which gives the significance of the additional parameters
(see `~gammapy.stats.ts_to_sigma`). This is the test to use to claim a detection, e.g. of a
source or of a spectral cutoff. `~gammapy.modeling.select_nested_models` runs the two fits and
returns the :math:`TS`:

.. testcode::

    from gammapy.datasets import Datasets, SpectrumDatasetOnOff
    from gammapy.modeling.models import SkyModel
    from gammapy.modeling.selection import select_nested_models
    from gammapy.stats import ts_to_sigma

    path = "$GAMMAPY_DATA/joint-crab/spectra/hess/"
    datasets = Datasets(
        [SpectrumDatasetOnOff.read(f"{path}pha_obs{obs_id}.fits") for obs_id in [23523, 23526, 23559, 23592]]
    )
    model = SkyModel.create(spectral_model="ecpl", name="crab")
    datasets.models = model

    # Without a cutoff (null hypothesis), lambda is zero
    result = select_nested_models(datasets, parameters=[model.spectral_model.lambda_], null_values=[0])
    print(f"TS = {result['ts']:.1f}, significance = {ts_to_sigma(result['ts'], df=1):.1f} sigma")

.. testoutput::

    TS = 6.4, significance = 2.5 sigma

Wilks' theorem holds only asymptotically and if the tested parameter values are not at the
boundary of their allowed range. This is not the case, for example, when testing a source
amplitude constrained to be positive against zero: the distribution of the :math:`TS` must then be
derived otherwise, e.g. by simulations [Protassov2002]_.

Non-nested models: Akaike Information Criterion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the models are not nested, e.g. a log-parabola and an exponential cutoff power law, the
likelihood ratio test does not apply. The Akaike Information Criterion [Akaike1974]_ (AIC,
`~gammapy.stats.aic`) is then used:

.. math:: \mathrm{AIC} = -2 \ln \hat{L} + 2 k = \mathrm{stat} + 2 k

where :math:`k` is the number of free parameters. The AIC estimates how well the fitted model
would predict new data drawn from the same source: :math:`-2 \ln \hat{L}` is too optimistic since
the parameters were adjusted to these very data, and :math:`2 k` is the asymptotic value of this
bias, if the model is close to the true distribution. The preferred model is the one with the
**lowest AIC**.

The candidate models are compared through :math:`\Delta \mathrm{AIC}_i = \mathrm{AIC}_i -
\mathrm{AIC}_{\min}`, where :math:`\mathrm{AIC}_{\min}` is the **lowest AIC among the candidate
models**, whatever their number of parameters: the preferred model can be the one with more
parameters. By construction, :math:`\Delta \mathrm{AIC}_i \geq 0`, and it is 0 for the preferred
model.

:math:`\exp(-\Delta \mathrm{AIC}_i / 2)` is the likelihood of model :math:`i` relative to the
preferred model. For example, :math:`\Delta \mathrm{AIC}_i = 2` gives 0.37: model :math:`i` is
0.37 times as plausible as the preferred model, i.e. the preferred model is 2.7 times more
plausible than model :math:`i`. The Akaike weights :math:`w_i = \exp(-\Delta \mathrm{AIC}_i / 2) /
\sum_j \exp(-\Delta \mathrm{AIC}_j / 2)` can be read as the probabilities that each model is the
best of the set at predicting new data.

The usual scale [Burnham2002]_ is:

* :math:`\Delta \mathrm{AIC}_i` from 0 to 2: the data do not clearly discriminate between model
  :math:`i` and the preferred one. Both remain plausible and should be reported, e.g. with their
  Akaike weights. This is not a statistical equivalence: at :math:`\Delta \mathrm{AIC}_i = 2`, the
  preferred model is still 2.7 times more plausible;
* from 4 to 7: considerably less support for model :math:`i`;
* above 10: essentially no support, model :math:`i` can be discarded.

These thresholds are conventions, not a statistical test: they have no associated false-decision
probability, and the values in between are smooth transitions.

.. testcode::

    from gammapy.datasets import Datasets, SpectrumDatasetOnOff
    from gammapy.modeling import Fit
    from gammapy.modeling.models import SkyModel
    from gammapy.stats import aic

    path = "$GAMMAPY_DATA/joint-crab/spectra/hess/"
    datasets = Datasets(
        [SpectrumDatasetOnOff.read(f"{path}pha_obs{obs_id}.fits") for obs_id in [23523, 23526, 23559, 23592]]
    )

    results = {}
    for name in ["pl", "ecpl", "lp"]:
        datasets.models = SkyModel.create(spectral_model=name, name="crab")
        fit_result = Fit().run(datasets)
        n_parameters = len(datasets.models.parameters.free_unique_parameters)
        results[name] = aic(fit_result.total_stat, n_parameters)

    aic_min = min(results.values())
    for name, value in results.items():
        print(f"{name}: Delta AIC = {value - aic_min:.1f}")

.. testoutput::

    pl: Delta AIC = 4.4
    ecpl: Delta AIC = 0.0
    lp: Delta AIC = 1.5

Here the exponential cutoff power law (3 parameters) is preferred. The log-parabola (3 parameters)
remains plausible: the data do not discriminate between the two. The power law (2 parameters) has
considerably less support.

For **nested models**, :math:`\Delta \mathrm{AIC} = TS - 2 \Delta k`, where :math:`TS` is the
test statistic of the likelihood ratio test above. Two consequences:

* to decide whether the additional parameters are needed, e.g. to claim the detection of a source
  or of a spectral cutoff, the likelihood ratio test is the appropriate tool. The AIC is
  equivalent to a likelihood ratio test with a fixed threshold :math:`TS > 2 \Delta k`, i.e. a
  false-detection probability of 0.16, 0.14 and 0.11 for :math:`\Delta k` = 1, 2 and 3, whereas
  the likelihood ratio test gives a p-value and lets the threshold be chosen (e.g. 5 sigma);
* if the additional parameter does not improve the fit (:math:`TS` close to 0), the larger model
  is always within :math:`\Delta \mathrm{AIC} \leq 2` of the simpler one. It is then not supported
  by the data, and the simpler model is kept.

Small samples: corrected Akaike Information Criterion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :math:`2 k` term of the AIC is valid for a large number of data points. For :math:`n`
independent Gaussian data points, the exact bias is :math:`2 k n / (n - k - 1)` [Hurvich1989]_,
which gives the corrected AIC (`~gammapy.stats.aicc`):

.. math:: \mathrm{AICc} = \mathrm{AIC} + \frac{2 k (k + 1)}{n - k - 1}

It tends to the AIC for large :math:`n` and is interpreted with the same scale [Liddle2007]_. It
must be used when the number of independent data points is small, typically below 40 times the
number of parameters. For example, for :math:`n = 8`, the correction is 2.4 for 2 parameters and
6.0 for 3 parameters.

A typical case is the fit of a temporal model to a light curve with a
`~gammapy.datasets.FluxPointsDataset`:

* the light curve points come from disjoint time intervals, i.e. from different events: their
  statistical errors are independent, and they are close to Gaussian with the ``chi2`` statistic
  if each time bin has enough counts;
* the number of data points is well defined: it is the number of points used in the fit, given by
  ``dataset.mask.sum()``, which excludes the upper limits with the ``chi2`` statistic.

This does not hold for spectral flux points: they are estimated in reconstructed energy, with a
common reference spectral model and the energy dispersion moving events between bins, so they are
not independent. The AICc then has no justification, and the spectral models must be compared
with the AIC of a fit of the counts datasets, as above.

In the example below, a light curve of 8 nights is simulated with a flux decreasing by 6% per
night, using the instrument response of an H.E.S.S. observation of the Crab nebula, and an
exponential decay (2 parameters) is compared with a Gaussian flare (3 parameters):

.. testcode::

    import astropy.units as u
    from astropy.time import Time
    from gammapy.data import GTI
    from gammapy.datasets import Datasets, FluxPointsDataset, SpectrumDatasetOnOff
    from gammapy.estimators import LightCurveEstimator
    from gammapy.modeling import Fit
    from gammapy.modeling.models import (
        ExpDecayTemporalModel,
        GaussianTemporalModel,
        LinearTemporalModel,
        PowerLawSpectralModel,
        SkyModel,
    )
    from gammapy.stats import aic, aicc

    # Simulate one observation per night
    observation = SpectrumDatasetOnOff.read("$GAMMAPY_DATA/joint-crab/spectra/hess/pha_obs23523.fits")
    t_ref = Time("2024-01-01T22:00:00")
    true_model = LinearTemporalModel(alpha=1, beta="-0.06 d-1", t_ref=t_ref.mjd * u.d)

    nights = Datasets()
    for night in range(8):
        t_start = t_ref + night * u.d
        dataset = observation.copy(name=f"night-{night}")
        dataset.gti = GTI.create(t_start, t_start + 28 * u.min)
        amplitude = 3.5e-11 * true_model(t_start).value * u.Unit("cm-2 s-1 TeV-1")
        dataset.models = SkyModel(PowerLawSpectralModel(index=2.6, amplitude=amplitude), name="source")
        dataset.fake(npred_background=dataset.counts_off * dataset.alpha, random_state=night)
        nights.append(dataset)

    # Light curve: one flux point per night
    nights.models = SkyModel(PowerLawSpectralModel(index=2.6), name="source")
    estimator = LightCurveEstimator(energy_edges=[1, 30] * u.TeV, source="source", selection_optional=[])
    light_curve = estimator.run(nights)

    temporal_models = {
        "expdecay": ExpDecayTemporalModel(t0="10 d", t_ref=t_ref.mjd * u.d),
        "gauss": GaussianTemporalModel(t_ref=t_ref.mjd * u.d, sigma="5 d"),
    }
    temporal_models["expdecay"].t_ref.frozen = True

    results_aic, results_aicc = {}, {}
    for name, temporal_model in temporal_models.items():
        spectral_model = PowerLawSpectralModel(index=2.6)
        spectral_model.index.frozen = True
        model = SkyModel(spectral_model=spectral_model, temporal_model=temporal_model, name="source")
        dataset = FluxPointsDataset(data=light_curve, models=model)
        fit_result = Fit().run(dataset)
        n_parameters = len(dataset.models.parameters.free_unique_parameters)
        n_data = dataset.mask.sum()
        results_aic[name] = aic(fit_result.total_stat, n_parameters)
        results_aicc[name] = aicc(fit_result.total_stat, n_parameters, n_data)

    print(f"Delta AIC = {results_aic['gauss'] - results_aic['expdecay']:.1f}")
    print(f"Delta AICc = {results_aicc['gauss'] - results_aicc['expdecay']:.1f}")

.. testoutput::

    Delta AIC = -0.1
    Delta AICc = 3.5

With the AIC, the two models are indistinguishable. With only 8 points, the AICc penalises the
third parameter of the Gaussian more strongly, and the exponential decay is preferred.

For binned counts datasets (`~gammapy.datasets.MapDataset`,
`~gammapy.datasets.SpectrumDataset` and their on-off versions), the AIC must be used: the number
of independent data points is not defined, since splitting each bin in two doubles the number of
bins without adding any information, and the correction would anyway be negligible.

Limits of the AIC
~~~~~~~~~~~~~~~~~

* It is valid only for maximum likelihood fits, without priors or penalties.
* The models must be fitted on the same data, with the same fit statistic.
* It is valid only asymptotically, and if the best-fit parameters are not at the boundary of
  their allowed range.
* It is not an absolute goodness-of-fit measure: a model with the lowest AIC can still describe
  the data poorly.
* It gives no uncertainty on :math:`\Delta \mathrm{AIC}`, unlike the ELPD of the Bayesian approach.
* It does not identify the true model even with infinite data: there remains a probability of
  preferring a model with too many parameters. This is by design, since the AIC aims at
  predictive accuracy.

Why the BIC is not provided
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Bayesian Information Criterion, :math:`\mathrm{BIC} = -2 \ln \hat{L} + k \ln n`, is an
approximation of the Bayesian evidence for :math:`n` independent and identically distributed data
points, with an implicit prior [Liddle2007]_. For binned counts data, :math:`n` is not defined:
changing the binning changes the BIC by :math:`k \ln 2` for each halving of the bins, while the
information in the data is the same. When the evidence is wanted, the Bayesian approach below
computes it directly, with explicit priors.

Bayesian approach
^^^^^^^^^^^^^^^^^

In the Bayesian framework, a model is defined by its likelihood **and** its priors, and models
are compared through:

* the **evidence** :math:`Z = \int L(\theta) \pi(\theta) d\theta`, i.e. the probability of the
  data given the model, and the Bayes factor :math:`Z_1 / Z_0` between two models
  [Trotta2008]_. The evidence depends strongly on the priors, even on their width when the data
  constrain the parameters well;
* the **expected log predictive density** (ELPD), estimated by Pareto-smoothed importance
  sampling leave-one-out cross-validation [Vehtari2017]_. It is the Bayesian analogue of the AIC:
  it measures the predictive accuracy of the whole posterior distribution, is less sensitive to
  the priors than the evidence, and comes with an uncertainty.

Both are computed with `~gammapy.modeling.BayesianModelSelection`, from the samples of
the posterior distribution. The :doc:`/tutorials/details/bayesian_model_selection` tutorial shows
how to use them and how to check the sensitivity of the conclusions to the priors.

The ``aic`` attribute of the result is the frequentist AIC of the likelihood alone, evaluated at
the maximum likelihood sample: it does not account for the priors.

.. _stats_upper_limits:

Upper limits
------------

When a signal is not significant, one usually quotes an upper limit: the largest signal still
compatible with the data at a given level. Gammapy provides two approaches, which answer
different questions and do not have to give the same number.

* **Frequentist (profile likelihood)**: the upper limit is the signal value at which the fit
  statistic rises by ``n_sigma_ul**2`` above its minimum, on the high signal side, the other free
  parameters being re-fitted (if ``reoptimize=True``) [Rolke2005]_. In the asymptotic regime
  (Wilks' theorem) this gives a one-sided confidence level: ``n_sigma_ul=2`` (the default) gives
  97.7%, and ``n_sigma_ul=1.645`` gives 95% [Cowan2011]_. The statement is about the procedure: it
  covers the true value in this fraction of repeated experiments.
* **Bayesian (credible limit)**: the upper limit is the quantile of the posterior distribution of
  the signal at the same level, computed with `~gammapy.estimators.FluxCollectionEstimator` and a
  `~gammapy.modeling.Sampler`. The statement is about the signal given the observed data, and it
  depends on the prior: always quote it. With a prior restricted to positive values, the limit is
  always positive.

The comparison of both on the same data is shown in the
:doc:`/tutorials/analysis-3d/non_detected_source` tutorial.

Frequentist upper limits and negative fluctuations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All frequentist estimators follow the same convention: the reference is the maximum likelihood
estimate of the signal, **even if it is negative**. This holds for
`~gammapy.stats.CashCountsStatistic` and `~gammapy.stats.WStatCountsStatistic` (used by
`~gammapy.estimators.ExcessMapEstimator`), for `~gammapy.estimators.TSMapEstimator`, and for
the fit-based estimators such as `~gammapy.estimators.FluxPointsEstimator` and
`~gammapy.estimators.LightCurveEstimator`, whose ``norm`` parameter has no lower bound by default
(see the note on negative values in :ref:`estimators`).

After a strong negative fluctuation of the background, the upper limit is therefore very low, and
can even be negative. This is a statistical choice, not a bug:

* unbounded estimates are unbiased and can be combined. Bounding each light curve bin or each
  pixel at zero would bias averages, stacked results and fits of light curves upwards. For the
  same reason, flux maps and light curves follow the same convention;
* for a single source, the signal can be restricted to the physical region by setting
  ``norm.min = 0``, as done in the :doc:`/tutorials/analysis-3d/non_detected_source` tutorial. The
  upper limit is then always positive, and conservative after a negative fluctuation. Do not do
  this for quantities that are later combined;
* to combine results, use the likelihood profiles (``stat_scan``) rather than the upper limits or
  the errors, e.g. with a `~gammapy.datasets.FluxPointsDataset` and ``stat_type="profile"``.

A very low or negative upper limit means that the data fluctuated below the background, not that
the source is strongly constrained. It should be quoted together with the expected upper limit
(the sensitivity), e.g. the median and bands of the upper limits of background-only simulations,
as shown in the :doc:`/tutorials/analysis-3d/non_detected_source` tutorial.

Feldman & Cousins
^^^^^^^^^^^^^^^^^

The unified approach of [Feldman1998]_ is an exact Neyman construction, ordered by the
likelihood ratio. It never gives empty intervals at the physical boundary, and it switches
automatically from an upper limit to a two-sided interval, which avoids choosing between them
after looking at the data ("flip-flopping", which spoils the coverage). It is not a general
answer though:

* its intervals are bounded by the physical region, so they cannot be combined (light curves,
  stacking);
* after a negative fluctuation it still gives an upper limit below the sensitivity;
* with nuisance parameters, such as an estimated background, it requires approximate extensions,
  e.g. [Rolke2005]_.

Further reading
^^^^^^^^^^^^^^^

* :doc:`/tutorials/analysis-3d/non_detected_source`: upper limit maps, differential and integral
  flux upper limits, expected limits and Bayesian credible limits;
* :doc:`/tutorials/details/parameter_ul`: confidence intervals and upper limits on any model
  parameter, from `~gammapy.modeling.Fit.confidence` and the likelihood profile.

References
----------

These are references describing the available methods:

* [LiMa1983]_,
* [Cash1979]_,
* [Stewart2009]_,
* [Akaike1974]_,
* [Hurvich1989]_,
* [Burnham2002]_,
* [Liddle2007]_,
* [Protassov2002]_,
* [Trotta2008]_,
* [Vehtari2017]_,
* [Feldman1998]_,
* [Rolke2005]_,
* [Cowan2011]_,
