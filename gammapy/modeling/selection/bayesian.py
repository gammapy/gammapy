# Licensed under a 3-clause BSD style license - see LICENSE.rst
import numpy as np
from astropy.table import Table, vstack, Column
from scipy.stats import gaussian_kde
from gammapy.stats import aic
from .inference_data import inference_data_from_sampler
import logging

log = logging.getLogger(__name__)


class BayesianModelSelection:
    """Bayesian inference for a set of alternative models.

    This class automates the workflow of evaluating several alternative
    statistical models on the same datasets, extracting posterior and prior
    information, and computing predictive accuracy metrics such as WAIC and
    PSIS‑LOO. The results for each model are stored in
    `~gammapy.modeling.selection.InferenceResult` objects and
    collected into a `~gammapy.modeling.selection.BayesianModelSelectionResult`.

    The run method loops over a dictionary of candidate models, runs the sampler
    for each one, and computes summaries of parameter estimates and
    model‑comparison statistics. These summaries include log‑evidence, AIC,
    WAIC, LOO, effective degrees of freedom, and Pareto‑k diagnostics.
    Progress, parameter tables, and statistical summaries are emitted using
    the Python logging system at the ``INFO`` level.


    Parameters
    ----------
    sampler : `~gammapy.modeling.Sampler`
        Sampler instance specifying the backend and options.
    posterior_downsample_factor : int, optional
        Factor to downsample posterior samples for efficiency.
        Default is 4.
    n_prior_samples : int, optional
        Number of prior samples to display on the results. If None, no prior samples are added.
        Default is 1000.

    """

    def __init__(self, sampler, posterior_downsample_factor=4, n_prior_samples=1000):
        self.sampler = sampler
        self.posterior_downsample_factor = posterior_downsample_factor
        self.n_prior_samples = n_prior_samples

    def run(self, datasets, alternative_models):
        """Run Bayesian inference for a set of alternative models.

        Parameters
        ----------
        datasets : `~gammapy.datasets.Datasets`
            The datasets on which to perform the model fitting.
        alternative_models : dict
            Dictionary of model names and corresponding `Models` objects.

        Returns
        -------
        result : `BayesianModelSelectionResult`
            Object containing the results of the model comparisons.
        """
        results = {}
        for models_name, models in alternative_models.items():
            log.info(f"Evaluating {models_name}")
            datasets.models = models
            sampler_results = self.sampler.run(datasets)
            results[models_name] = InferenceResult(
                models_name,
                sampler_results,
                datasets,
                self.posterior_downsample_factor,
                self.n_prior_samples,
            )

            table = results[models_name].parameters_table()
            table_str = "\n".join(table.pformat(max_lines=-1, max_width=-1))
            log.info("Parameter table for %s:\n%s", models_name, table_str)
            log.info(results[models_name])
        return BayesianModelSelectionResult(results)


class BayesianModelSelectionResult:
    """Container for results of multiple Bayesian model sampling.

    Provides utilities to compare models and compute differences
    in statistical metrics.

    Parameters
    ----------
    results_dict : dict
        Dictionary of InferenceResult objects with key matching model name.
    """

    def __init__(self, results_dict):
        self._results_dict = results_dict

    @property
    def models_names(self):
        return list(self._results_dict.keys())

    def __getitem__(self, key):
        return self._results_dict[key]

    def stats_table(self, format=".3f"):
        """Statistics summary table for all models.

        This table contains a set of information criteria and diagnostics used to
        evaluate and compare statistical models. The columns are defined as follows:

        * Model (prior) : the model identifier, including its prior specification.
        * -2logz : negative twice the log Bayesian evidence.
        * -2logl : negative twice the maximum log-likelihood.
        * AIC : Akaike Information Criterion.
        * elpd : expected log predictive density estimated via LOO-CV.
        * dof : estimated number of effective degrees of freedom.
        * eff. dof : effective number of parameters computed from LOO.
        * logz error : uncertainty on the log Bayesian evidence.
        * elpd error : standard error of the LOO-based ELPD estimate.
        * good Pareto k fraction : fraction of pixels with Pareto k ≤ 0.7,
          indicating reliable LOO estimates.

        Parameters
        ----------
        format : str, optional
            Format string for numerical columns
            Default is ".3f"

        Returns
        -------
        table : `~astropy.table.Table`
            Table with statistics for each model.
        """
        tables = []
        for results in self._results_dict.values():
            tables.append(results.stats_table(format=format))
        return vstack(tables)

    def stats_difference_table(self, reference_models_name):
        """Compute difference in statistics relative to a reference model.

        This table contains a set of information criteria and diagnostics used to
        evaluate and compare statistical models. The columns are defined as follows:

        * Model (prior) : the model identifier, including its prior specification.
        * -2logz : negative twice the log Bayesian evidence.
        * -2logl : negative twice the maximum log-likelihood.
        * AIC : Akaike Information Criterion.
        * elpd : expected log predictive density estimated via LOO-CV.
        * dof : estimated number of effective degrees of freedom.
        * eff. dof : effective number of parameters computed from LOO.

        Parameters
        ----------
        reference_models_name : str
            Name of the model to use as reference (H0).

        Returns
        -------
        table : `~astropy.table.Table`
            Table with differences in statistics (H0 - H1).
        """
        table = self.stats_table()
        idx = np.nonzero(table["Model (prior)"] == reference_models_name)[0][0]
        diff = Table()
        for col in table.colnames:
            if table[col].dtype.kind in "iuf":  # numeric types only
                diff[col] = table[col][idx] - table[col]
            else:
                label = [
                    f"H0: {table[col][idx]} - H1: {table[col][k]}"
                    for k in range(len(table))
                ]
                diff[col] = Column(label)
        for col in [
            "logz error",
            "elpd error",
            "good Pareto k fraction",
        ]:
            diff.remove_column(col)
        diff.remove_row(idx)
        return diff

    @property
    def elpds(self):
        """Expected log predictive density using PSIS-LOO-CV."""
        return {
            model_name: results.elpd
            for model_name, results in self._results_dict.items()
        }

    def compare(self, **kwargs):
        """Compare models using ArviZ's model comparison utilities.

        This method extracts the LOO-CV expected log predictive densities (ELPDs)
        from each model result and passes them to `arviz.compare` for statistical
        comparison. By default, the method is set to 'BB-pseudo-BMA' which performs
        a Bayesian bootstrap to compute standard errors, and weights.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments passed to `arviz.compare`.

        Returns
        -------
        comparison : `~pandas.DataFrame`
            A data frame with model comparison metrics such as ELPD differences,
            standard errors, and weights.
        """
        import arviz as az

        kwargs.setdefault("method", "BB-pseudo-BMA")
        return az.compare(self.elpds, **kwargs)

    def prior_sensitivity_table(self):
        """Display prior and likelihood sensitivity table computed from power scaling for each model."""
        blocks = []

        for name in self.models_names:
            df = self[name].prior_sensitivity_table()
            header = f"Prior sensitivity for model: {name}"
            blocks.append(header)
            blocks.append(df.to_string())

        return "\n\n".join(blocks)


class InferenceResult:
    """Container for the results of a Bayesian model sampling.

    Stores the sampler output, inference data, and computed statistics
    for a given model.

    Parameters
    ----------
    models_name : str
        Name of the model.
    sampler_results : `SamplerResult`
        Output from the sampler run.
    datasets : `Datasets`
        The datasets used for the sampling.
    posterior_downsample_factor : int, optional
        Factor to reduce posterior samples for efficiency. Default is 4.
    n_prior_samples : int, optional
        Number of prior samples to display on the results. If None, no prior samples are added.
        Default is 1000.
    """

    def __init__(
        self,
        models_name,
        sampler_results,
        datasets,
        posterior_downsample_factor=4,
        n_prior_samples=1000,
    ):
        import arviz as az

        self._models_name = models_name
        self._models = sampler_results.models
        self._sampler_results = sampler_results.sampler_results

        if posterior_downsample_factor > 1:
            n_samples_redu = int(
                np.sum(self.sampler_results["weighted_samples"]["weights"] > 0)
                / posterior_downsample_factor
            )
        else:
            n_samples_redu = None
        self._inference_data = inference_data_from_sampler(
            sampler_results,
            datasets,
            n_posterior_samples=n_samples_redu,
            n_prior_samples=n_prior_samples,
        )
        self._parameters_table = compute_parameters_values(
            self._inference_data, sampler_results, group_name="posterior"
        )
        if n_prior_samples is not None:
            self._parameters_table_prior = compute_parameters_values(
                self._inference_data, sampler_results, group_name="prior"
            )
        self._elpd = az.loo(self._inference_data)

    @property
    def models(self):
        return self._models

    @property
    def models_name(self):
        return self._models_name

    @property
    def sampler_results(self):
        """Sampler results dictionary."""
        return self._sampler_results

    @property
    def inference_data(self):
        """`xarray.DataTree` object with unweighted posterior samples."""
        return self._inference_data

    @property
    def dof(self):
        """Number of free unique parameters (degrees of freedom)."""
        return len(self.models.parameters.free_unique_parameters)

    @property
    def logz(self):
        """Log-evidence (logZ) from the sampler."""
        return self.sampler_results["logz"]

    @property
    def logz_err(self):
        """Uncertainty on the log-evidence."""
        return self.sampler_results["logzerr"]

    @property
    def logl(self):
        """Maximum log-likelihood value."""
        return self.sampler_results["maximum_likelihood"]["logl"]

    @property
    def aic(self):
        """Akaike Information Criterion (AIC) of the maximum likelihood sample.

        It is the frequentist AIC (see `~gammapy.stats.aic`) of the likelihood
        alone: it does not account for the priors. It is meaningful only if the
        support of the priors contains the maximum likelihood, and it is an
        upper bound of the AIC of the maximum likelihood fit.
        """
        return aic(stat=-2 * self.logl, n_parameters=self.dof)

    @property
    def elpd(self):
        """Expected log predictive density using PSIS-LOO-CV."""
        return self._elpd

    @property
    def loo_good_pareto_k_fraction(self):
        """Fraction of PSIS-LOO-CV points with good Pareto k diagnostics.

        Returns
        -------
        fraction : float
            Fraction of points with Pareto k < threshold.
        """
        return np.sum(self.elpd.pareto_k < self.elpd.good_k) / len(self.elpd.pareto_k)

    def parameters_table(self, group="posterior"):
        """Summary table of parameter estimates.

        Parameters
        ----------
        group : {"posterior", "prior"}, optional
            Which group to summarize.

        Returns
        -------
        table : `~astropy.table.Table`
            Table with mean, median, mode, and value at the max-likelihood.
        """
        if group == "posterior":
            return self._parameters_table
        elif group == "prior":
            return self._parameters_table_prior

    def stats_table(self, format=".3f"):
        """Statistics summary table for all models.

        This table contains a set of information criteria and diagnostics used to
        evaluate and compare statistical models. The columns are defined as follows:

        * Model (prior) : the model identifier, including its prior specification.
        * -2logz : negative twice the log Bayesian evidence.
        * -2logl : negative twice the maximum log-likelihood.
        * AIC : Akaike Information Criterion.
        * elpd : expected log predictive density estimated via LOO-CV.
        * dof : estimated number of effective degrees of freedom.
        * eff. dof : effective number of parameters computed from LOO-CV.
        * logz error : uncertainty on the log Bayesian evidence.
        * elpd error : standard error of the LOO-based ELPD estimate.
        * good Pareto k fraction : fraction of pixels with Pareto k ≤ 0.7,
          indicating reliable LOO estimates.


        Parameters
        ----------
        format : str, optional
            Format string for numerical columns
            Default is ".3f"

        Returns
        -------
        table : `~astropy.table.Table`
            Table with statistics for each model.
        """
        values = [
            [f"{self.models_name}"],
            [-2 * self.logz],
            [-2 * self.logl],
            [self.aic],
            [-2 * self.elpd.elpd],
            [self.dof],
            [self.elpd.p],
            [2 * self.logz_err],
            [2 * self.elpd.se],
            [self.loo_good_pareto_k_fraction],
        ]
        names = (
            "Model (prior)",
            "-2logz",
            "-2logl",
            "AIC",
            "elpd",
            "dof",
            "eff. dof",
            "logz error",
            "elpd error",
            "good Pareto k fraction",
        )
        table = Table(values, names=names)
        for name in names[1:]:
            table[name].format = format
        return table

    def prior_sensitivity_table(self):
        """Prior and likelihood sensitivity table computed from power scaling."""
        from arviz_stats import psense_summary

        return psense_summary(self.inference_data)

    @property
    def priors(self):
        """Dictionary of random variable objects used to generate the prior."""
        return {
            p.name: p.prior._random_variable
            for p in self.models.parameters.free_unique_parameters
        }

    def __str__(self):
        s = "Statistics summary in deviance scale : -2log(score)\n"
        s += "A lower deviance corresponds to a model with better predictive accuracy. \n"
        s += f"-2log(Z)  : {-2 * self.logz}" + " +/- " + f"{2 * self.logz_err}" + "\n"
        s += f"-2log(L)  : {-2 * self.logl}" + "\n"
        s += f"AIC       : {self.aic}, dof {self.dof}" + "\n"
        s += (
            f"elpd  : {-2 * self.elpd.elpd},"
            + "+/-"
            + f"{2 * self.elpd.se}, effective dof {self.elpd.p}"
            + "\n"
        )
        return s


def compute_parameters_values(inference_data, results, group_name="posterior"):
    """Compute summary statistics for model parameters from an InferenceData object.

    This function calculates the mean, median, mode, and (if available) the
    value at the maximum likelihood for each parameter in the specified group
    (posterior or prior). The mode is estimated using a Gaussian KDE.

    Parameters
    ----------
    inference_data : `xarray.DataTree`
        The inference data object containing posterior or prior samples.
    results : `SamplerResult`
        The sampler result object containing maximum likelihood estimates.
    group_name : str, optional
        The group to extract parameters from. Can be "posterior" or "prior".

    Returns
    -------
    summary_table : `~astropy.table.Table`
        Table summarizing the mean, median, mode, and value at maximum likelihood
        (if available) for each parameter.
    """
    group = getattr(inference_data, group_name)
    maximum_likelihood = results.sampler_results["maximum_likelihood"]
    param_names = []
    means = []
    medians = []
    modes = []
    maxlnl = []
    # Iterate over each parameter
    for k, var in enumerate(group.data_vars):
        samples = group[var].values.flatten()
        param_names.append(var)
        means.append(np.mean(samples))
        medians.append(np.median(samples))
        if group_name == "posterior":
            maxlnl.append(maximum_likelihood["point"][k])
        else:
            maxlnl.append(None)
        # Estimate mode using KDE
        kde = gaussian_kde(samples)
        x_vals = np.linspace(np.min(samples), np.max(samples), 1000)
        mode_val = x_vals[np.argmax(kde(x_vals))]
        modes.append(mode_val)

    summary_table = Table(
        [param_names, means, medians, modes, maxlnl],
        names=("parameter", "mean", "median", "mode", "value at max ln(L)"),
    )

    return summary_table
