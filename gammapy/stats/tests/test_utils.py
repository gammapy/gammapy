# Licensed under a 3-clause BSD style license - see LICENSE.rst
from numpy.testing import assert_allclose
from gammapy.stats.utils import (
    aic,
    aicc,
    sigma_to_ts,
    ts_to_sigma,
    sigma_to_ts_sensitivity,
    ts_to_sigma_sensitivity,
)
import pytest
from gammapy.utils.deprecation import GammapyDeprecationWarning


def test_sigma_ts_conversion():
    sigma_ref = 3
    ts_ref = 9
    df = 1
    ts = sigma_to_ts(3, df=df)
    assert_allclose(ts, ts_ref)
    sigma = ts_to_sigma(ts, df=df)
    assert_allclose(sigma, sigma_ref)

    df = 2
    ts_ref = 11.829158
    ts = sigma_to_ts(3, df=df)
    assert_allclose(ts, ts_ref)
    sigma = ts_to_sigma(ts, df=df)
    assert_allclose(sigma, sigma_ref)

    with pytest.warns(GammapyDeprecationWarning, match="ts_asimov"):
        ts_to_sigma(ts, df=df, ts_asimov=10)

    with pytest.warns(GammapyDeprecationWarning, match="n_sigma_asimov"):
        sigma_to_ts(sigma_ref, df=df, n_sigma_asimov=10)


def test_sigma_ts_sensitivity_conversion():
    sigma_ref = 3
    ts_ref = 9
    df = 1
    ts = sigma_to_ts_sensitivity(3, df=df)
    assert_allclose(ts, ts_ref)
    sigma = ts_to_sigma_sensitivity(ts, df=df)
    assert_allclose(sigma, sigma_ref)

    df = 10
    ts = sigma_to_ts_sensitivity(3, df=df)
    sigma = ts_to_sigma_sensitivity(ts, df=df)
    assert_allclose(sigma, sigma_ref)


def test_aic():
    assert_allclose(aic(stat=25.3, n_parameters=2), 29.3)
    assert_allclose(aic(stat=[25.3, 20.1], n_parameters=[2, 3]), [29.3, 26.1])


def test_aicc():
    # correction 2 k (k + 1) / (n - k - 1): 12 / 7 for k=2 and 24 / 6 for k=3
    assert_allclose(aicc(stat=25.3, n_parameters=2, n_data=10), 29.3 + 12 / 7)
    assert_allclose(
        aicc(stat=[25.3, 20.1], n_parameters=[2, 3], n_data=10),
        [29.3 + 12 / 7, 30.1],
    )

    # the correction vanishes for large samples
    assert_allclose(aicc(stat=25.3, n_parameters=2, n_data=1e9), 29.3, rtol=1e-8)


@pytest.mark.parametrize("n_data", [2, 3])
def test_aicc_too_few_data(n_data):
    with pytest.raises(ValueError, match="more data points"):
        aicc(stat=25.3, n_parameters=2, n_data=n_data)
