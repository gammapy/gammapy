# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from gammapy.astro.population.velocity import (
    FaucherKaspi2006VelocityBimodal,
    FaucherKaspi2006VelocityMaxwellian,
    Paczynski1990Velocity,
)

test_cases = [
    {
        "class": FaucherKaspi2006VelocityMaxwellian,
        "x": [1, 10],
        "y": [4.28745276e-08, 4.28443169e-06],
    },
    {
        "class": FaucherKaspi2006VelocityBimodal,
        "x": [1, 10],
        "y": [1.754811e-07, 1.751425e-05],
    },
    {"class": Paczynski1990Velocity, "x": [1, 10], "y": [0.00227363, 0.00227219]},
]


@pytest.mark.parametrize("case", test_cases, ids=lambda _: _["class"].__name__)
def test_velocity_model(case):
    model = case["class"]()
    y = model(case["x"])
    assert_allclose(y, case["y"], rtol=1e-5)


@pytest.mark.parametrize("case", test_cases, ids=lambda _: _["class"].__name__)
def test_velocity_model_amplitude(case):
    model = case["class"](amplitude=3)
    integral = quad(model, 0, np.inf)[0]
    assert_allclose(integral, 3, rtol=1e-6)
