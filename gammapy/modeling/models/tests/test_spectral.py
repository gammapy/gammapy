# Licensed under a 3-clause BSD style license - see LICENSE.rst
import operator
import logging
import pytest
import numpy as np
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.table import Table
from astropy.io import fits
import matplotlib.pyplot as plt
from gammapy.maps import MapAxis, RegionNDMap
from gammapy.modeling.models import (
    integrate_spectrum,
    SPECTRAL_MODEL_REGISTRY,
    BrokenPowerLawSpectralModel,
    CompoundSpectralModel,
    ConstantSpectralModel,
    EBLAbsorptionNormSpectralModel,
    ExpCutoffPowerLaw3FGLSpectralModel,
    ExpCutoffPowerLawNormSpectralModel,
    ExpCutoffPowerLawSpectralModel,
    GaussianSpectralModel,
    LogParabolaNormSpectralModel,
    LogParabolaSpectralModel,
    LogParabola2SpectralModel,
    Model,
    Models,
    NaimaSpectralModel,
    PiecewiseNormSpectralModel,
    PowerLaw2SpectralModel,
    PowerLawNormSpectralModel,
    PowerLawSpectralModel,
    SkyModel,
    SmoothBrokenPowerLawSpectralModel,
    SuperExpCutoffPowerLaw4FGLDR3SpectralModel,
    SuperExpCutoffPowerLaw4FGLSpectralModel,
    TemplateNDSpectralModel,
    TemplateSpectralModel,
)
from gammapy.utils.compat import COPY_IF_NEEDED
from gammapy.utils.scripts import make_path
from gammapy.utils.testing import (
    assert_quantity_allclose,
    mpl_plot_check,
    requires_data,
    requires_dependency,
)


def table_model():
    energy = MapAxis.from_energy_bounds(0.1 * u.TeV, 100 * u.TeV, 1000).center

    model = PowerLawSpectralModel(
        index=2.3, amplitude="4 cm-2 s-1 TeV-1", reference="1 TeV"
    )
    dnde = model(energy)

    return TemplateSpectralModel(energy, dnde)


TEST_MODELS = [
    dict(
        name="constant",
        model=ConstantSpectralModel(const=4 / u.cm**2 / u.s / u.TeV),
        val_at_2TeV=u.Quantity(4, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(35.9999999999999, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(198.00000000000006, "TeV cm-2 s-1"),
    ),
    dict(
        name="powerlaw",
        model=PowerLawSpectralModel(
            index=2.3 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
        ),
        val_at_2TeV=u.Quantity(4 * 2.0 ** (-2.3), "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(2.9227116204223784, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(6.650836884969039, "TeV cm-2 s-1"),
    ),
    dict(
        name="powerlaw",
        model=PowerLawSpectralModel(
            index=2 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
        ),
        val_at_2TeV=u.Quantity(1.0, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(3.6, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(9.210340371976184, "TeV cm-2 s-1"),
    ),
    dict(
        name="norm-powerlaw",
        model=PowerLawNormSpectralModel(
            tilt=2 * u.Unit(""),
            norm=4.0 * u.Unit(""),
            reference=1 * u.TeV,
        ),
        val_at_2TeV=u.Quantity(1.0, ""),
        integral_1_10TeV=u.Quantity(3.6, "TeV"),
        eflux_1_10TeV=u.Quantity(9.210340371976184, "TeV2"),
    ),
    dict(
        name="powerlaw2",
        model=PowerLaw2SpectralModel(
            amplitude=u.Quantity(2.9227116204223784, "cm-2 s-1"),
            index=2.3 * u.Unit(""),
            emin=1 * u.TeV,
            emax=10 * u.TeV,
        ),
        val_at_2TeV=u.Quantity(4 * 2.0 ** (-2.3), "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(2.9227116204223784, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(6.650836884969039, "TeV cm-2 s-1"),
    ),
    dict(
        name="ecpl",
        model=ExpCutoffPowerLawSpectralModel(
            index=1.6 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            lambda_=0.1 / u.TeV,
        ),
        val_at_2TeV=u.Quantity(1.080321705479446, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(3.765838739678921, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(9.901735870666526, "TeV cm-2 s-1"),
        e_peak=4 * u.TeV,
    ),
    dict(
        name="norm-ecpl",
        model=ExpCutoffPowerLawNormSpectralModel(
            index=1.6 * u.Unit(""),
            norm=4 * u.Unit(""),
            reference=1 * u.TeV,
            lambda_=0.1 / u.TeV,
        ),
        val_at_2TeV=u.Quantity(1.080321705479446, ""),
        integral_1_10TeV=u.Quantity(3.765838739678921, "TeV"),
        eflux_1_10TeV=u.Quantity(9.901735870666526, "TeV2"),
    ),
    dict(
        name="ecpl_3fgl",
        model=ExpCutoffPowerLaw3FGLSpectralModel(
            index=2.3 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            ecut=10 * u.TeV,
        ),
        val_at_2TeV=u.Quantity(0.7349563611124971, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(2.6034046173089, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(5.340285560055799, "TeV cm-2 s-1"),
    ),
    dict(
        name="plsec_4fgl_dr1",
        model=SuperExpCutoffPowerLaw4FGLSpectralModel(
            index_1=1.5,
            index_2=2,
            amplitude=1 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            expfactor=1e-14,
        ),
        val_at_2TeV=u.Quantity(0.3431043087721737, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(1.2125247, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(3.38072082, "TeV cm-2 s-1"),
    ),
    dict(
        name="plsec_4fgl",
        model=SuperExpCutoffPowerLaw4FGLDR3SpectralModel(
            index_1=1.5,
            index_2=2,
            amplitude=1 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            expfactor=1e-2,
        ),
        val_at_2TeV=u.Quantity(0.35212994, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(1.328499, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(4.067067, "TeV cm-2 s-1"),
        e_peak=10.0498756 * u.TeV,
    ),
    dict(
        name="logpar",
        model=LogParabolaSpectralModel(
            alpha=2.3 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            beta=0.5 * u.Unit(""),
        ),
        val_at_2TeV=u.Quantity(0.6387956571420305, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(2.255689748270628, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(3.9586515834989267, "TeV cm-2 s-1"),
        e_peak=0.74082 * u.TeV,
    ),
    dict(
        name="norm-logpar",
        model=LogParabolaNormSpectralModel(
            alpha=2.3 * u.Unit(""),
            norm=4 * u.Unit(""),
            reference=1 * u.TeV,
            beta=0.5 * u.Unit(""),
        ),
        val_at_2TeV=u.Quantity(0.6387956571420305, ""),
        integral_1_10TeV=u.Quantity(2.255689748270628, "TeV"),
        eflux_1_10TeV=u.Quantity(3.9586515834989267, "TeV2"),
    ),
    dict(
        name="logpar10",
        model=LogParabolaSpectralModel.from_log10(
            alpha=2.3 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            beta=1.151292546497023 * u.Unit(""),
        ),
        val_at_2TeV=u.Quantity(0.6387956571420305, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(2.255689748270628, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(3.9586515834989267, "TeV cm-2 s-1"),
        e_peak=0.74082 * u.TeV,
    ),
    dict(
        name="powerlaw_index1",
        model=PowerLawSpectralModel(
            index=1 * u.Unit(""),
            amplitude=2 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
        ),
        val_at_2TeV=u.Quantity(1.0, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(4.605170185, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(18.0, "TeV cm-2 s-1"),
    ),
    dict(
        name="ecpl_2",
        model=ExpCutoffPowerLawSpectralModel(
            index=2.0 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            lambda_=0.1 / u.TeV,
        ),
        val_at_2TeV=u.Quantity(0.81873075, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(2.83075297, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(6.41406327, "TeV cm-2 s-1"),
        e_peak=np.nan * u.TeV,
    ),
    dict(
        name="GaussianSpectralModel",
        model=GaussianSpectralModel(
            amplitude=4 / u.cm**2 / u.s, mean=2 * u.TeV, sigma=0.2 * u.TeV
        ),
        val_at_2TeV=u.Quantity(7.978845608028654, "cm-2 s-1 TeV-1"),
        val_at_3TeV=u.Quantity(2.973439029468601e-05, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(3.9999988533937123, "cm-2 s-1"),
        integral_infinity=u.Quantity(4, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(7.999998896163037, "TeV cm-2 s-1"),
    ),
    dict(
        name="ecpl",
        model=ExpCutoffPowerLawSpectralModel(
            index=1.8 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            lambda_=0.1 / u.TeV,
            alpha=0.8,
        ),
        val_at_2TeV=u.Quantity(0.871694294554192, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(3.026342, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(7.38652453, "TeV cm-2 s-1"),
        e_peak=1.7677669529663684 * u.TeV,
    ),
    dict(
        name="bpl",
        model=BrokenPowerLawSpectralModel(
            index1=1.5 * u.Unit(""),
            index2=2.5 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            ebreak=0.5 * u.TeV,
        ),
        val_at_2TeV=u.Quantity(0.125, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(0.45649740094103286, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(0.9669999668731384, "TeV cm-2 s-1"),
    ),
    dict(
        name="sbpl",
        model=SmoothBrokenPowerLawSpectralModel(
            index1=1.5 * u.Unit(""),
            index2=2.5 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            ebreak=0.5 * u.TeV,
            reference=1 * u.TeV,
            beta=1,
        ),
        val_at_2TeV=u.Quantity(0.28284271247461906, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(0.9956923907948155, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(2.2372256145972207, "TeV cm-2 s-1"),
    ),
    dict(
        name="sbpl-hard",
        model=SmoothBrokenPowerLawSpectralModel(
            index1=2.5 * u.Unit(""),
            index2=1.5 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            ebreak=0.5 * u.TeV,
            reference=1 * u.TeV,
            beta=1,
        ),
        val_at_2TeV=u.Quantity(3.5355339059327378, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(13.522782989735022, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(40.06681812966845, "TeV cm-2 s-1"),
    ),
    dict(
        name="pbpl",
        model=PiecewiseNormSpectralModel(
            energy=[1, 3, 7, 10] * u.TeV,
            norms=[1, 5, 3, 0.5] * u.Unit(""),
        ),
        val_at_2TeV=u.Quantity(2.76058404, ""),
        integral_1_10TeV=u.Quantity(24.758255, "TeV"),
        eflux_1_10TeV=u.Quantity(117.745068, "TeV2"),
    ),
    dict(
        name="pbpllin",
        model=PiecewiseNormSpectralModel(
            energy=[1, 3, 7, 10] * u.TeV,
            norms=[1, 5, 3, 0.5] * u.Unit(""),
            interp="lin",
        ),
        val_at_2TeV=u.Quantity(3.0, ""),
        integral_1_10TeV=u.Quantity(27.24066846, "TeV"),
        eflux_1_10TeV=u.Quantity(133.34487, "TeV2"),
    ),
    dict(
        name="logpar2",
        model=LogParabola2SpectralModel.from_log10(
            alpha=2.3 * u.Unit(""),
            amplitude=4 / u.cm**2 / u.s / u.TeV,
            reference=1 * u.TeV,
            beta=1.151292546497023 * u.Unit(""),
            escale=10 * u.TeV,
        ),
        val_at_2TeV=u.Quantity(1.418847, "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(4.397409, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(10.505849, "TeV cm-2 s-1"),
        e_peak=2.342673 * u.TeV,
    ),
]

# Add compound models

TEST_MODELS.append(
    dict(
        name="compound6",
        model=TEST_MODELS[0]["model"] + u.Quantity(4, "cm-2 s-1 TeV-1"),
        val_at_2TeV=TEST_MODELS[0]["val_at_2TeV"] * 2,
        integral_1_10TeV=TEST_MODELS[0]["integral_1_10TeV"] * 2,
        eflux_1_10TeV=TEST_MODELS[0]["eflux_1_10TeV"] * 2,
    )
)

TEST_MODELS.append(
    dict(
        name="compound3",
        model=TEST_MODELS[1]["model"] + TEST_MODELS[1]["model"],
        val_at_2TeV=TEST_MODELS[1]["val_at_2TeV"] * 2,
        integral_1_10TeV=TEST_MODELS[1]["integral_1_10TeV"] * 2,
        eflux_1_10TeV=TEST_MODELS[1]["eflux_1_10TeV"] * 2,
    )
)


TEST_MODELS.append(
    dict(
        name="table_model",
        model=table_model(),
        # Values took from power law expectation
        val_at_2TeV=u.Quantity(4 * 2.0 ** (-2.3), "cm-2 s-1 TeV-1"),
        integral_1_10TeV=u.Quantity(2.9227116204223784, "cm-2 s-1"),
        eflux_1_10TeV=u.Quantity(6.650836884969039, "TeV cm-2 s-1"),
    )
)


@requires_dependency("scipy")
@pytest.mark.parametrize("spectrum", TEST_MODELS, ids=lambda _: _["name"])
def test_models(spectrum):
    model = spectrum["model"]

    for p in model.parameters:
        assert p.type == "spectral"

    energy = 2 * u.TeV
    value = model(energy)
    energies = [2, 3] * u.TeV
    values = model(energies)
    assert_quantity_allclose(value, spectrum["val_at_2TeV"], rtol=1e-7)
    if "val_at_3TeV" in spectrum:
        energy = 3 * u.TeV
        value = model(energy)
        assert_quantity_allclose(value, spectrum["val_at_3TeV"], rtol=1e-7)

    energy_min = 1 * u.TeV
    energy_max = 10 * u.TeV
    assert_quantity_allclose(
        model.integral(energy_min=energy_min, energy_max=energy_max),
        spectrum["integral_1_10TeV"],
        rtol=1e-5,
    )
    assert_quantity_allclose(
        model.energy_flux(energy_min=energy_min, energy_max=energy_max),
        spectrum["eflux_1_10TeV"],
        rtol=1e-5,
    )

    if "e_peak" in spectrum:
        assert_quantity_allclose(model.e_peak, spectrum["e_peak"], rtol=1e-2)

    # inverse for ConstantSpectralModel is irrelevant.
    # inverse for Gaussian and PiecewiseNormSpectralModel have a degeneracy
    if not (
        isinstance(model, ConstantSpectralModel)
        or spectrum["name"] == "compound6"
        or spectrum["name"] == "GaussianSpectralModel"
        or "pbpl" in spectrum["name"]
    ):
        assert_quantity_allclose(model.inverse(value), energy, rtol=0.01)
        inverse = model.inverse_all(values)
        for ke, ener in enumerate(energies):
            assert_quantity_allclose(inverse[ke], energies[ke], rtol=0.01)

    if "integral_infinity" in spectrum:
        energy_min = 0 * u.TeV
        energy_max = 10000 * u.TeV
        assert_quantity_allclose(
            model.integral(energy_min=energy_min, energy_max=energy_max),
            spectrum["integral_infinity"],
        )

    model.to_dict()

    assert "" in str(model)

    # check that an array evaluation works (otherwise e.g. plotting raises an error)
    e_array = [2, 10, 20] * u.TeV
    e_array = e_array[:, np.newaxis, np.newaxis]
    val = model(e_array)
    assert val.shape == e_array.shape
    assert_quantity_allclose(val[0], spectrum["val_at_2TeV"])


@requires_dependency("scipy")
@pytest.mark.parametrize("spectrum", TEST_MODELS, ids=lambda _: _["name"])
def test_plot_error(spectrum):
    with mpl_plot_check():
        if len(spectrum["model"].parameters) == 0:
            with pytest.raises(NotImplementedError):
                spectrum["model"].plot_error((1 * u.TeV, 10 * u.TeV))
        else:
            spectrum["model"].plot_error((1 * u.TeV, 10 * u.TeV))


def test_evaluate():
    for m in TEST_MODELS:
        model = m["model"]
        energies = [1e-12, 1e-6, 1e-2, 1, 1e2, 1e4] * u.TeV
        parameters = model.parameters
        par_list = [p.quantity for p in parameters]
        result_eval = model.evaluate(energies, *par_list)

        result_call = model(energies)
        assert_quantity_allclose(result_eval, result_call)


def test_model_unit():
    pwl = PowerLawSpectralModel()
    value = pwl(500 * u.MeV)
    assert value.unit == "cm-2 s-1 TeV-1"


def test_model_plot():
    pwl = PowerLawSpectralModel(
        amplitude=1e-12 * u.Unit("TeV-1 cm-2 s-1"), reference=1 * u.Unit("TeV"), index=2
    )
    pwl.amplitude.error = 0.1e-12 * u.Unit("TeV-1 cm-2 s-1")
    energy_axis = MapAxis.from_energy_bounds(1 * u.TeV, 10 * u.TeV, 100)

    with mpl_plot_check():
        pwl.plot((1 * u.TeV, 10 * u.TeV))

    with mpl_plot_check():
        pwl.plot_error((1 * u.TeV, 10 * u.TeV))

    with mpl_plot_check():
        pwl.plot([0.08, 20] * u.TeV)

    with mpl_plot_check():
        pwl.plot_error([0.08, 20] * u.TeV)

    with mpl_plot_check():
        pwl.plot([0.08 * u.TeV, 20 * u.TeV])

    with mpl_plot_check():
        pwl.plot_error([0.08 * u.TeV, 20 * u.TeV])

    with mpl_plot_check():
        pwl.plot(energy_bounds=energy_axis)

    with mpl_plot_check():
        pwl.plot_error(energy_bounds=energy_axis)


def test_model_plot_sed_type():
    pwl = PowerLawSpectralModel(
        amplitude=1e-12 * u.Unit("TeV-1 cm-2 s-1"), reference=1 * u.Unit("TeV"), index=2
    )
    pwl.amplitude.error = 0.1e-12 * u.Unit("TeV-1 cm-2 s-1")

    with mpl_plot_check():
        ax1 = pwl.plot((1 * u.TeV, 100 * u.TeV), sed_type="dnde")
        ax2 = pwl.plot_error((1 * u.TeV, 100 * u.TeV), sed_type="dnde")
        assert ax1.yaxis.units == u.Unit("1 / (s cm2 TeV)")
        assert ax1.axes.axes.get_ylabel().split()[0] == "dnde"
        assert ax2.yaxis.units == u.Unit("1 / (s cm2 TeV)")
        assert ax2.axes.axes.get_ylabel().split()[0] == "dnde"

    with mpl_plot_check():
        ax1 = pwl.plot((1 * u.TeV, 100 * u.TeV), sed_type="e2dnde")
        ax2 = pwl.plot_error((1 * u.TeV, 100 * u.TeV), sed_type="e2dnde")
        assert ax1.yaxis.units == u.Unit("erg / (cm2 s)")
        assert ax1.axes.axes.get_ylabel().split()[0] == "e2dnde"
        assert ax2.yaxis.units == u.Unit("erg / (cm2 s)")
        assert ax2.axes.axes.get_ylabel().split()[0] == "e2dnde"

    with mpl_plot_check():
        ax1 = pwl.plot((1 * u.TeV, 100 * u.TeV), sed_type="flux")
        ax2 = pwl.plot_error((1 * u.TeV, 100 * u.TeV), sed_type="flux")
        assert ax1.yaxis.units == u.Unit("1 / (s cm2)")
        assert ax1.axes.axes.get_ylabel().split()[0] == "flux"
        assert ax2.yaxis.units == u.Unit("1 / (s cm2)")
        assert ax2.axes.axes.get_ylabel().split()[0] == "flux"

    with mpl_plot_check():
        ax1 = pwl.plot((1 * u.TeV, 100 * u.TeV), sed_type="eflux")
        ax2 = pwl.plot_error((1 * u.TeV, 100 * u.TeV), sed_type="eflux")
        assert ax1.yaxis.units == u.Unit("erg / (cm2 s)")
        assert ax1.axes.axes.get_ylabel().split()[0] == "eflux"
        assert ax2.yaxis.units == u.Unit("erg / (cm2 s)")
        assert ax2.axes.axes.get_ylabel().split()[0] == "eflux"


def test_to_from_dict():
    spectrum = TEST_MODELS[1]
    model = spectrum["model"]

    model_dict = model.to_dict()
    # Here we reverse the order of parameters list to ensure assignment is correct
    model_dict["spectral"]["parameters"].reverse()

    model_class = SPECTRAL_MODEL_REGISTRY.get_cls(model_dict["spectral"]["type"])
    new_model = model_class.from_dict(model_dict)

    assert isinstance(new_model, PowerLawSpectralModel)

    actual = [par.value for par in new_model.parameters]
    desired = [par.value for par in model.parameters]
    assert_quantity_allclose(actual, desired)

    actual = [par.frozen for par in new_model.parameters]
    desired = [par.frozen for par in model.parameters]
    assert_allclose(actual, desired)

    new_model = Model.from_dict(model_dict)

    assert isinstance(new_model, PowerLawSpectralModel)

    actual = [par.value for par in new_model.parameters]
    desired = [par.value for par in model.parameters]
    assert_quantity_allclose(actual, desired)

    actual = [par.frozen for par in new_model.parameters]
    desired = [par.frozen for par in model.parameters]
    assert_allclose(actual, desired)


def test_to_from_dict_partial_input(caplog):
    spectrum = TEST_MODELS[1]
    model = spectrum["model"]

    model_dict = model.to_dict()
    # Here we remove the reference energy
    model_dict["spectral"]["parameters"].remove(model_dict["spectral"]["parameters"][2])

    model_class = SPECTRAL_MODEL_REGISTRY.get_cls(model_dict["spectral"]["type"])
    new_model = model_class.from_dict(model_dict)

    assert isinstance(new_model, PowerLawSpectralModel)

    actual = [par.value for par in new_model.parameters]
    desired = [par.value for par in model.parameters]
    assert_quantity_allclose(actual, desired)

    actual = [par.frozen for par in new_model.parameters]
    desired = [par.frozen for par in model.parameters]
    assert_allclose(actual, desired)
    assert "WARNING" in [_.levelname for _ in caplog.records]
    assert (
        "Parameter 'reference' not defined in YAML file. Using default value: 1.0 TeV"
        in [_.message for _ in caplog.records]
    )


def test_to_from_dict_compound():
    spectrum = TEST_MODELS[-3]
    model = spectrum["model"]
    assert spectrum["name"] == "compound6"
    model_dict = model.to_dict()
    assert model_dict["spectral"]["operator"] == "add"
    model_class = SPECTRAL_MODEL_REGISTRY.get_cls(model_dict["spectral"]["type"])
    new_model = model_class.from_dict(model_dict)

    assert isinstance(new_model, CompoundSpectralModel)

    actual = [par.value for par in new_model.parameters]
    desired = [par.value for par in model.parameters]
    assert_quantity_allclose(actual, desired)


def test_to_from_dict_piecewise_lin():
    spectrum = TEST_MODELS[-5]
    model = spectrum["model"]
    assert spectrum["name"] == "pbpllin"
    model_dict = model.to_dict()
    assert model_dict["spectral"]["interp"] == "lin"
    model_class = SPECTRAL_MODEL_REGISTRY.get_cls(model_dict["spectral"]["type"])
    new_model = model_class.from_dict(model_dict)
    assert isinstance(new_model, PiecewiseNormSpectralModel)
    actual = [par.value for par in new_model.parameters]
    desired = [par.value for par in model.parameters]
    assert_quantity_allclose(actual, desired)
    assert new_model._interp == model._interp

    model_dict["spectral"].pop("interp")
    new_model_default = model_class.from_dict(model_dict)
    assert isinstance(new_model_default, PiecewiseNormSpectralModel)
    assert new_model_default._interp == "log"


def test_to_from_dict_piecewise():
    spectrum = TEST_MODELS[-6]
    model = spectrum["model"]
    assert spectrum["name"] == "pbpl"
    model_dict = model.to_dict()
    assert model_dict["spectral"]["interp"] == "log"
    model_class = SPECTRAL_MODEL_REGISTRY.get_cls(model_dict["spectral"]["type"])
    new_model = model_class.from_dict(model_dict)
    assert isinstance(new_model, PiecewiseNormSpectralModel)
    actual = [par.value for par in new_model.parameters]
    desired = [par.value for par in model.parameters]
    assert_quantity_allclose(actual, desired)
    assert new_model._interp == model._interp

    model_dict["spectral"].pop("interp")
    new_model_default = model_class.from_dict(model_dict)
    assert isinstance(new_model_default, PiecewiseNormSpectralModel)
    assert new_model_default._interp == "log"


@requires_data()
def test_table_model_from_file():
    filename = "$GAMMAPY_DATA/ebl/ebl_franceschini.fits.gz"
    absorption_z03 = TemplateSpectralModel.read_xspec_model(
        filename=filename, param=0.3
    )
    value = absorption_z03(1 * u.TeV)
    assert_allclose(value, 1)


@requires_data()
def test_absorption():
    # absorption values for given redshift
    redshift = 0.117
    absorption = EBLAbsorptionNormSpectralModel.read_builtin(
        "dominguez", redshift=redshift
    )

    # Spectral model corresponding to PKS 2155-304 (quiescent state)
    index = 3.53
    amplitude = 1.81 * 1e-12 * u.Unit("cm-2 s-1 TeV-1")
    reference = 1 * u.TeV
    pwl = PowerLawSpectralModel(index=index, amplitude=amplitude, reference=reference)

    # Test error propagation
    pwl.amplitude.error = 0.1 * pwl.amplitude.value
    dnde, dnde_errn, dnde_errp = pwl.evaluate_error(1 * u.TeV, n_samples=20000)
    assert_allclose((dnde_errn / dnde), 0.1, rtol=7e-1)
    assert_allclose((dnde_errp / dnde), 0.1, rtol=7e-1)

    # EBL + PWL model
    model = pwl * absorption
    desired = u.Quantity(5.140765e-13, "TeV-1 s-1 cm-2")
    assert_quantity_allclose(model(1 * u.TeV), desired, rtol=1e-3)
    assert_allclose(model.model2.alpha_norm.value, 1.0)

    # EBL + PWL model: test if norm of EBL=0: it mean model =pwl
    model.parameters["alpha_norm"].value = 0
    assert_quantity_allclose(model(1 * u.TeV), pwl(1 * u.TeV), rtol=1e-3)

    # EBL + PWL model: Test with a norm different of 1
    absorption = EBLAbsorptionNormSpectralModel.read_builtin(
        "dominguez", redshift=redshift, alpha_norm=1.5
    )
    model = pwl * absorption
    desired = u.Quantity(2.739695e-13, "TeV-1 s-1 cm-2")
    assert_allclose(model.model2.alpha_norm.value, 1.5)
    assert_quantity_allclose(model(1 * u.TeV), desired, rtol=1e-3)

    # Test error propagation
    dnde, dnde_errn, dnde_errp = model.evaluate_error(1 * u.TeV, n_samples=20000)
    assert_allclose((dnde_errn / dnde).data, 0.1, rtol=3e-2)
    assert_allclose((dnde_errp / dnde).data, 0.1, rtol=3e-2)


@requires_data()
def test_absorbed_extrapolate():
    ebl_model = "dominguez"
    z = 0.0001
    alpha_norm = 1
    absorption = EBLAbsorptionNormSpectralModel.read_builtin(ebl_model)

    values = absorption.evaluate(1 * u.TeV, z, alpha_norm)
    assert_allclose(values, 1)


def test_ecpl_integrate():
    # regression test to check the numerical integration for small energy bins
    ecpl = ExpCutoffPowerLawSpectralModel()
    value = ecpl.integral(1 * u.TeV, 1.1 * u.TeV)
    assert value.isscalar
    assert_quantity_allclose(value, 8.380714e-14 * u.Unit("s-1 cm-2"))


def test_call_plsec_4fgl_dr1():
    model = SuperExpCutoffPowerLaw4FGLSpectralModel(
        amplitude="2e-12 MeV-1 s-1 cm-2",
        reference="1000 MeV",
        expfactor=5e-03,
        index_1=2,
        index_2=1,
    )
    desired = u.Quantity(3.823779e-20, "MeV-1 s-1 cm-2")
    assert_allclose(model(4 * u.GeV), desired, rtol=1e-3)


@requires_data()
def test_pivot_energy():
    pwl = PowerLawSpectralModel(amplitude="5.35510540e-11 cm-2 s-1 TeV-1")
    assert_quantity_allclose(pwl.pivot_energy, np.nan * u.TeV, rtol=1e-5)

    pwl.covariance = [
        [0.08**2, 6.56889e-14, 0],
        [6.56889e-14, (5.5e-12) ** 2, 0],
        [0, 0, 0],
    ]
    assert_quantity_allclose(pwl.pivot_energy, 1.211265 * u.TeV, rtol=1e-5)

    ecpl = ExpCutoffPowerLawSpectralModel(
        amplitude="5.35510540e-11 cm-2 s-1 TeV-1", lambda_=0.001 * (1 / u.TeV), index=2
    )
    ecpl.covariance = [
        [0.08**2, 6.56889e-14, 0, 0, 0],
        [6.56889e-14, (5.5e-12) ** 2, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    assert_quantity_allclose(ecpl.pivot_energy, 1.263819 * u.TeV, rtol=5e-2)

    ebl = EBLAbsorptionNormSpectralModel.read_builtin("dominguez", redshift=0.1)
    with pytest.raises(
        ValueError,
        match="Pivot energy cannot be computed for the EBLAbsorptionNormSpectralModel model.",
    ):
        ebl.pivot_energy

    compound = ebl * ecpl
    assert_quantity_allclose(compound.pivot_energy, 1.1608281 * u.TeV, rtol=5e-2)

    lp = LogParabolaSpectralModel(
        amplitude="5.82442e-11 cm-2 s-1 GeV-1",
        reference="17.337 GeV",
        alpha="1.9134",
        beta="0.2217",
    )
    lp.amplitude.error = "2.8804e-12 cm-2 s-1 GeV-1"
    assert_quantity_allclose(lp.pivot_energy, np.nan * u.GeV, rtol=1e-5)

    lp.alpha.error = "0.1126"
    lp.beta.error = "0.0670"
    assert_quantity_allclose(lp.pivot_energy, 18.198706 * u.GeV, rtol=7e-2)

    compound_double = compound * ebl
    with pytest.raises(
        ValueError,
        match="Pivot energy cannot be computed for a CompoundSpectralModel "
        "contained within another CompoundSpectralModel.",
    ):
        compound_double.pivot_energy

    compound_ebl = ebl * ebl
    with pytest.raises(
        ValueError,
        match="Pivot energy cannot be computed for this CompoundSpectralModel "
        "as none of its models \\(EBLAbsorptionNormSpectralModel, "
        "EBLAbsorptionNormSpectralModel\\) has a reference energy.",
    ):
        compound_ebl.pivot_energy


def test_template_spectral_model_evaluate_tiny():
    energy = np.array([1.00000000e06, 1.25892541e06, 1.58489319e06, 1.99526231e06])
    values = np.array([4.39150790e-38, 1.96639562e-38, 8.80497507e-39, 3.94262401e-39])

    model = TemplateSpectralModel(
        energy=energy, values=values * u.Unit("MeV-1 s-1 sr-1")
    )
    result = model(energy)
    tiny = np.finfo(values.dtype).tiny
    mask = abs(values) - tiny > tiny
    np.testing.assert_allclose(
        values[mask] / values.max(), result[mask].value / values.max()
    )
    mask = abs(result.value) - tiny <= tiny
    assert np.allclose(result[mask], 0.0, atol=1e-40)


def test_template_spectral_model_single_value():
    energy = [1] * u.TeV
    values = [1e-12] * u.Unit("TeV-1 s-1 cm-2")

    model = TemplateSpectralModel(energy=energy, values=values)
    result = model(energy=[0.5, 2] * u.TeV)

    assert_allclose(result.data, 1e-12)

    data = model.to_dict()
    model2 = TemplateSpectralModel.from_dict(data)
    assert model2.to_dict() == data


def test_template_spectral_model_compound():
    energy = [1.00e06, 1.25e06, 1.58e06, 1.99e06] * u.MeV
    values = [4.39e-7, 1.96e-7, 8.80e-7, 3.94e-7] * u.Unit("MeV-1 s-1 sr-1")

    template = TemplateSpectralModel(energy=energy, values=values)
    correction = PowerLawNormSpectralModel(norm=2)
    model = CompoundSpectralModel(template, correction, operator=operator.mul)
    assert np.allclose(model(energy), 2 * values)

    model_mul = template * correction
    assert isinstance(model_mul, CompoundSpectralModel)
    assert np.allclose(model_mul(energy), 2 * values)

    model_dict = model.to_dict()
    assert model_dict["spectral"]["operator"] == "mul"
    model_class = SPECTRAL_MODEL_REGISTRY.get_cls(model_dict["spectral"]["type"])
    new_model = model_class.from_dict(model_dict)
    assert isinstance(new_model, CompoundSpectralModel)
    assert np.allclose(new_model(energy), 2 * values)


def test_template_spectral_model_options():
    energy = [1.00e06, 1.25e06, 1.58e06, 1.99e06] * u.MeV
    values = [4.39e-7, 1.96e-7, 8.80e-7, 3.94e-7] * u.Unit("MeV-1 s-1 sr-1")

    model = TemplateSpectralModel(
        energy=energy,
        values=values,
        interp_kwargs={"extrapolate": True, "method": "linear"},
    )
    assert np.allclose(model(energy), values)


def test_covariance_spectral_model_compound():
    model = TEST_MODELS[2]["model"] + TEST_MODELS[1]["model"]
    covar = np.eye(len(model.parameters))
    covar[0, -1] = 1.0
    covar[-1, 0] = 1.0
    covar[0, 1] = 1.0
    covar[-1, -3] = 1.0

    model.covariance = covar
    assert_allclose(model.covariance.data, covar)
    assert_allclose(model.model1.covariance.data, covar[:3, :3])
    assert_allclose(model.model2.covariance.data, covar[-3:, -3:])


def test_evaluate_spectral_model_compound():
    energy = [1.00e06, 1.25e06, 1.58e06, 1.99e06] * u.MeV
    model = TEST_MODELS[-2]["model"]
    values = model.evaluate(energy, *[p.quantity for p in model.parameters])
    assert_allclose(values, model(energy))

    model = TEST_MODELS[-3]["model"]
    values = model.evaluate(energy, *[p.quantity for p in model.parameters])
    assert_allclose(values, model(energy))


def test_evaluate_nested_spectral_model_compound():
    energy = [1.00e06, 1.25e06, 1.58e06, 1.99e06] * u.MeV
    model1 = TEST_MODELS[-2]["model"]
    model2 = TEST_MODELS[-3]["model"]

    model = model1 + model2
    values = model.evaluate(energy, *[p.quantity for p in model.parameters])
    assert_allclose(values, model(energy))


@requires_dependency("naima")
class TestNaimaModel:
    # Used to test model value at 2 TeV
    energy = 2 * u.TeV

    # Used to test model integral and energy flux
    energy_min = 1 * u.TeV
    energy_max = 10 * u.TeV

    # Used to that if array evaluation works
    e_array = [2, 10, 20] * u.TeV
    e_array = e_array[:, np.newaxis, np.newaxis]

    def test_pion_decay(self):
        import naima

        particle_distribution = naima.models.PowerLaw(
            amplitude=2e33 / u.eV, e_0=10 * u.TeV, alpha=2.5
        )
        radiative_model = naima.radiative.PionDecay(
            particle_distribution, nh=1 * u.cm**-3
        )
        model = NaimaSpectralModel(radiative_model)
        for p in model.parameters:
            assert p._type == "spectral"

        val_at_2TeV = 9.725347355450884e-14 * u.Unit("cm-2 s-1 TeV-1")
        integral_1_10TeV = 3.530537143620737e-13 * u.Unit("cm-2 s-1")
        eflux_1_10TeV = 7.643559573105779e-13 * u.Unit("TeV cm-2 s-1")

        value = model(self.energy)
        assert_quantity_allclose(value, val_at_2TeV)
        assert_quantity_allclose(
            model.integral(energy_min=self.energy_min, energy_max=self.energy_max),
            integral_1_10TeV,
        )
        assert_quantity_allclose(
            model.energy_flux(energy_min=self.energy_min, energy_max=self.energy_max),
            eflux_1_10TeV,
        )
        val = model(self.e_array)
        assert val.shape == self.e_array.shape

        model.amplitude.error = 0.1 * model.amplitude.value

        out = model.evaluate_error(1 * u.TeV)
        assert_allclose(out.data, [5.270367e-13, 5.293272e-14, 5.343376e-14], rtol=5e-2)

    def test_ic(self):
        import naima

        particle_distribution = naima.models.ExponentialCutoffBrokenPowerLaw(
            amplitude=2e33 / u.eV,
            e_0=10 * u.TeV,
            alpha_1=2.5,
            alpha_2=2.7,
            e_break=900 * u.GeV,
            e_cutoff=10 * u.TeV,
        )
        radiative_model = naima.radiative.InverseCompton(
            particle_distribution, seed_photon_fields=["CMB"]
        )

        model = NaimaSpectralModel(radiative_model)
        for p in model.parameters:
            assert p._type == "spectral"

        val_at_2TeV = 4.347836316893546e-12 * u.Unit("cm-2 s-1 TeV-1")
        integral_1_10TeV = 1.595813e-11 * u.Unit("cm-2 s-1")
        eflux_1_10TeV = 2.851283e-11 * u.Unit("TeV cm-2 s-1")

        value = model(self.energy)
        assert_quantity_allclose(value, val_at_2TeV)
        assert_quantity_allclose(
            model.integral(energy_min=self.energy_min, energy_max=self.energy_max),
            integral_1_10TeV,
            rtol=1e-5,
        )
        assert_quantity_allclose(
            model.energy_flux(energy_min=self.energy_min, energy_max=self.energy_max),
            eflux_1_10TeV,
            rtol=1e-5,
        )
        val = model(self.e_array)
        assert val.shape == self.e_array.shape

    def test_synchrotron(self):
        import naima

        particle_distribution = naima.models.LogParabola(
            amplitude=2e33 / u.eV, e_0=10 * u.TeV, alpha=1.3, beta=0.5
        )
        radiative_model = naima.radiative.Synchrotron(particle_distribution, B=2 * u.G)

        model = NaimaSpectralModel(radiative_model)
        for p in model.parameters:
            assert p._type == "spectral"

        val_at_2TeV = 1.0565840392550432e-24 * u.Unit("cm-2 s-1 TeV-1")
        integral_1_10TeV = 4.449186e-13 * u.Unit("cm-2 s-1")
        eflux_1_10TeV = 4.594121e-13 * u.Unit("TeV cm-2 s-1")

        value = model(self.energy)
        assert_quantity_allclose(value, val_at_2TeV)
        assert_quantity_allclose(
            model.integral(energy_min=self.energy_min, energy_max=self.energy_max),
            integral_1_10TeV,
            rtol=1e-5,
        )
        assert_quantity_allclose(
            model.energy_flux(energy_min=self.energy_min, energy_max=self.energy_max),
            eflux_1_10TeV,
            rtol=1e-5,
        )
        val = model(self.e_array)
        assert val.shape == self.e_array.shape

        model.B.value = 3  # update B
        val_at_2TeV = 5.1985064062296e-16 * u.Unit("cm-2 s-1 TeV-1")
        value = model(self.energy)
        assert_quantity_allclose(value, val_at_2TeV)

    def test_ssc(self):
        import naima

        ECBPL = naima.models.ExponentialCutoffBrokenPowerLaw(
            amplitude=3.699e36 / u.eV,
            e_0=1 * u.TeV,
            e_break=0.265 * u.TeV,
            alpha_1=1.5,
            alpha_2=3.233,
            e_cutoff=1863 * u.TeV,
            beta=2.0,
        )

        radiative_model = naima.radiative.InverseCompton(
            ECBPL,
            seed_photon_fields=[
                "CMB",
                ["FIR", 70 * u.K, 0.5 * u.eV / u.cm**3],
                ["NIR", 5000 * u.K, 1 * u.eV / u.cm**3],
            ],
            Eemax=50 * u.PeV,
            Eemin=0.1 * u.GeV,
        )
        B = 125 * u.uG
        radius = 2.1 * u.pc
        nested_models = {"SSC": {"B": B, "radius": radius}}
        model = NaimaSpectralModel(radiative_model, nested_models=nested_models)
        assert_quantity_allclose(model.B.quantity, B)
        assert_quantity_allclose(model.radius.quantity, radius)
        val_at_2TeV = 1.6703761561806372e-11 * u.Unit("cm-2 s-1 TeV-1")
        value = model(self.energy)
        assert_quantity_allclose(value, val_at_2TeV, rtol=1e-5)

        model.parameters["B"].value = 100
        val_at_2TeV = 1.441331153167876e-11 * u.Unit("cm-2 s-1 TeV-1")
        value = model(self.energy)
        assert_quantity_allclose(value, val_at_2TeV, rtol=1e-5)

    def test_bad_init(self):
        import naima

        particle_distribution = naima.models.PowerLaw(
            amplitude=2e33 / u.eV, e_0=10 * u.TeV, alpha=2.5
        )
        radiative_model = naima.radiative.PionDecay(
            particle_distribution, nh=1 * u.cm**-3
        )
        model = NaimaSpectralModel(radiative_model)

        with pytest.raises(NotImplementedError):
            NaimaSpectralModel.from_dict(model.to_dict())
        with pytest.raises(NotImplementedError):
            NaimaSpectralModel.from_parameters(model.parameters)

    def test_cache(self):
        import naima

        particle_distribution = naima.models.ExponentialCutoffPowerLaw(
            1e30 / u.eV, 10 * u.TeV, 3.0, 30 * u.TeV
        )
        radiative_model = naima.radiative.InverseCompton(
            particle_distribution,
            seed_photon_fields=["CMB", ["FIR", 26.5 * u.K, 0.415 * u.eV / u.cm**3]],
            Eemin=100 * u.GeV,
        )
        model = NaimaSpectralModel(radiative_model, distance=1.5 * u.kpc)

        opts = {
            "energy_bounds": [10 * u.GeV, 80 * u.TeV],
            "sed_type": "e2dnde",
        }
        _, ax = plt.subplots()
        model.plot(label="IC (total)", ax=ax, **opts)

        for seed, ls in zip(["CMB", "FIR"], ["-", "--"]):
            model = NaimaSpectralModel(radiative_model, seed=seed, distance=1.5 * u.kpc)
            model.plot(label=f"IC ({seed})", ls=ls, color="gray", **opts)

        skymodel = SkyModel(model)
        # fail if cache is on :
        _, ax = plt.subplots()
        skymodel.spectral_model.plot(
            energy_bounds=[10 * u.GeV, 80 * u.TeV], energy_power=2, ax=ax
        )
        assert not radiative_model._memoize

    def test_electron_min_max(self):
        import naima

        particle_distribution = naima.models.ExponentialCutoffBrokenPowerLaw(
            amplitude=2e33 / u.eV,
            e_0=10 * u.TeV,
            alpha_1=2.5,
            alpha_2=2.7,
            e_break=900 * u.GeV,
            e_cutoff=10 * u.TeV,
        )
        radiative_model = naima.radiative.InverseCompton(
            particle_distribution, seed_photon_fields=["CMB"]
        )

        model = NaimaSpectralModel(radiative_model)
        model.Eemin.value = 1e-3
        model.Eemax.value = 1e3

        energy = np.logspace(-3, 3, 30) * u.TeV

        assert_quantity_allclose(model(energy), radiative_model.flux(energy))


class TestSpectralModelErrorPropagation:
    """Test spectral model error propagation.

    https://github.com/gammapy/gammapy/blob/master/docs/development/pigs/pig-014.rst#proposal
    https://nbviewer.jupyter.org/github/gammapy/gammapy-extra/blob/master/experiments/uncertainty_estimation_prototype.ipynb
    """

    def setup_method(self):
        self.model = LogParabolaSpectralModel(
            amplitude=3.76e-11 * u.Unit("cm-2 s-1 TeV-1"),
            reference=1 * u.TeV,
            alpha=2.44,
            beta=0.25,
        )
        self.model.covariance = [
            [1.31e-23, 0, -6.80e-14, 3.04e-13],
            [0, 0, 0, 0],
            [-6.80e-14, 0, 0.00899, 0.00904],
            [3.04e-13, 0, 0.00904, 0.0284],
        ]

    def test_evaluate_error_scalar(self):
        # evaluate_error on scalar
        out = self.model.evaluate_error(1 * u.TeV)
        assert isinstance(out, u.Quantity)
        assert out.unit == "cm-2 s-1 TeV-1"
        assert out.shape == (3,)
        assert_allclose(out.data, [3.757824e-11, 3.142095e-12, 3.155082e-12], rtol=7e-2)

    def test_evaluate_error_array(self):
        out = self.model.evaluate_error([1, 100] * u.TeV)
        assert out.shape == (3, 2)
        expected = [
            [3.756851e-11, 2.600163e-18],
            [3.147163e-12, 2.539555e-18],
            [3.163654e-12, 1.082997e-16],
        ]
        assert_allclose(out.data, expected, rtol=7e-1)

    def test_evaluate_error_unit(self):
        out = self.model.evaluate_error(1e6 * u.MeV)
        assert out.unit == "cm-2 s-1 TeV-1"
        assert_allclose(out.data, [3.757824e-11, 3.142095e-12, 3.155082e-12], rtol=7e-2)

    def test_integral_error(self):
        out = self.model.integral_error(1 * u.TeV, 10 * u.TeV)
        assert out.unit == "cm-2 s-1"
        assert out.shape == (3,)
        assert_allclose(out.data, [2.205520e-11, 2.395797e-12, 2.905355e-12], rtol=7e-2)

    def test_energy_flux_error(self):
        out = self.model.energy_flux_error(1 * u.TeV, 10 * u.TeV)
        assert out.unit == "TeV cm-2 s-1"
        assert out.shape == (3,)
        assert_allclose(out.data, [4.133955e-11, 6.634629e-12, 9.896814e-12], rtol=7e-2)


def test_piecesenorm_model_error():
    model = PiecewiseNormSpectralModel(
        energy=[1, 3, 7, 10] * u.TeV,
        norms=[1, 5, 3, 0.5] * u.Unit(""),
    )
    for p in model.parameters:
        p.error = 1.0
    assert_allclose(model.evaluate_error(5 * u.GeV), 1.0, rtol=5e-2)
    assert_allclose(model.integral_error(5 * u.GeV, 10 * u.GeV).value, 5.0, rtol=5e-2)


def test_logpar_index_error():
    model = LogParabolaSpectralModel(
        amplitude=3.81e-11 / u.cm**2 / u.s / u.TeV,
        reference=1 * u.TeV,
        alpha=2.19,
        beta=0.226,
    )
    model.alpha.error = 0.4
    out = model.spectral_index_error(energy=1.0 * u.TeV)
    assert_allclose(out, [2.198321, 0.404178, 0.394804], rtol=5e-2)


def test_dnde_error_ecpl_model():
    # Regression test for ECPL model
    # https://github.com/gammapy/gammapy/issues/2007
    model = ExpCutoffPowerLawSpectralModel(
        amplitude=2.076183759227292e-12 * u.Unit("cm-2 s-1 TeV-1"),
        index=1.8763343736076483,
        lambda_=0.08703226432146616 * u.Unit("TeV-1"),
        reference=1 * u.TeV,
    )
    model.covariance = [
        [0.00204191498, -1.507724e-14, 0.0, -0.001834819, 0.0],
        [-1.507724e-14, 1.6864740e-25, 0.0, 1.854251e-14, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.001834819175, 1.8542517e-14, 0.0, 0.0032559101, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]

    out = model.evaluate_error(1 * u.TeV)
    assert_allclose(out.data, [1.900058e-12, 3.140516e-13, 2.925388e-13], rtol=7e-1)

    out = model.evaluate_error(0.1 * u.TeV)
    assert_allclose(out.data, [1.538462e-10, 2.071542e-11, 1.837818e-11], rtol=7e-1)


def test_integral_error_power_law():
    energy = np.linspace(1 * u.TeV, 10 * u.TeV, 10)
    energy_min = energy[:-1]
    energy_max = energy[1:]

    powerlaw = PowerLawSpectralModel()
    powerlaw.parameters["index"].error = 0.4
    powerlaw.parameters["amplitude"].error = 1e-13

    flux, flux_errn, flux_errp = powerlaw.integral_error(energy_min, energy_max)

    assert_allclose(flux.value[0] / 1e-13, 4.991835, rtol=1e-3)
    assert_allclose(flux_errn.value[0] / 1e-14, 7.209218, rtol=7e-1)
    assert_allclose(flux_errp.value[0] / 1e-14, 8.674678, rtol=7e-1)


def test_integral_error_exp_cut_off_power_law():
    energy = np.linspace(1 * u.TeV, 10 * u.TeV, 10)
    energy_min = energy[:-1]
    energy_max = energy[1:]

    exppowerlaw = ExpCutoffPowerLawSpectralModel()
    exppowerlaw.parameters["index"].error = 0.4
    exppowerlaw.parameters["amplitude"].error = 1e-13
    exppowerlaw.parameters["lambda_"].error = 0.03

    flux, flux_errn, flux_errp = exppowerlaw.integral_error(energy_min, energy_max)

    assert_allclose(flux.value[0] / 1e-13, 5.058788, rtol=0.01)
    assert_allclose(flux_errn.value[0] / 1e-14, 7.79546, rtol=7e-1)
    assert_allclose(flux_errp.value[0] / 1e-14, 9.537771, rtol=7e-1)


def test_energy_flux_error_power_law():
    energy_min = 1 * u.TeV
    energy_max = 10 * u.TeV

    powerlaw = PowerLawSpectralModel()
    powerlaw.parameters["index"].error = 0.4
    powerlaw.parameters["amplitude"].error = 1e-13

    eflux, eflux_errn, eflux_errp = powerlaw.energy_flux_error(energy_min, energy_max)
    assert_allclose(eflux.value / 1e-12, 2.306978, rtol=7e-1)
    assert_allclose(eflux_errn.value / 1e-12, 0.819827, rtol=7e-1)
    assert_allclose(eflux_errp.value / 1e-12, 1.501977, rtol=7e-1)


def test_energy_flux_error_exp_cutoff_power_law():
    energy_min = 1 * u.TeV
    energy_max = 10 * u.TeV

    exppowerlaw = ExpCutoffPowerLawSpectralModel()
    exppowerlaw.parameters["index"].error = 0.4
    exppowerlaw.parameters["amplitude"].error = 1e-13
    exppowerlaw.parameters["lambda_"].error = 0.03

    eflux, eflux_errn, eflux_errp = exppowerlaw.energy_flux_error(
        energy_min, energy_max
    )

    assert_allclose(eflux.value / 1e-12, 2.751952, rtol=7e-1)
    assert_allclose(eflux_errn.value / 1e-12, 1.043413, rtol=7e-1)
    assert_allclose(eflux_errp.value / 1e-12, 2.052225, rtol=7e-1)


def test_negative_cutoff_exp_cutoff_power_law(caplog):
    model = ExpCutoffPowerLawSpectralModel(lambda_=-0.1 * u.Unit("TeV-1"), alpha=0.5)
    with caplog.at_level(logging.WARNING):
        value = model(1 * u.TeV)
    print(caplog.messages)
    assert np.isnan(value)
    assert (
        "Negative `lambda_` with non-integer `alpha` is undefined. Model values will be NaN. To avoid this, set the minimum `lambda_` to a positive value."
        in caplog.messages
    )


def test_integral_bpl():
    bpl = BrokenPowerLawSpectralModel(
        index1=2.3,
        index2=1.7,
        amplitude=2.0e-12 * u.Unit("cm-2 s-1 TeV-1"),
        ebreak=10 * u.GeV,
    )

    e_min = np.array([0.1]) * u.GeV
    e_max = np.array([11.0]) * u.GeV
    result_array = bpl.integral(e_min, e_max)

    assert result_array.shape == (1,)
    assert_allclose(result_array.value, [6.1e-09], rtol=0.01)


def test_integral_exp_cut_off_power_law_large_number_of_bins():
    energy = np.geomspace(1, 10, 100) * u.TeV
    energy_min = energy[:-1]
    energy_max = energy[1:]

    exppowerlaw = ExpCutoffPowerLawSpectralModel(
        amplitude="1e-11 TeV-1 cm-2 s-1", index=2
    )
    exppowerlaw.parameters["lambda_"].value = 1e-3
    powerlaw = PowerLawSpectralModel(amplitude="1e-11 TeV-1 cm-2 s-1", index=2)
    expected_flux = powerlaw.integral(energy_min, energy_max)

    flux = exppowerlaw.integral(energy_min, energy_max)

    assert_allclose(flux.value, expected_flux.value, rtol=0.01)


def test_template_ND(tmpdir, caplog):
    energy_axis = MapAxis.from_bounds(
        1.0, 100, 10, interp="log", name="energy_true", unit="GeV"
    )
    norm = MapAxis.from_bounds(0, 10, 10, interp="lin", name="norm", unit="")
    tilt = MapAxis.from_bounds(-1.0, 1, 5, interp="lin", name="tilt", unit="")
    region_map = RegionNDMap.create(
        region="icrs;point(83.63, 22.01)", axes=[energy_axis, norm, tilt]
    )
    region_map.data[:, :, :5, 0, 0] = 1
    region_map.data[:, :, 5:, 0, 0] = 2

    with caplog.at_level(logging.WARNING):
        template = TemplateNDSpectralModel(region_map)
        assert (
            'The filename is not defined. Therefore, the model will not be serialised correctly. To set the filename, the "template_model.filename" attribute can be used.'
            in [_.message for _ in caplog.records]
        )
    assert len(template.parameters) == 2
    assert template.parameters["norm"].value == 5
    assert template.parameters["tilt"].value == 0
    assert_allclose(template([1, 100, 1000] * u.GeV), [1.0, 2.0, 2.0])

    assert template.is_norm_spectral_model

    template.parameters["norm"].value = 1
    template.filename = str(tmpdir / "template_ND.fits")
    template.write()
    template.write(filename=str(tmpdir / "template_ND_2.fits"))
    template.write(filename=str(tmpdir / "template_ND_2.fits"), overwrite=True)

    dict_ = template.to_dict()
    template_new = TemplateNDSpectralModel.from_dict(dict_)
    assert_allclose(template_new.map.data, region_map.data)
    assert len(template_new.parameters) == 2
    assert template_new.parameters["norm"].value == 1
    assert template_new.parameters["tilt"].value == 0

    with mpl_plot_check():
        template.plot_error([1, 1000] * u.GeV)


def test_template_ND_no_energy(tmpdir):
    norm = MapAxis.from_bounds(0, 10, 10, interp="lin", name="norm", unit="")
    tilt = MapAxis.from_bounds(-1.0, 1, 5, interp="lin", name="tilt", unit="")
    region_map = RegionNDMap.create(
        region="icrs;point(83.63, 22.01)", axes=[norm, tilt]
    )
    region_map.data[:, :5, 0, 0] = 1
    region_map.data[:, 5:, 0, 0] = 2

    with pytest.raises(ValueError):
        TemplateNDSpectralModel(region_map)


@requires_data()
def test_template_ND_EBL(tmpdir):
    # TODO: add RegionNDMap.read(format="xspec")
    # Create EBL data array
    filename = "$GAMMAPY_DATA/ebl/ebl_franceschini.fits.gz"
    filename = make_path(filename)
    table_param = Table.read(filename, hdu="PARAMETERS")
    npar = len(table_param)
    par_axes = []
    idx_data = []
    for k in range(npar):
        name = table_param["NAME"][k].lower().strip()
        param, idx = np.unique(table_param[0]["VALUE"], return_index=True)
        par_axes.append(
            MapAxis(param, node_type="center", interp="lin", name=name, unit="")
        )
        idx_data.append(idx)
    idx_data.append(Ellipsis)
    idx_data = tuple(idx_data)

    # Get energy values
    table_energy = Table.read(filename, hdu="ENERGIES")
    energy_lo = u.Quantity(
        table_energy["ENERG_LO"], "keV", copy=COPY_IF_NEEDED
    )  # unit not stored in file
    energy_hi = u.Quantity(
        table_energy["ENERG_HI"], "keV", copy=COPY_IF_NEEDED
    )  # unit not stored in file
    energy = np.sqrt(energy_lo * energy_hi)

    # Get spectrum values
    table_spectra = Table.read(filename, hdu="SPECTRA")

    energy_axis = MapAxis(energy, node_type="center", interp="log", name="energy_true")
    region_map = RegionNDMap.create(
        region="galactic;point(0, 0)", axes=[energy_axis] + par_axes
    )
    # TODO: here we use a fake position, is it possible to allow region=None ?
    data = table_spectra["INTPSPEC"].data[idx_data]
    region_map.data[:, :, 0, 0] = data

    template = TemplateNDSpectralModel(region_map)
    assert len(template.parameters) == 1
    assert_allclose(template.parameters["redshift"].value, 1.001, rtol=1e-3)
    expected = [1.132092e00, 4.967878e-01, 1.596544e-06]
    assert_allclose(template([1, 100, 1000] * u.GeV), expected, rtol=1e-3)
    template.parameters["redshift"].value = 0.1
    template.filename = str(tmpdir / "template_ND_ebl_franceschini.fits")
    template.write()
    dict_ = template.to_dict()
    template_new = TemplateNDSpectralModel.from_dict(dict_)
    assert_allclose(template_new.map.data, region_map.data)
    assert len(template.parameters) == 1
    assert_allclose(template.parameters["redshift"].value, 0.1)


def test_template_ND_write_hdu_checksum(tmpdir):
    energy_axis = MapAxis.from_bounds(
        1.0, 100, 10, interp="log", name="energy_true", unit="GeV"
    )
    norm = MapAxis.from_bounds(0, 10, 10, interp="lin", name="norm", unit="")
    region_map = RegionNDMap.create(
        region="icrs;point(83.63, 22.01)",
        axes=[energy_axis, norm],
        unit="cm-2 s-1 TeV-1",
    )
    region_map.data += 1

    filename = str(tmpdir / "template_ND_hdu.fits")
    template = TemplateNDSpectralModel(region_map, filename=filename)
    template.parameters["norm"].value = 2
    template.write(hdu="TEMPLATE", checksum=True)

    # FITS file: custom HDU name and checksum
    with fits.open(filename) as hdulist:
        assert "CHECKSUM" in hdulist["TEMPLATE"].header
    m = RegionNDMap.read(filename, hdu="TEMPLATE", checksum=True)
    assert_allclose(m.data, region_map.data)

    # Model: YAML round trip finds the custom HDU again
    models = Models([SkyModel(spectral_model=template, name="template")])
    models.write(tmpdir / "models.yaml")
    template_new = Models.read(tmpdir / "models.yaml")["template"].spectral_model

    assert_allclose(template_new.map.data, region_map.data)
    assert template_new.parameters["norm"].value == 2


def test_incorrect_param_name():
    with pytest.raises(NameError):
        PowerLawSpectralModel(indxe=2)


def test_e_peak_super_4FGLDR3():
    model = SuperExpCutoffPowerLaw4FGLDR3SpectralModel()
    assert_quantity_allclose(model.e_peak, TEST_MODELS[9]["e_peak"], rtol=1e-2)

    model.index_1.value = 3
    model.index_2.value = 0.5
    model.expfactor.value = 0.5
    assert_quantity_allclose(model.e_peak, np.nan * u.TeV)

    model.index_2.value = 2
    model.expfactor.value = -1
    assert_quantity_allclose(model.e_peak, np.nan * u.TeV)

    model.index_2.value = -1
    assert_quantity_allclose(model.e_peak, np.nan * u.TeV)


def test_vectorized_integrate_spectrum():
    model = PowerLawSpectralModel()

    parameter_samples = [np.ones(10) * par.quantity for par in model.parameters]

    energy = [100, 1000, 10000] * u.GeV

    integral = integrate_spectrum(model, energy[:-1], energy[1:], ndecade=20)
    vector_integral = integrate_spectrum(
        model, energy[:-1], energy[1:], ndecade=20, parameter_samples=parameter_samples
    )

    assert integral.shape == (2,)
    assert_allclose(integral.to_value("cm-2s-1"), [9e-12, 9e-13])
    assert vector_integral.shape == (2, 10)
    assert_allclose(vector_integral[:, 0].to_value("cm-2s-1"), [9e-12, 9e-13])

    energy = [100, 1000] * u.GeV

    integral = integrate_spectrum(model, energy[:-1], energy[1:], ndecade=20)
    vector_integral = integrate_spectrum(
        model, energy[:-1], energy[1:], ndecade=20, parameter_samples=parameter_samples
    )

    assert integral.shape == (1,)
    assert_allclose(integral.to_value("cm-2s-1"), 9e-12)

    assert vector_integral.shape == (1, 10)
    assert_allclose(vector_integral[:, 0].to_value("cm-2s-1"), 9e-12)

    energy_min, energy_max = [100, 1000] * u.GeV
    model = BrokenPowerLawSpectralModel()
    parameter_samples = [np.ones(10) * par.quantity for par in model.parameters]

    integral = integrate_spectrum(model, energy_min, energy_max, ndecade=20)
    vector_integral = integrate_spectrum(
        model, energy_min, energy_max, ndecade=20, parameter_samples=parameter_samples
    )

    assert integral.isscalar
    assert_allclose(integral.to_value("cm-2s-1"), 9e-12)
    assert vector_integral.shape == (10,)
    assert_allclose(vector_integral[0].to_value("cm-2s-1"), 9e-12)

    # check fail if model is not passed
    with pytest.raises(TypeError):
        integrate_spectrum(
            model.evaluate,
            energy[:-1],
            energy[1:],
            ndecade=20,
            parameter_samples=parameter_samples,
        )


def test_plot_error_invalid():
    ecpl = ExpCutoffPowerLawSpectralModel(
        index=2.0,
        reference=1 * u.TeV,
        amplitude="2.2e-13 TeV-1 s-1 cm-2",
        lambda_=0.09 / u.TeV,
        alpha=5.1,
    )
    ecpl.index.error = 0.35
    ecpl.amplitude.error = 0.7e-13
    ecpl.alpha.error = 3
    ecpl.lambda_.error = 0.045

    with mpl_plot_check():
        plt.figure()
        ecpl.plot([1, 100] * u.TeV, energy_power=2)
        ecpl.plot_error([1, 100] * u.TeV, energy_power=2)
        plt.ylim(1e-15, 1e-11)
        plt.show()


def test_bpl_evalaute_array():
    model = BrokenPowerLawSpectralModel(
        index1=1.5 * u.Unit(""),
        index2=2.5 * u.Unit(""),
        amplitude=4 / u.cm**2 / u.s / u.TeV,
        ebreak=0.5 * u.TeV,
    )
    values = model.evaluate(
        [0.1, 1] * u.GeV,
        np.ones(3) * 1.5 * u.Unit(""),
        np.ones(3) * 2.5 * u.Unit(""),
        np.ones(3) * 4 / u.cm**2 / u.s / u.TeV,
        np.ones(3) * 0.5 * u.TeV,
    )
    assert values.shape == (2, 3)


def _big_endian(values):
    return np.asarray(values, dtype=">f8")


@pytest.mark.parametrize(
    ("model_class", "kwargs"),
    [
        (
            TemplateSpectralModel,
            dict(
                energy=_big_endian([1, 3, 10]) * u.TeV,
                values=_big_endian([1e-11, 3e-12, 5e-13]) * u.Unit("cm-2 s-1 TeV-1"),
            ),
        ),
        (
            PiecewiseNormSpectralModel,
            dict(
                energy=_big_endian([1, 3, 10]) * u.TeV,
                norms=_big_endian([1, 2, 3]) * u.Unit(""),
            ),
        ),
        (
            EBLAbsorptionNormSpectralModel,
            dict(
                energy=_big_endian([1, 2, 3]) * u.keV,
                param=_big_endian([0, 1]) * u.Unit(""),
                data=u.Quantity(np.ones((2, 3)), ""),
                redshift=0.5,
                alpha_norm=1,
            ),
        ),
    ],
    ids=["template", "piecewise_norm", "ebl_absorption_norm"],
)
def test_to_dict_big_endian(model_class, kwargs):
    model = model_class(**kwargs)
    data = model.to_dict()["spectral"]

    assert_allclose(data["energy"]["data"], model.energy.value)
    new_model = model_class.from_dict({"spectral": data})
    assert_allclose(new_model.energy, model.energy)
