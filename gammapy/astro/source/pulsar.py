# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Pulsar source models."""

import html
import numpy as np
from astropy.units import Quantity

__all__ = ["Pulsar", "SimplePulsar"]

DEFAULT_I = Quantity(1e45, "g cm2")
"""Pulsar default moment of inertia"""

DEFAULT_R = Quantity(1e6, "cm")
"""Pulsar default radius of the neutron star"""

B_CONST = Quantity(3.2e19, "gauss s^(-1/2)")
"""Pulsar default magnetic field constant"""


class SimplePulsar:
    """Magnetic dipole spin-down model for a pulsar.

    Parameters
    ----------
    P : `~astropy.units.Quantity`
        Rotation period (sec).
    P_dot : `~astropy.units.Quantity`
        Rotation period derivative (sec sec^-1).
    I : `~astropy.units.Quantity`
        Moment of inertia (g cm^2).
    R : `~astropy.units.Quantity`
        Radius of the pulsar (cm).
    """

    def __init__(self, P, P_dot, I=DEFAULT_I, R=DEFAULT_R):  # noqa: E741
        self.P = Quantity(P, "s")
        self.P_dot = P_dot
        self.I = I  # noqa: E741
        self.R = R

    def _repr_html_(self):
        try:
            return self.to_html()
        except AttributeError:
            return f"<pre>{html.escape(str(self))}</pre>"

    @property
    def luminosity_spindown(self):
        r"""Spin-down luminosity as a `~astropy.units.Quantity`.

        .. math:: \dot{L} = 4\pi^2 I \frac{\dot{P}}{P^{3}}
        """
        return 4 * np.pi**2 * self.I * self.P_dot / self.P**3

    @property
    def tau(self):
        r"""Characteristic age as a `~astropy.units.Quantity`.

        .. math:: \tau = \frac{P}{2\dot{P}}
        """
        return (self.P / (2 * self.P_dot)).to("yr")

    @property
    def magnetic_field(self):
        r"""Equatorial surface magnetic field strength as a `~astropy.units.Quantity`.

        .. math:: B = 3.2 \cdot 10^{19} (P\dot{P})^{1/2} \text{ Gauss}
        """
        return B_CONST * np.sqrt(self.P * self.P_dot)


class Pulsar:
    """Magnetic dipole spin-down pulsar model.

    Parameters
    ----------
    P_0 : `~astropy.units.Quantity`, optional
        Period at birth. Default is 0.1 s.
    B : `~astropy.units.Quantity`, optional
        Equatorial surface magnetic field at birth. Default is 1e10 G.
    n : float, optional
        Spin-down braking index. Default is 3.
    I : `~astropy.units.Quantity`, optional
        Moment of inertia. Default is 1e45 g cm2.
    R : `~astropy.units.Quantity`, optional
        Radius of the pulsar. Default is 1e6 cm.
    age : `~astropy.units.Quantity`, optional
        Age of the pulsar in years. Default is None.
    L_0 : `~astropy.units.Quantity`, optional
        Spin-down luminosity at birth in erg/s. Default is None, in which
        case it is computed from ``P_0``, ``B`` and ``I``. A given value does
        not change the period or ``tau_0``.

    Notes
    -----
    ``P_0``, ``B``, ``age``, ``L_0`` and the time argument ``t`` also accept
    strings with units or bare numbers. Numbers are interpreted in seconds
    for ``P_0``, gauss for ``B``, years for ``age`` and ``t``, and erg/s for
    ``L_0``. Pass ``I`` and ``R`` as quantities with explicit units.
    """

    def __init__(
        self,
        P_0="0.1 s",
        B="1e10 G",
        n=3,
        I=DEFAULT_I,  # noqa: E741
        R=DEFAULT_R,
        age=None,
        L_0=None,  # noqa: E741
    ):
        P_0 = Quantity(P_0, "s")
        B = Quantity(B, "G")

        self.I = I  # noqa: E741
        self.R = R
        self.P_0 = P_0
        self.B = B
        self.P_dot_0 = (B / B_CONST) ** 2 / P_0
        self.tau_0 = P_0 / ((n - 1) * self.P_dot_0)
        self.n = float(n)
        self.beta = -(n + 1.0) / (n - 1.0)
        if age is not None:
            self.age = Quantity(age, "yr")
        if L_0 is None:
            self.L_0 = 4 * np.pi**2 * self.I * self.P_dot_0 / self.P_0**3
        else:
            self.L_0 = Quantity(L_0, "erg s-1")

    def luminosity_spindown(self, t):
        r"""Spin-down luminosity.

        .. math::
            \dot{L}(t) = \dot{L}_0 \left(1 + \frac{t}{\tau_0}\right)^{-\frac{n + 1}{n - 1}}

        Parameters
        ----------
        t : `~astropy.units.Quantity`
            Time since birth in years.

        Returns
        -------
        luminosity : `~astropy.units.Quantity`
            Spin-down luminosity at age ``t`` (equivalent to erg/s).
        """
        t = Quantity(t, "yr")
        return self.L_0 * (1 + (t / self.tau_0)) ** self.beta

    def energy_integrated(self, t):
        r"""Total energy released by a given time.

        Time-integrated spin-down luminosity since birth.

        .. math::
            E(t) = \dot{L}_0 \tau_0 \frac{n - 1}{2}
            \left[1 - \left(1 + \frac{t}{\tau_0}\right)^{-\frac{2}{n - 1}}\right]

        Parameters
        ----------
        t : `~astropy.units.Quantity`
            Time since birth in years.

        Returns
        -------
        energy : `~astropy.units.Quantity`
            Energy released since birth (equivalent to erg).
        """
        t = Quantity(t, "yr")
        energy_max = self.L_0 * self.tau_0 * (self.n - 1) / 2
        # log1p and expm1 keep the precision for t much smaller than tau_0
        return -energy_max * np.expm1(-2 / (self.n - 1) * np.log1p(t / self.tau_0))

    def period(self, t):
        r"""Rotation period.

        .. math::
            P(t) = P_0 \left(1 + \frac{t}{\tau_0}\right)^{\frac{1}{n - 1}}

        Parameters
        ----------
        t : `~astropy.units.Quantity`
            Time since birth in years.

        Returns
        -------
        period : `~astropy.units.Quantity`
            Rotation period in seconds.
        """
        t = Quantity(t, "yr")
        return self.P_0 * (1 + (t / self.tau_0)) ** (1.0 / (self.n - 1))

    def period_dot(self, t):
        r"""Period derivative at age t.

        .. math::
            \dot{P}(t) = \dot{P}_0 \left(1 + \frac{t}{\tau_0}\right)^{\frac{2 - n}{n - 1}}

        The value at birth follows from the magnetic field B.

        .. math:: \dot{P}_0 = \frac{B^2}{(3.2 \cdot 10^{19})^2 P_0}

        Parameters
        ----------
        t : `~astropy.units.Quantity`
            Time since birth in years.

        Returns
        -------
        period_dot : `~astropy.units.Quantity`
            Rate of change of the period (dimensionless, in s/s).
        """
        t = Quantity(t, "yr")
        exponent = (2 - self.n) / (self.n - 1)
        return self.P_dot_0 * (1 + (t / self.tau_0)) ** exponent

    def tau(self, t):
        r"""Characteristic age at real age t.

        .. math:: \tau = \frac{P}{2\dot{P}}

        Parameters
        ----------
        t : `~astropy.units.Quantity`
            Time since birth in years.

        Returns
        -------
        tau : `~astropy.units.Quantity`
            Characteristic age in seconds.
        """
        t = Quantity(t, "yr")
        return self.period(t) / (2 * self.period_dot(t))

    def magnetic_field(self, t):
        r"""Equatorial surface magnetic field.

        .. math::
            B = 3.2 \cdot 10^{19} (P\dot{P})^{1/2} \text{ Gauss}

        It is constant for a braking index of 3 only.

        Parameters
        ----------
        t : `~astropy.units.Quantity`
            Time since birth in years.

        Returns
        -------
        field : `~astropy.units.Quantity`
            Equatorial surface magnetic field in gauss.
        """
        t = Quantity(t, "yr")
        return B_CONST * np.sqrt(self.period(t) * self.period_dot(t))
