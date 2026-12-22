"""Plot radial surface density distributions of Galactic sources."""

import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt
from gammapy.astro.population import radial_distributions
from gammapy.utils.random import normalize, pdf

radius = np.linspace(0.1, 20, 100) * u.kpc

for key in radial_distributions:
    model = radial_distributions[key]()
    if model.evolved:
        linestyle = "-"
    else:
        linestyle = "--"
    label = model.__class__.__name__
    x = radius.value
    # normalize the integral over the Galactic plane to 1
    y = normalize(pdf(model), 0, radius[-1].value)(x) / (2 * np.pi * x)
    plt.plot(x, y, linestyle=linestyle, label=label)

plt.xlim(0, radius[-1].value)
plt.ylim(0, 0.0085)
plt.xlabel("Galactocentric Distance [kpc]")
plt.ylabel("Normalized Surface Density [kpc^-2]")
plt.legend(prop={"size": 10})
plt.show()
