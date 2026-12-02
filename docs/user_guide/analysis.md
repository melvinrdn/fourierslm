# Analysis

`fourierslm.analysis` measures a field at the focus, simulated or retrieved from camera images, on any uniform 1D
coordinates. Most functions read the field on a circle, by cubic interpolation of its real and imaginary parts.

| function | gives |
|---|---|
| `sample_on_circle(field, x, y, radius)` | the field on a circle, against the azimuth |
| `phase_winding(field, x, y, radius)` | the topological charge inside the circle, an integer |
| `azimuthal_phase_slope(field, x, y, radius, rotation)` | the slope of the phase around the circle, and its residual |
| `oam_spectrum(field, x, y, radii, l_max)` | the share of the power in each orbital angular momentum ℓ |
| `ring_radius(field, x, y)` | the radius of the brightest ring |
| `support_diameter(field, x, y, level)` | the diameter of the region above a fraction of the peak intensity |
| `centroid(field, x, y)` | the centroid of the intensity |

The winding counts the turns of the phase around the circle, so it is an integer, and it is 0 for a fractional vortex
$e^{i\alpha\psi}$, whose phase steps back at its cut. `azimuthal_phase_slope` fits the phase against the azimuth away
from the cut, at π + `rotation` as in `phase.vortex`, and gives α. The OAM spectrum of such a vortex is
$\mathrm{sinc}^2(\alpha - \ell)$.

Every function works about `center`, the axis by default. For a beam off the axis, as on a camera, `centroid` gives it.

```python
center = fs.analysis.centroid(E, x, y)
r0 = fs.analysis.ring_radius(E, x, y, center=center)
charge = fs.analysis.phase_winding(E, x, y, r0, center=center)
```

A vortex of charge 2 on the SLM makes a ring at the focus. Its phase turns twice around the ring, and all its power is
in ℓ = 2.

```{eval-rst}
.. plot::

   import matplotlib.pyplot as plt
   import numpy as np

   import fourierslm as fs

   lam, f = 1030e-9, 0.5
   X, Y = fs.slm_grid(size=20e-3, n=512)
   x, y = fs.focus_grid(X, Y, lam, f, window=1.2e-3)
   E_slm = fs.slm_field(fs.intensity.gaussian(X, Y, w=2e-3), fs.phase.vortex(X, Y, charge=2))
   E_focus = fs.propagate.focus(E_slm, X, Y, x, y, lam, f)

   r0 = fs.analysis.ring_radius(E_focus, x, y)
   winding = fs.analysis.phase_winding(E_focus, x, y, r0)
   slope, rms = fs.analysis.azimuthal_phase_slope(E_focus, x, y, r0)
   azimuth, values = fs.analysis.sample_on_circle(E_focus, x, y, r0)
   ell, power = fs.analysis.oam_spectrum(E_focus, x, y, np.linspace(0.5, 1.5, 11) * r0)

   fig, ax = plt.subplots(1, 3)
   ax[0].imshow(np.abs(E_focus) ** 2, extent=[x[0] * 1e6, x[-1] * 1e6, y[0] * 1e6, y[-1] * 1e6], origin="lower")
   ax[0].add_patch(plt.Circle((0, 0), r0 * 1e6, fill=False, color="w", ls="--"))
   ax[0].set(xlabel="x [µm]", ylabel="y [µm]", title=f"ring of radius {r0 * 1e6:.0f} µm")
   ax[1].plot(azimuth, np.unwrap(np.angle(values)))
   ax[1].set(xlabel="azimuth [rad]", ylabel="phase on the ring [rad]", title=f"winding {winding}, slope {slope:.2f}")
   ax[2].bar(ell, power)
   ax[2].set(xlabel="ℓ", ylabel="share of the power", title="OAM spectrum", xticks=ell)
   fig.tight_layout()
```
