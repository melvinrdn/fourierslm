# The SLM

## Grid

The SLM is a square of n × n pixels or a panel of nx × ny. `slm_grid(size, n=2048)` gives the 1D coordinates X and Y
of the pixels, with the optical axis on pixel `n // 2`. The pitch is size/n. Give `pitch` instead of `size` when the
SLM pixels matter, as for a real panel, stochastic holograms or quantization. Arrays have the shape `(len(Y), len(X))`.

```python
import fourierslm as fs

X, Y = fs.slm_grid(size=20e-3)  # a square of 20 mm, 2048 points
X, Y = fs.slm_grid(n=(1920, 1200), pitch=8e-6)  # a panel of 1920 × 1200 pixels of 8 µm
```

On an even number of pixels the axis is half a pixel from the center of the panel. The driver of an SLM may center its
hologram between two pixels instead, as `np.linspace(-width / 2, width / 2, nx)` does. Every function takes any uniform
1D coordinates, so give the driver's own when a hologram must match it pixel for pixel.

The size sets the detail at the focus and n sets the field of view, as the [quickstart](../quickstart.md) explains.

## Intensity

The `intensity` module gives the intensity that falls on the SLM, in W/m², with a given power. For a pulse, give the
peak power, `peak_power(energy, duration)` for a Gaussian pulse, to get the peak intensity.

| function | intensity |
|---|---|
| `gaussian(X, Y, w, power)` | Gaussian of radius `w` at 1/e² |
| `flattop(X, Y, radius, power)` | uniform disk |

## Field

`slm_field(intensity, phase)` gives the field after the SLM, $E = \sqrt{I}\,e^{i\phi}$, with a flat wavefront under
the phase pattern. It is in √(W/m²), so $|E|^2$ is the intensity.

## Phase patterns

The `phase` module gives the phase the SLM writes on the beam. The patterns are continuous, so they add, and
`slm_field` puts their sum on the beam.

| function | phase |
|---|---|
| `lens(X, Y, wavelength, f)` | $-k(X^2 + Y^2)/(2f)$ |
| `axicon(X, Y, wavelength, angle)` | $-kR\sin\alpha$ |
| `grating(X, Y, wavelength, angle, rotation)` | $k\sin\theta\,(X\cos\psi + Y\sin\psi)$ |
| `steer(X, Y, wavelength, f, position)` | $k(x_0 X + y_0 Y)/f$, which moves the focus to $(x_0, y_0)$ |
| `vortex(X, Y, charge)` | $\ell\psi$ |
| `binary(X, Y, period, depth)` | stripes of 0 and `depth` |
| `radial_step(X, Y, radius, inner, outer)` | `inner` inside the radius, `outer` outside |
| `multiplex(X, Y, patterns, powers)` | each pattern on a random share of square cells |
| `double_phase(field, beam)` | a complex field, as $\psi \pm \arccos a$ on a checkerboard |

An `angle` is the angle of the rays to the optical axis, θ for the grating and α for the axicon. A `rotation` turns a
pattern about its center, counterclockwise, and the grating then deflects along the azimuth ψ. `steer` is the grating
given by where it sends the focus of a lens of focal length `f`.

`wrap` brings the sum into [0, 2π) and `quantize` rounds it to the gray levels of the SLM, for display. `wrap` does not
change the field, since $e^{i\phi}$ only sees the phase modulo 2π.

```{eval-rst}
.. plot::

   import matplotlib.pyplot as plt
   import numpy as np

   import fourierslm as fs

   lam = 1030e-9
   X, Y = fs.slm_grid(n=400, pitch=8e-6)
   patterns = {
       "lens, f = 1 m": fs.phase.lens(X, Y, lam, f=1.0),
       "axicon, 1 mrad": fs.phase.axicon(X, Y, lam, angle=1e-3),
       "grating, 0.5 mrad at 30°": fs.phase.grating(X, Y, lam, angle=5e-4, rotation=np.pi / 6),
       "vortex, charge 3": fs.phase.vortex(X, Y, charge=3),
       "binary, period 0.4 mm": fs.phase.binary(X, Y, period=0.4e-3),
       "vortex + lens, 4 bits": fs.phase.quantize(fs.phase.vortex(X, Y, 1) + fs.phase.lens(X, Y, lam, 1.0), bits=4),
   }
   fig, ax = plt.subplots(1, 6, figsize=(12, 2.4))
   for a, (title, p) in zip(ax, patterns.items()):
       a.imshow(fs.phase.wrap(p), extent=[X[0] * 1e3, X[-1] * 1e3, Y[0] * 1e3, Y[-1] * 1e3], origin="lower",
                cmap="twilight", vmin=0, vmax=2 * np.pi)
       a.set(title=title, xticks=[], yticks=[])
       a.title.set_fontsize(8)
   fig.tight_layout()
```

## Several foci and complex fields

`multiplex(X, Y, patterns, powers)` puts several patterns on one SLM by random mask encoding [1]. Each cell of a square
grid takes one of the patterns, drawn with the probability $s_i \propto \sqrt{P_i}$ for the powers $P_i$. The field of
pattern $i$ then holds the share $s_i$ of the beam, and its power at the focus is proportional to $P_i$. The rest,
$1 - \sum_i s_i^2$ of the power for separate foci, goes to a halo about $\lambda f/(\mathrm{cell}\,p)$ wide, for cells
of `cell` pixels of pitch $p$, one pixel by default. `rotation` turns the grid of cells about the axis, and each cell
keeps its pattern as it turns, so a hologram turned with its patterns turns rigidly. For several foci, the patterns are
those of `steer`, one per position. `multiplex_mean(patterns, powers)` gives the field without the halo,
$\sum_i s_i e^{i\phi_i}$, to multiply with $\sqrt{I}$ in place of `slm_field`.

`double_phase(field, beam)` writes a complex field, amplitude and phase, with the phase-only SLM [2]. The field over the
amplitude of the beam, $a e^{i\psi}$ scaled so that $a \le 1$, becomes $\psi + \arccos a$ and $\psi - \arccos a$ on the
two halves of a checkerboard. The rest of the light goes to four orders at $\pm\lambda f/(2\,\mathrm{cell}\,p)$ along x
and y, far from the axis, with `cell` in pixels as in `multiplex`. For a target at the focus, the field to give is
`propagate.focus_inverse` of the target. `percentile` below 100 clips the brightest part of $a$, which trades fidelity
for efficiency.

```{eval-rst}
.. plot::
   :filename-prefix: setup-holograms

   import matplotlib.pyplot as plt
   import numpy as np

   import fourierslm as fs

   lam, f = 1030e-9, 0.2
   X, Y = fs.slm_grid(n=512, pitch=8e-6)
   x, y = fs.focus_grid(X, Y, lam, f, window=1.5e-3)
   beam = fs.intensity.gaussian(X, Y, 1.2e-3)

   # three foci 0.4 mm from the axis, with the powers 1, 2 and 3
   positions = [(0.4e-3 * np.cos(a), 0.4e-3 * np.sin(a)) for a in np.radians([90, 210, 330])]
   gratings = [fs.phase.steer(X, Y, lam, f, position) for position in positions]
   hologram = fs.phase.multiplex(X, Y, gratings, powers=[1, 2, 3], cell=4)
   E_foci = fs.propagate.focus(fs.slm_field(beam, hologram), X, Y, x, y, lam, f)

   # a ring of charge 2 at the focus, amplitude and phase
   xx, yy = np.meshgrid(x, y)
   target = (xx + 1j * yy) ** 2 * np.exp(-(xx**2 + yy**2) / 0.15e-3**2)
   field = fs.propagate.focus_inverse(target, X, Y, x, y, lam, f)
   E_ring = fs.propagate.focus(fs.slm_field(beam, fs.phase.double_phase(field, beam)), X, Y, x, y, lam, f)

   fig, ax = plt.subplots(1, 3)
   ax[0].imshow(fs.phase.wrap(hologram), extent=[X[0] * 1e3, X[-1] * 1e3, Y[0] * 1e3, Y[-1] * 1e3], origin="lower",
                cmap="twilight", vmin=0, vmax=2 * np.pi)
   ax[0].set(xlabel="X [mm]", ylabel="Y [mm]", title="multiplexed gratings", xlim=(-0.5, 0.5), ylim=(-0.5, 0.5),
             xticks=[-0.5, 0, 0.5])
   ext = [x[0] * 1e3, x[-1] * 1e3, y[0] * 1e3, y[-1] * 1e3]
   ax[1].imshow(np.abs(E_foci) ** 2, extent=ext, origin="lower")
   ax[1].set(xlabel="x [mm]", ylabel="y [mm]", title="foci of powers 1, 2, 3", xlim=(-0.6, 0.6), ylim=(-0.6, 0.6))
   ax[2].imshow(np.abs(E_ring) ** 2, extent=ext, origin="lower")
   ax[2].set(xlabel="x [mm]", title="double phase, charge 2", xlim=(-0.4, 0.4), ylim=(-0.4, 0.4))
   fig.tight_layout()
```

## References

1. J. A. Davis and D. M. Cottrell, Opt. Lett. **19**, 496 (1994).
2. V. Arrizón, U. Ruiz, R. Carrada and L. A. González, J. Opt. Soc. Am. A **24**, 3500 (2007).
