# Phase retrieval

Two functions, in `fourierslm.retrieval`, work on the same grids and in the same units as `propagate`. `design` finds the
phase to write on the SLM for a wanted focus. `stack` finds the complex field on every plane of a stack of intensity
images. Both take intensities and not fields, so what comes from a simulation and what comes from a camera goes through
the same call.

## Design the phase for a focus

`design` iterates between the SLM and the focal plane, imposing the beam on the SLM and the target at the focus and
keeping the phase of each at every step, the Gerchberg-Saxton algorithm [1]. The propagation is `focus`, and the way
back is `focus_inverse`, so the phase it returns is the one to give to `slm_field`. Take `pad=1` in `focus_grid` for the
whole focal plane, where the two are exact inverses and an iteration is two FFTs of $n \times n$, for a square SLM
and a rectangular panel alike. On a fine focal window, the same call iterates with the matrix FT, as `focus` does.

| `method` | constraint at the focus |
|---|---|
| `"gs"` | the amplitude of the target everywhere |
| `"weighted"` | the amplitude of the target, with weights that even out its bright and dim regions |
| `"mraf"` | the amplitude of the target on `region`, and `mixing` times the amplitude reached outside [2] |
| `"complex"` | the complex target on `region`, up to a complex factor, for targets with a phase such as a vortex |

The target is an intensity on the focal grid, in any units. It is scaled to the power of the beam. `region` is a mask of
the focal grid, the signal region of [2]. The result holds the `phase`, the `field` it makes at the focus, and the
`cost_history` of the iterations.

```{eval-rst}
.. plot::
   :filename-prefix: retrieval-design

   import matplotlib.pyplot as plt
   import numpy as np

   import fourierslm as fs

   lam, f, w = 1030e-9, 0.5, 2e-3
   X, Y = fs.slm_grid(size=10 * w, n=256)
   x, y = fs.focus_grid(X, Y, lam, f, pad=1)  # the whole focal plane
   beam = fs.intensity.gaussian(X, Y, w)

   dx = x[1] - x[0]
   xx, yy = np.meshgrid(x, y)
   target = sum(np.exp(-((xx - s * 10 * dx) ** 2 + yy**2) / (2 * (3 * dx) ** 2)) for s in (-1, 1))  # two spots

   result = fs.retrieval.design(beam, target, X, Y, x, y, lam, f, method="weighted")
   E_focus = fs.propagate.focus(fs.slm_field(beam, result.phase), X, Y, x, y, lam, f)  # what the phase makes

   fig, ax = plt.subplots(1, 3)
   lit = np.where(beam > 0.01 * beam.max(), result.phase % (2 * np.pi), np.nan)  # where the beam is
   ax[0].imshow(lit, extent=[X[0] * 1e3, X[-1] * 1e3] * 2, origin="lower", cmap="twilight")
   ax[0].set(xlabel="X [mm]", ylabel="Y [mm]", title="phase on the SLM", xlim=(-4, 4), ylim=(-4, 4))
   for a, image, title in ((ax[1], target, "target"), (ax[2], np.abs(E_focus) ** 2, "made")):
       a.imshow(image / image.max(), extent=[x[0] * 1e6, x[-1] * 1e6] * 2, origin="lower")
       a.set(xlabel="x [µm]", ylabel="y [µm]", title=title, xlim=(-500, 500), ylim=(-500, 500))
   fig.tight_layout()
```

## Retrieve the field of a stack

`stack(intensities, pitch, wavelength, z)` takes images of the same beam on planes at known positions $z$, on one grid of
pitch $p$, and finds the complex field on each, the multi-plane algorithm of Misell [3]. The arguments come in the order
of `free`. The planes are connected by `free`, so the field must stay away
from the edges of the images. Each iteration costs one FFT in and one out per plane, on the spectrum, with the transfer
functions made once.

For a camera, subtract the background and give the pixel pitch of the sensor. Negative values count as 0. Pass the
images as float32 to run in complex64, and crop them to a size that is a product of small primes such as 1000 or 1024,
since a prime size is much slower. The result has the field on every plane, and `corr` is the correlation of its
intensity with each image, a first check of the retrieval. If the cost stays high, try other values of `seed`.

```{eval-rst}
.. plot::
   :filename-prefix: retrieval-stack

   import matplotlib.pyplot as plt
   import numpy as np

   import fourierslm as fs

   lam, pitch, n = 1030e-9, 5e-6, 256
   u = (np.arange(n) - n // 2) * pitch
   uu, vv = np.meshgrid(u, u)
   beam = np.exp(-(uu**2 + vv**2) / (60e-6) ** 2) * np.exp(
       6j * (np.sin(uu / 40e-6 + 1) * np.cos(vv / 55e-6) + uu * vv / (60e-6) ** 2)
   )  # a Gaussian beam with a phase aberration at z = 0
   z = np.linspace(-6e-3, 6e-3, 7)
   true = fs.propagate.free(beam, pitch, lam, z)
   images = (np.abs(true) ** 2).astype(np.float32)  # as a camera would give

   result = fs.retrieval.stack(images, pitch, lam, z)
   ref = np.argmax(images.max(axis=(1, 2)))

   def phase(E):
       shown = np.where(np.abs(E) ** 2 > 0.02 * np.max(np.abs(E) ** 2), E / E[n // 2, n // 2], np.nan)
       return np.angle(shown)

   fig, ax = plt.subplots(1, 3)
   ext = [u[0] * 1e6, u[-1] * 1e6] * 2
   ax[0].imshow(images[0], extent=ext, origin="lower")
   ax[0].set(title=f"image at z = {z[0] * 1e3:.0f} mm")
   ax[1].imshow(phase(true[ref]), extent=ext, origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
   ax[1].set(title="true phase at z = 0")
   ax[2].imshow(phase(result.fields[ref]), extent=ext, origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
   ax[2].set(title="retrieved phase")
   for a in ax:
       a.set(xlabel="x [µm]", ylabel="y [µm]", xlim=(-150, 150), ylim=(-150, 150))
   ax[0].set(xlim=(-400, 400), ylim=(-400, 400))
   fig.tight_layout()
```

To go from the field retrieved at the back focal plane to the phase on the SLM, give it to `focus_inverse` on a focal
grid of the SLM grid. Then the pixel pitch of the camera is that of `focus_grid`, which is set by the pitch of the SLM
grid, $\lambda f/(N p_\mathrm{SLM})$.

## References

1. R. W. Gerchberg and W. O. Saxton, Optik **35**, 237 (1972).
2. M. Pasienski and B. DeMarco, Opt. Express **16**, 2176 (2008).
3. D. L. Misell, J. Phys. D **6**, L6 (1973).
