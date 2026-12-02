# API reference

## fourierslm

```{eval-rst}
.. autofunction:: fourierslm.slm_grid
.. autofunction:: fourierslm.focus_grid
.. autofunction:: fourierslm.slm_field
.. autofunction:: fourierslm.peak_power
```

## fourierslm.intensity

```{eval-rst}
.. automodule:: fourierslm.intensity
   :members: gaussian, flattop
```

## fourierslm.phase

```{eval-rst}
.. automodule:: fourierslm.phase
   :members: lens, axicon, grating, steer, vortex, binary, radial_step, multiplex, multiplex_mean, double_phase, wrap, quantize
```

## fourierslm.propagate

```{eval-rst}
.. automodule:: fourierslm.propagate
   :members: focus, focus_inverse, free

.. autoclass:: fourierslm.propagate.MatrixFourierTransform
   :members: focus, focus_inverse
```

## fourierslm.retrieval

```{eval-rst}
.. automodule:: fourierslm.retrieval
   :members: design, stack, complex_fidelity, Design, Stack
```

## fourierslm.analysis

```{eval-rst}
.. automodule:: fourierslm.analysis
   :members: sample_on_circle, phase_winding, azimuthal_phase_slope, oam_spectrum, ring_radius, support_diameter, centroid
```
