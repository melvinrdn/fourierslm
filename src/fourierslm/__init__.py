"""Fourier optics of a phase-only SLM: beam, phase patterns, propagation to a focus, phase retrieval and analysis."""

import numpy as np

from . import analysis, intensity, phase, propagate, retrieval
from .propagate import _fft_size, _step

__all__ = [
    "analysis",
    "focus_grid",
    "intensity",
    "peak_power",
    "phase",
    "propagate",
    "retrieval",
    "slm_field",
    "slm_grid",
]


def slm_grid(
    size: float | None = None, n: int | tuple[int, int] = 2048, *, pitch: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates on the SLM, a square of n × n pixels or a panel of nx × ny, with the axis on pixel n // 2.

    Choosing the grid. The size must hold the beam, at least 4 beam radii for a Gaussian. With the size fixed, the
    number of points sets the field of view at the focus, n·λf/(2·size). A bigger field of view needs more points. With
    n fixed, the size sets the detail at the focus, λf/(2·size). Finer detail needs a bigger size, and 20 times the beam
    radius gives about 0.08·w₀. Give `pitch` instead of `size` when the SLM pixels matter, as for a real panel,
    stochastic holograms or quantization. The values at the focus are for the default pad 2 of `focus_grid`.

    A real panel is ``slm_grid(n=(1920, 1200), pitch=8e-6)``. Its axis is on pixel (960, 600), half a pixel from the
    center of the panel. Other conventions, such as the centered linspace of an SLM driver, work as well, since every
    function takes any uniform 1D coordinates. `propagate.focus` then takes the matrix Fourier transform.

    Parameters
    ----------
    size : float, optional
        Width of the SLM along X [m], n·pitch. Give it or `pitch`.
    n : int or tuple of int, default 2048
        Number of pixels along each side, or (nx, ny) for a rectangular panel.
    pitch : float, optional
        Pixel pitch [m], instead of `size`.

    Returns
    -------
    X, Y : ndarray
        Coordinates (i − n // 2)·pitch of the pixels i = 0 … n − 1 [m], of lengths nx and ny.

    Raises
    ------
    ValueError
        If both or neither of `size` and `pitch` are given.
    """
    if (size is None) == (pitch is None):
        raise ValueError("give size or pitch, not both")
    nx, ny = (n, n) if np.ndim(n) == 0 else n
    pitch = size / nx if pitch is None else pitch
    return (np.arange(nx) - nx // 2) * pitch, (np.arange(ny) - ny // 2) * pitch


def focus_grid(
    X: np.ndarray, Y: np.ndarray, wavelength: float, f: float, pad: float = 2, window: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates at the focus of the lens, on which `propagate.focus` takes one FFT.

    A square of n × n samples, with n the longer side of the SLM in pixels. The pitch is λf/(N·pitch), with N the side
    of the zero-padded FFT, pad·n rounded up to an even FFT-friendly size. The n samples around the axis are kept, so
    the window is n·λf/(N·pitch). With pad 2, the pitch is λf/(2·size) and the window is the central half of the plane
    the SLM reaches, λf/pitch. With pad 1, it is the whole plane at twice the pitch. `window` keeps a smaller square
    around the axis, so that `propagate.focus` computes only that part, as before a scan through the focus by
    `propagate.free`. Any other uniform x and y work too, such as ``np.arange(-200, 201) * 1e-6`` for samples finer
    than the FFT gives, and `propagate.focus` then takes the matrix Fourier transform.

    Parameters
    ----------
    X, Y : ndarray
        Coordinates on the SLM [m], from `slm_grid`.
    wavelength : float
        Wavelength [m].
    f : float
        Focal length of the lens [m].
    pad : float, default 2
        Zero padding of the FFT, N over n.
    window : float, optional
        Side of the square kept around the axis [m], the n samples by default.

    Returns
    -------
    x, y : ndarray
        Coordinates [m], x = y, with the axis on index len(x) // 2.

    Raises
    ------
    ValueError
        If the pitches of X and Y differ.
    """
    pitch = _step(X)
    if not np.isclose(_step(Y), pitch):
        raise ValueError("focus_grid needs the same pitch along X and Y. Choose x and y freely otherwise")
    n = max(len(X), len(Y))
    N = _fft_size(int(np.ceil(pad * n)))
    x = (np.arange(n) - n // 2) * (wavelength * f / (N * pitch))
    if window is not None:
        x = x[np.abs(x) <= window / 2]
    return x, x.copy()


def slm_field(intensity: np.ndarray, phase: np.ndarray | float) -> np.ndarray:
    """Field on the SLM, √I·exp(iφ).

    Fields are in √(W/m²), so ``abs(E)**2`` is the intensity [W/m²], on the SLM and in every plane after it.

    Parameters
    ----------
    intensity : ndarray
        Intensity of the beam [W/m²], from the `intensity` module.
    phase : ndarray or float
        Phase written by the SLM [rad], from the `phase` module.

    Returns
    -------
    ndarray
        Complex field [√(W/m²)].
    """
    return np.sqrt(intensity) * np.exp(1j * np.asarray(phase))


def peak_power(energy: float, duration: float) -> float:
    """Peak power of a Gaussian pulse, √(4 ln 2/π)·energy/duration ≈ 0.94·energy/duration.

    Give it as the power of the `intensity` functions to get the peak intensity.

    Parameters
    ----------
    energy : float
        Energy of the pulse [J].
    duration : float
        FWHM of the intensity in time [s].

    Returns
    -------
    float
        Peak power [W].
    """
    return np.sqrt(4 * np.log(2) / np.pi) * energy / duration
