"""Analysis of a focal field: the phase around a circle, the OAM spectrum, and the size of a ring or a spot.

Fields are complex arrays of the shape (len(y), len(x)) on uniform 1D coordinates x and y, in any units, such as the
output of `propagate.focus` or of a phase retrieval. Azimuths are counterclockwise from +x in radians.
"""

import numpy as np
from scipy.ndimage import map_coordinates


def sample_on_circle(
    field: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    radius: float,
    n: int = 720,
    center: tuple[float, float] = (0.0, 0.0),
    start: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Field on a circle, by cubic interpolation of its real and imaginary parts.

    Parameters
    ----------
    field : ndarray
        Complex field, shape (len(y), len(x)).
    x, y : ndarray
        1D coordinates, uniformly spaced.
    radius : float
        Radius of the circle, in the units of x.
    n : int, default 720
        Number of samples, equally spaced in azimuth.
    center : tuple of float, default (0, 0)
        Center of the circle.
    start : float, default 0
        Azimuth of the first sample [rad].

    Returns
    -------
    azimuth : ndarray
        Azimuths from start to start + 2π, without the end [rad].
    values : ndarray
        Complex field at those azimuths.
    """
    azimuth = start + np.linspace(0, 2 * np.pi, n, endpoint=False)
    rows = (center[1] + radius * np.sin(azimuth) - y[0]) / (y[1] - y[0])
    cols = (center[0] + radius * np.cos(azimuth) - x[0]) / (x[1] - x[0])
    field = np.asarray(field)
    return azimuth, map_coordinates(field.real, [rows, cols], order=3) + 1j * map_coordinates(
        field.imag, [rows, cols], order=3
    )


def phase_winding(
    field: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    radius: float,
    n: int = 720,
    center: tuple[float, float] = (0.0, 0.0),
) -> int:
    """Topological charge enclosed by a circle, the number of turns of the phase around it.

    An integer for any field that does not vanish on the circle, 0 for a fractional vortex, whose phase steps back at
    its cut. The phase must change by less than π between two samples, so a sharp phase needs a larger n.
    `azimuthal_phase_slope` measures a fractional charge.

    Parameters
    ----------
    field, x, y, radius, n, center
        As in `sample_on_circle`.

    Returns
    -------
    int
        Turns of the phase, counterclockwise.
    """
    _, v = sample_on_circle(field, x, y, radius, n, center)
    return round(np.sum(np.angle(np.roll(v, -1) / v)) / (2 * np.pi))


def azimuthal_phase_slope(
    field: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    radius: float,
    rotation: float = 0.0,
    exclude: float = 0.35,
    n: int = 720,
    center: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Slope dφ/dψ of the phase around a circle, the charge ℓ of a vortex exp(iℓψ), integer or fractional.

    A straight-line fit of the unwrapped phase against the azimuth ψ, weighted by the amplitude. The azimuth starts at
    the step of a fractional vortex, π + rotation as in `fourierslm.phase.vortex`, and `exclude` on each side of the
    step is left out of the fit.

    Parameters
    ----------
    field, x, y, radius
        As in `sample_on_circle`.
    rotation : float, default 0
        Rotation of the vortex [rad], its step at the azimuth π + rotation.
    exclude : float, default 0.35
        Half width of the azimuths left out around the step [rad].
    n, center
        As in `sample_on_circle`.

    Returns
    -------
    slope : float
        Fitted slope [rad/rad].
    rms : float
        Root mean square of the residuals, weighted by the intensity [rad].
    """
    cut = np.pi + rotation
    azimuth, v = sample_on_circle(field, x, y, radius, n, center, start=cut)
    t = azimuth - cut
    keep = (t > exclude) & (t < 2 * np.pi - exclude)
    phase, weight = np.unwrap(np.angle(v[keep])), np.abs(v[keep])
    slope, intercept = np.polyfit(t[keep], phase, 1, w=weight)
    rms = np.sqrt(np.average((phase - slope * t[keep] - intercept) ** 2, weights=weight**2))
    return float(slope), float(rms)


def oam_spectrum(
    field: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    radii: np.ndarray,
    l_max: int = 4,
    n: int = 720,
    center: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Share of the power in each orbital angular momentum ℓ, from the azimuthal Fourier series of the field.

    On each circle the field is expanded in exp(iℓψ), and the powers are summed over the radii with the weight r, as an
    integral over the annulus they span. A fractional vortex exp(iαψ) gives sinc²(α − ℓ).

    Parameters
    ----------
    field, x, y
        As in `sample_on_circle`.
    radii : ndarray
        Radii of the circles, spanning the beam.
    l_max : int, default 4
        Largest ℓ in absolute value.
    n, center
        As in `sample_on_circle`.

    Returns
    -------
    ell : ndarray
        −l_max … l_max.
    power : ndarray
        Share of the power in each ℓ, summing to 1.
    """
    ell = np.arange(-l_max, l_max + 1)
    power = np.zeros(len(ell))
    for r in radii:
        _, v = sample_on_circle(field, x, y, r, n, center)
        power += np.abs(np.fft.fft(v)[ell % n] / n) ** 2 * r
    total = power.sum()
    return ell, power / total if total > 0 else power


def ring_radius(field: np.ndarray, x: np.ndarray, y: np.ndarray, bins: int = 400) -> float:
    """Radius of the brightest ring about the axis, the maximum of the azimuthal mean of the intensity.

    The mean is taken in `bins` rings out to a quarter of the largest radius of the grid, where a focal window holds
    its beam.

    Parameters
    ----------
    field, x, y
        As in `sample_on_circle`.
    bins : int, default 400
        Number of rings.

    Returns
    -------
    float
        Inner radius of the brightest ring, in the units of x.
    """
    r = np.hypot(*np.meshgrid(x, y)).ravel()
    edges = np.linspace(0, r.max() / 4, bins)
    i = np.digitize(r, edges)
    profile = np.bincount(i, np.abs(np.ravel(field)) ** 2, bins + 1)[1:-1] / np.maximum(
        np.bincount(i, minlength=bins + 1)[1:-1], 1
    )
    return float(edges[np.argmax(profile)])


def support_diameter(field: np.ndarray, x: np.ndarray, y: np.ndarray, level: float = 1e-3) -> float:
    """Diameter of the region where the intensity is above a level of its maximum, about its centroid.

    Parameters
    ----------
    field, x, y
        As in `sample_on_circle`.
    level : float, default 1e-3
        Fraction of the maximum intensity.

    Returns
    -------
    float
        Twice the largest distance from the centroid of the intensity to a point above the level, in the units of x.
    """
    I = np.abs(field) ** 2
    X, Y = np.meshgrid(x, y)
    cx, cy = (X * I).sum() / I.sum(), (Y * I).sum() / I.sum()
    return float(2 * np.hypot(X - cx, Y - cy)[I > level * I.max()].max())
