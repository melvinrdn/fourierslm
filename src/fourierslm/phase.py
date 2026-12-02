"""Phase patterns for the SLM [rad].

The patterns are continuous, not wrapped, so they add. Wrap or quantize the sum only for display. Coordinates X and Y
are 1D, the arrays have the shape (len(Y), len(X)), and angles are in radians. An `angle` is the angle of the rays to
the optical axis, and a `rotation` turns a pattern about its center, counterclockwise. The sign convention is the plane
wave exp[i(kz − ωt)], so a pattern that grows along +X steers the beam toward +x.
"""

import numpy as np


def _xy(X, Y, center):
    """Coordinates relative to center, broadcast to (len(Y), len(X))."""
    return np.asarray(X)[None, :] - center[0], np.asarray(Y)[:, None] - center[1]


def lens(
    X: np.ndarray, Y: np.ndarray, wavelength: float, f: float, center: tuple[float, float] = (0.0, 0.0)
) -> np.ndarray:
    """Thin lens, −k(X² + Y²)/(2f).

    Parameters
    ----------
    X, Y : ndarray
        1D coordinates [m].
    wavelength : float
        Wavelength [m].
    f : float
        Focal length [m], positive for a converging lens.
    center : tuple of float, default (0, 0)
        Center of the lens [m].

    Returns
    -------
    ndarray
        Phase [rad].
    """
    x, y = _xy(X, Y, center)
    return -np.pi / (wavelength * f) * (x**2 + y**2)


def axicon(
    X: np.ndarray, Y: np.ndarray, wavelength: float, angle: float, center: tuple[float, float] = (0.0, 0.0)
) -> np.ndarray:
    """Axicon, −kR sin(angle), which focuses to a Bessel beam.

    Parameters
    ----------
    X, Y : ndarray
        1D coordinates [m].
    wavelength : float
        Wavelength [m].
    angle : float
        Half angle of the cone of rays [rad].
    center : tuple of float, default (0, 0)
        Apex [m].

    Returns
    -------
    ndarray
        Phase [rad].
    """
    x, y = _xy(X, Y, center)
    return -2 * np.pi / wavelength * np.sin(angle) * np.hypot(x, y)


def grating(X: np.ndarray, Y: np.ndarray, wavelength: float, angle: float, rotation: float = 0.0) -> np.ndarray:
    """Blazed grating, k sin(angle)·(X cos ψ + Y sin ψ), with ψ its rotation.

    Behind a lens of focal length f, it moves the focus to f sin(angle) along the azimuth ψ. `steer` takes the position
    of the focus instead.

    Parameters
    ----------
    X, Y : ndarray
        1D coordinates [m].
    wavelength : float
        Wavelength [m].
    angle : float
        Deflection angle [rad].
    rotation : float, default 0
        Rotation ψ of the grating [rad], which deflects along +x at 0 and along +y at π/2.

    Returns
    -------
    ndarray
        Phase [rad].
    """
    x, y = _xy(X, Y, (0.0, 0.0))
    return 2 * np.pi / wavelength * np.sin(angle) * (x * np.cos(rotation) + y * np.sin(rotation))


def steer(X: np.ndarray, Y: np.ndarray, wavelength: float, f: float, position: tuple[float, float]) -> np.ndarray:
    """Grating that moves the focus of a lens to a position, k(x₀X + y₀Y)/f.

    One call per focus gives the patterns of a hologram with several foci, for `multiplex`.

    Parameters
    ----------
    X, Y : ndarray
        1D coordinates [m].
    wavelength : float
        Wavelength [m].
    f : float
        Focal length of the lens after the SLM [m].
    position : tuple of float
        Position (x₀, y₀) of the focus in the back focal plane [m].

    Returns
    -------
    ndarray
        Phase [rad].
    """
    x, y = _xy(X, Y, (0.0, 0.0))
    return 2 * np.pi / (wavelength * f) * (position[0] * x + position[1] * y)


def vortex(
    X: np.ndarray, Y: np.ndarray, charge: float, center: tuple[float, float] = (0.0, 0.0), rotation: float = 0.0
) -> np.ndarray:
    """Vortex, ℓψ.

    Parameters
    ----------
    X, Y : ndarray
        1D coordinates [m].
    charge : float
        Topological charge ℓ, integer or fractional.
    center : tuple of float, default (0, 0)
        Center of the vortex [m].
    rotation : float, default 0
        Rotation of the vortex [rad], with its 2πℓ step at the azimuth π + rotation. It only shows for a fractional
        charge.

    Returns
    -------
    ndarray
        Phase [rad], with the azimuth ψ − rotation taken in (−π, π].
    """
    x, y = _xy(X, Y, center)
    psi = np.arctan2(y, x)
    if rotation:
        psi = np.angle(np.exp(1j * (psi - rotation)))
    return charge * psi


def binary(X: np.ndarray, Y: np.ndarray, period: float, depth: float = np.pi, rotation: float = 0.0) -> np.ndarray:
    """Binary grating, stripes of 0 and depth.

    Parameters
    ----------
    X, Y : ndarray
        1D coordinates [m].
    period : float
        Period, two stripes [m].
    depth : float, default π
        Phase of every other stripe [rad].
    rotation : float, default 0
        Rotation of the grating [rad], with stripes along y at 0.

    Returns
    -------
    ndarray
        Phase [rad], 0 on the stripe that starts at the origin.
    """
    x, y = _xy(X, Y, (0.0, 0.0))
    u = x * np.cos(rotation) + y * np.sin(rotation)
    return depth * (np.floor(2 * u / period + 1e-9) % 2)  # pixels on an edge go to the next stripe, not by rounding


def radial_step(
    X: np.ndarray,
    Y: np.ndarray,
    radius: float,
    inner: float = 0.0,
    outer: float = np.pi,
    center: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Phase step at a radius.

    Parameters
    ----------
    X, Y : ndarray
        1D coordinates [m].
    radius : float
        Radius of the step [m].
    inner, outer : float, default 0 and π
        Phase inside and outside the radius [rad].
    center : tuple of float, default (0, 0)
        Center of the step [m].

    Returns
    -------
    ndarray
        Phase [rad].
    """
    x, y = _xy(X, Y, center)
    return np.where(x**2 + y**2 <= radius**2, inner, outer)


def _shares(patterns, powers):
    """Share s_i ∝ √P_i of the SLM that each pattern takes, so that its power comes out ∝ P_i."""
    P = np.ones(len(patterns)) if powers is None else np.asarray(powers, float)
    if P.shape != (len(patterns),) or (P < 0).any() or not P.any():
        raise ValueError("give one power per pattern, none negative and not all 0")
    s = np.sqrt(P)
    return s / s.sum()


def multiplex(
    X: np.ndarray,
    Y: np.ndarray,
    patterns: list,
    powers: list | None = None,
    *,
    cell: float = 1,
    rotation: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Several patterns on one SLM, each on a random part of a grid of square cells.

    The random mask encoding of Davis and Cottrell, Opt. Lett. 19, 496 (1994). Each cell takes one pattern, drawn with
    the probability s_i ∝ √P_i, so that the field of pattern i holds the share s_i of the beam and its power at the
    focus is proportional to P_i. The rest of the light goes to a halo about λf/(cell·pitch) wide. The grid turns by
    `rotation` about the axis, and each cell keeps its draw when it turns. Turn the grid with the patterns to turn the
    hologram rigidly.

    Parameters
    ----------
    X, Y : ndarray
        1D coordinates [m].
    patterns : list of ndarray or float
        Phase patterns to multiplex [rad], such as those of `steer` to several foci.
    powers : list of float, optional
        Power of each pattern at the focus, in any units. Equal by default.
    cell : float, default 1
        Side of the square cells [pixels].
    rotation : float, default 0
        Rotation of the grid of cells about the axis [rad].
    seed : int, default 0
        Seed of the random draws.

    Returns
    -------
    ndarray
        Phase [rad], on each cell that of its pattern.

    Raises
    ------
    ValueError
        If the powers do not match the patterns, are negative or all 0.
    """
    s = _shares(patterns, powers)
    X, Y = np.asarray(X)[None, :], np.asarray(Y)[:, None]
    side = cell * abs(X[0, 1] - X[0, 0])
    U, V = X * np.cos(rotation) + Y * np.sin(rotation), -X * np.sin(rotation) + Y * np.cos(rotation)
    h = int(np.hypot(np.abs(X).max(), np.abs(Y).max()) / side) + 2  # half side of the table, beyond the farthest cell
    table = np.random.default_rng(seed).random((2 * h, 2 * h))  # one draw per cell, indexed by its position
    # pixels on an edge of a cell go to the next cell, not by rounding
    draw = table[np.floor(V / side + 1e-9).astype(int) + h, np.floor(U / side + 1e-9).astype(int) + h]
    choice = np.minimum(np.searchsorted(np.cumsum(s), draw, side="right"), len(s) - 1)
    return np.select([choice == i for i in range(len(s))], patterns)


def multiplex_mean(patterns: list, powers: list | None = None) -> np.ndarray:
    """Mean of exp(iφ) over the random cells of `multiplex`, Σ s_i·exp(iφ_i).

    The field of a multiplexed hologram without its halo: the patterns with their shares s_i of the beam, as if each
    cell were split between them. Give ``np.sqrt(intensity) * multiplex_mean(patterns, powers)`` to `propagate` in
    place of `fourierslm.slm_field`.

    Parameters
    ----------
    patterns, powers
        As in `multiplex`.

    Returns
    -------
    ndarray
        Complex transmission, of modulus at most 1.

    Raises
    ------
    ValueError
        If the powers do not match the patterns, are negative or all 0.
    """
    return sum(s * np.exp(1j * np.asarray(p)) for s, p in zip(_shares(patterns, powers), patterns, strict=True))


def double_phase(
    field: np.ndarray, beam: np.ndarray, percentile: float = 100.0, region: np.ndarray | None = None, cell: int = 1
) -> np.ndarray:
    """Phase that writes a complex field on the SLM, by the double-phase checkerboard of Arrizón et al.

    The transmission a·exp(iψ), with ψ the phase of the field and a = abs(field)/√beam scaled to [0, 1], becomes
    ψ + arccos a and ψ − arccos a on the two halves of a checkerboard. Two neighbouring cells average to a·exp(iψ), and
    the rest goes to four orders at (±λf/(2·cell·pitch), ±λf/(2·cell·pitch)) in the focal plane, away from a target near
    the axis. The SLM only attenuates, so the field comes out up to a factor, V. Arrizón et al., J. Opt. Soc. Am. A 24,
    3500 (2007).

    Parameters
    ----------
    field : ndarray
        Field wanted just after the SLM, in any units, such as `propagate.focus_inverse` of a target at the focus.
    beam : ndarray
        Intensity of the beam on the SLM [W/m²], of the same shape.
    percentile : float, default 100
        Percentile of abs(field)/√beam that becomes a = 1, larger values are clipped. 100 clips nothing and gives the
        best fidelity, lower values trade fidelity for efficiency.
    region : ndarray, optional
        Boolean mask of the pixels where the percentile is taken, the whole SLM by default. A disk keeps the clip level
        when the target turns.
    cell : int, default 1
        Side of the cells of the checkerboard [pixels]. Larger cells suffer less from the crosstalk between pixels, and
        their orders come closer to the axis.

    Returns
    -------
    ndarray
        Phase [rad].
    """
    amp = np.sqrt(np.asarray(beam, float))
    ratio = np.divide(np.abs(field), amp, out=np.zeros(amp.shape), where=amp > 0)
    a = np.clip(ratio / np.percentile(ratio if region is None else ratio[region], percentile), 0, 1)
    iy, ix = np.indices(a.shape)
    return np.angle(field) + np.where((iy // cell + ix // cell) % 2, -1.0, 1.0) * np.arccos(a)


def wrap(phase: np.ndarray) -> np.ndarray:
    """Wrap a phase into [0, 2π).

    Parameters
    ----------
    phase : ndarray
        Phase [rad].

    Returns
    -------
    ndarray
        Phase modulo 2π [rad].
    """
    return np.mod(phase, 2 * np.pi)


def quantize(phase: np.ndarray, bits: int) -> np.ndarray:
    """Round a phase to the gray levels of an SLM.

    Parameters
    ----------
    phase : ndarray
        Phase [rad].
    bits : int
        Bit depth of the SLM, 2^bits levels over 2π.

    Returns
    -------
    ndarray
        Phase on the levels 2πn/2^bits, n = 0 … 2^bits − 1 [rad]. 2π rounds to 0.
    """
    levels = 2**bits
    return 2 * np.pi / levels * (np.round(wrap(phase) * levels / (2 * np.pi)) % levels)
