"""Iterative phase retrieval on the grids of `fourierslm`, for simulated and measured intensities alike.

`design` finds the phase of the SLM that makes a wanted intensity in the back focal plane of the lens, by the
Gerchberg-Saxton family of algorithms. `stack` finds the complex field in every plane of a stack of intensity images at
known distances, by the multi-plane algorithm of Misell. A stack from `propagate.free` or from a camera goes through
the same call. Fields and intensities are in the units of `propagate`, and single-precision input runs in complex64.
"""

from typing import NamedTuple

import numpy as np
import scipy.fft

from . import propagate

_METHODS = ("gs", "weighted", "mraf", "complex")


class Design(NamedTuple):
    """Result of `design`.

    Attributes
    ----------
    phase : ndarray
        Phase to write on the SLM [rad], to give to `slm_field`.
    field : ndarray
        Field it makes on the focal grid [√(W/m²)].
    cost_history : ndarray
        Cost of each iteration, the mean square error of the amplitude on the region that is scored, or
        1 − `complex_fidelity` for ``method="complex"``, shape (iterations,).
    iterations : int
        Number of iterations run.
    """

    phase: np.ndarray
    field: np.ndarray
    cost_history: np.ndarray
    iterations: int


class Stack(NamedTuple):
    """Result of `stack`.

    Attributes
    ----------
    fields : ndarray
        Retrieved field on each plane [√(W/m²) for intensities in W/m²], shape (n_planes, ny, nx).
    corr : ndarray
        Correlation of the intensity of each field with the intensity given, shape (n_planes,).
    cost_history : ndarray
        Mean square error of the amplitude on each plane at each iteration, shape (n_planes, iterations).
    iterations : int
        Number of iterations run.
    """

    fields: np.ndarray
    corr: np.ndarray
    cost_history: np.ndarray
    iterations: int


def _phasor(F):
    """F/|F|, which is 1 where F is 0, much faster than exp(i·angle(F))."""
    a = np.abs(F)
    return np.divide(F, a, out=np.ones_like(F), where=a > 0)


def _smooth_phase(shape, seed, cutoff=0.1):
    """Random phase in [0, 2π) with spatial frequencies below cutoff × Nyquist, a start that does not stagnate.

    Per-pixel noise is a rough start which the iterations often cannot smooth out.
    """
    noise = np.random.default_rng(seed).standard_normal(shape)
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(shape[1]), np.fft.fftfreq(shape[0])))
    smooth = scipy.fft.ifft2(scipy.fft.fft2(noise) * (f <= cutoff / 2)).real
    smooth -= smooth.min()
    return smooth / max(smooth.max(), 1e-300) * 2 * np.pi


def complex_fidelity(field: np.ndarray, target: np.ndarray, region: np.ndarray | None = None) -> float:
    """Overlap ``|⟨target, field⟩|² / (⟨field, field⟩⟨target, target⟩)`` of two complex fields.

    It depends on the phase as well as the amplitude, and not on a global complex factor.

    Parameters
    ----------
    field, target : ndarray
        Complex arrays of the same shape.
    region : ndarray, optional
        Boolean or [0, 1] mask, the fields are compared where it is above 0. The whole array by default.

    Returns
    -------
    float
        1 if field is proportional to target on the region, 0 if either vanishes there.
    """
    if region is not None:
        field, target = field[region > 0], target[region > 0]
    den = np.vdot(field, field).real * np.vdot(target, target).real
    return float(abs(np.vdot(target, field)) ** 2 / den) if den > 0 else 0.0


def design(
    beam: np.ndarray,
    target: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    wavelength: float,
    f: float,
    slm_distance: float | None = None,
    *,
    method: str = "gs",
    region: np.ndarray | None = None,
    mixing: float = 0.9,
    phase_guess: np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1e-6,
    seed: int = 0,
) -> Design:
    """Phase of the SLM that makes the target in the back focal plane, by Gerchberg-Saxton iterations.

    Each iteration propagates the field of the SLM to the focal plane by `propagate.focus`, imposes the target there,
    propagates it back by `propagate.focus_inverse` and imposes the beam on the SLM, keeping the phases. The geometry
    is that of `propagate.focus`, so the phase returned gives the field of the result when put in `slm_field` and
    `propagate.focus`. With ``pad=1`` in `focus_grid` the two propagations are exact inverses and an iteration costs two
    FFTs of n × n. The default pad of 2 costs four times as much. On other grids, such as a fine focal window, the
    iterations take the matrix FT, built once.

    The methods differ in the constraint at the focus:

    - ``"gs"``: the amplitude of the target everywhere.
    - ``"weighted"``: the amplitude of the target where it is above 0, with weights that correct the bright regions
      being reproduced better than the dim ones, and free elsewhere.
    - ``"mraf"``: the amplitude of the target on `region`, and the amplitude reached times `mixing` outside, Pasienski
      and DeMarco, Opt. Express 16, 2176 (2008). A mixing close to 1 fits the region better and sends more light
      outside, close to 0 it recovers ``"gs"``.
    - ``"complex"``: the complex target on `region`, up to a complex factor refitted at each iteration, and free
      outside. It is the choice when the phase of the target matters, as for a vortex.

    Parameters
    ----------
    beam : ndarray
        Intensity of the beam on the SLM [W/m²], from the `intensity` module.
    target : ndarray
        Wanted intensity on the focal grid, in any units, scaled here to the power of the beam. A complex field
        for ``method="complex"``.
    X, Y, x, y, wavelength, f, slm_distance
        As in `propagate.focus`.
    method : {"gs", "weighted", "mraf", "complex"}, default "gs"
        Constraint at the focus, see above.
    region : ndarray, optional
        Mask of the focal grid where the target is imposed, boolean or [0, 1], the signal region of ``"mraf"``.
        Required by ``"mraf"`` and ``"complex"``, and the part scored by the cost for the others.
    mixing : float, default 0.9
        Amplitude factor outside the region for ``"mraf"``, from 0 to 1.
    phase_guess : ndarray, optional
        Phase on the SLM to start from [rad]. By default a smooth random phase, and for ``"complex"`` the phase that
        `propagate.focus_inverse` gives for the target.
    max_iter : int, default 200
        Maximum number of iterations.
    tol : float, default 1e-6
        Stop when the cost changes by less than tol between two iterations.
    seed : int, default 0
        Seed of the random start.

    Returns
    -------
    Design
        Phase on the SLM, field on the focal grid, cost history and number of iterations.

    Raises
    ------
    ValueError
        If the method is unknown, `region` is missing, `mixing` is outside [0, 1], or max_iter is below 1.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}, got {method!r}")
    if method in ("mraf", "complex") and region is None:
        raise ValueError(f"method {method!r} needs a region")
    if not 0 <= mixing <= 1:
        raise ValueError("mixing must be between 0 and 1")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    forward, inverse = propagate._transform(X, Y, x, y, wavelength, f, slm_distance)
    amp = np.sqrt(np.asarray(beam))
    dtype = np.result_type(amp.dtype, np.complex64)
    sig = None if region is None else np.asarray(region) > 0

    if method == "complex":
        T = np.asarray(target, dtype)
        if phase_guess is None:
            phase_guess = np.angle(inverse(T))
        norm = np.vdot(T[sig], T[sig])

        def constrain(G):
            overlap = np.vdot(T[sig], G[sig])
            cost = 1 - abs(overlap) ** 2 / (np.vdot(G[sig], G[sig]).real * norm.real)
            G[sig] = overlap / norm * T[sig]
            return G, float(cost)

    else:
        area = (X[1] - X[0]) * (Y[1] - Y[0]) / ((x[1] - x[0]) * (y[1] - y[0]))  # SLM pixel over focal sample
        power = np.sum(beam) * abs(area)  # Σ|E|² on the focal grid
        T = np.clip(np.asarray(target, amp.dtype), 0, None)
        A = np.sqrt(T * float(power / T.sum()))
        scored = np.ones(A.shape, bool) if sig is None or not sig.any() else sig
        weight = np.ones_like(A)

        def constrain(G):
            nonlocal weight
            a = np.abs(G)
            cost = float(np.mean((a[scored] - A[scored]) ** 2))
            if method == "gs":
                wanted = A
            elif method == "weighted":
                weight = np.where(A > 0, weight * np.clip(A / np.maximum(a, 1e-12), 0.5, 2), weight)
                wanted = np.where(A > 0, weight * A, a)
            else:
                wanted = np.where(sig, A, mixing * a)
            return _phasor(G) * wanted, cost

    if phase_guess is None:
        phase_guess = _smooth_phase(amp.shape, seed)
    E = (amp * np.exp(1j * phase_guess)).astype(dtype)
    history, previous = [], None
    for _ in range(max_iter):
        G, cost = constrain(forward(E))
        history.append(cost)
        if previous is not None and abs(cost - previous) < tol:
            break
        previous = cost
        E = amp * _phasor(inverse(G))
    return Design(np.angle(E), forward(E), np.array(history), len(history))


def stack(
    intensities: np.ndarray,
    pitch: float,
    wavelength: float,
    z: np.ndarray,
    *,
    reference: int | None = None,
    phase_guess: np.ndarray | None = None,
    max_iter: int = 500,
    tol: float = 1e-14,
    seed: int = 0,
    bandlimit: bool = True,
) -> Stack:
    """Complex field on every plane of a stack of intensity images, by the multi-plane algorithm of Misell.

    The planes are connected by `propagate.free`, so the images are on one grid of pitch `pitch` and the field must
    stay away from its edges. Each iteration propagates the estimate to every plane, replaces the amplitude by that
    of the image, and averages the planes propagated back, which is one FFT in and one out per plane. It is done on the
    spectrum, with the transfer functions made once. The intensities may come from a simulation or a camera, with
    the background subtracted.

    Pass float32 intensities to run in complex64, about twice as fast. Choose the image size for the FFT, products of
    small primes such as 1024 or 1000 and not 1021, since a prime size is much slower.

    Parameters
    ----------
    intensities : ndarray
        Images on the planes, shape (n_planes, ny, nx). Negative values, left by a background subtraction, count as 0.
    pitch : float
        Pixel pitch of the images [m].
    wavelength : float
        Wavelength [m].
    z : ndarray
        Position of each plane along the beam [m], shape (n_planes,). Only the differences matter.
    reference : int, optional
        Plane where the start phase is set. By default the brightest one.
    phase_guess : ndarray, optional
        Phase on the reference plane to start from [rad]. By default a smooth random phase.
    max_iter : int, default 500
        Maximum number of iterations.
    tol : float, default 1e-14
        Stop when the mean cost changes by less than tol between two iterations.
    seed : int, default 0
        Seed of the random start.
    bandlimit : bool, default True
        As in `propagate.free`.

    Returns
    -------
    Stack
        Fields on the planes, their correlation with the images, cost history and number of iterations.

    Raises
    ------
    ValueError
        If the images are not a 3D stack matching z, or max_iter is below 1.

    Notes
    -----
    Like other error-reduction algorithms it can stagnate. If the cost stays well above the noise, run a few seeds
    and keep the lowest.
    """
    images = np.asarray(intensities)
    if images.ndim != 3 or len(z) != len(images):
        raise ValueError("intensities must have the shape (n_planes, ny, nx) and match z")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    images = np.clip(images if images.dtype.kind == "f" else images.astype(np.float32), 0, None)
    dtype = np.result_type(images.dtype, np.complex64)
    z = np.asarray(z, float)
    ref = int(np.argmax(images.max(axis=(1, 2)))) if reference is None else reference
    A = np.sqrt(images)
    H = list(propagate._transfer(images.shape[1:], pitch, wavelength, z - z[ref], bandlimit, dtype))
    if phase_guess is None:
        phase_guess = _smooth_phase(images.shape[1:], seed)
    G = scipy.fft.fft2((A[ref] * np.exp(1j * phase_guess)).astype(dtype), workers=-1)  # spectrum of the estimate

    cost = [[] for _ in A]
    previous = None
    for _ in range(max_iter):
        merged = np.zeros_like(G)
        for i, (a, h) in enumerate(zip(A, H, strict=True)):
            F = scipy.fft.ifft2(G * h, overwrite_x=True, workers=-1)
            cost[i].append(float(np.mean((np.abs(F) - a) ** 2)))
            F = _phasor(F)
            F *= a
            merged += scipy.fft.fft2(F, overwrite_x=True, workers=-1) * h.conj()
        G = merged / len(A)
        mean = np.mean([c[-1] for c in cost])
        if previous is not None and abs(mean - previous) < tol:
            break
        previous = mean
    fields = np.array([scipy.fft.ifft2(G * h, workers=-1) for h in H])
    corr = np.array(
        [np.corrcoef(np.abs(E).ravel() ** 2, im.ravel())[0, 1] for E, im in zip(fields, images, strict=True)]
    )
    return Stack(fields, corr, np.array(cost), len(cost[0]))
