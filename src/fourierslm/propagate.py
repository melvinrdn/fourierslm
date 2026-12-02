"""Propagation from the SLM to the back focal plane of a lens, and in free space.

The SLM sits at a distance L in front of a lens of focal length f. In the back focal plane the field is the FT of the
field on the SLM times a curvature, Goodman (5-19),

    E(x, y) = 1/(iλf) · exp[ik(1 − L/f)(x² + y²)/(2f)] ∬ E(X, Y) exp[−ik(xX + yY)/f] dX dY
            = k/(if) · exp[ik(1 − L/f)(x² + y²)/(2f)] · E(k_X = kx/f, k_Y = ky/f),

with the unitary FT E(k_X, k_Y) = 1/(2π) ∬ E(X, Y) exp[−i(k_X X + k_Y Y)] dX dY. The other planes follow by `free`.
The plane wave is exp[i(kz − ωt)], fields are in √(W/m²) so that ``abs(E)**2`` is the intensity, and the constant phase
exp[ik(L + f)] is left out. Coordinates are 1D and arrays have the shape (len(Y), len(X)). `focus` takes one FFT on
the grids of `fourierslm.focus_grid`, and the matrix Fourier transform of `MatrixFourierTransform` on any other, such as
a fine focal window, or where it is the cheaper of the two. Complex64 fields are propagated in complex64, which is about
twice as fast, and FFTs run on every core.
"""

import numpy as np
import scipy.fft


def _dtype(E):
    """Complex dtype of the computation, complex64 only for single-precision input."""
    return np.result_type(E, np.complex64)


def _expi(phi, dtype):
    """exp(iφ) in dtype, from a float64 phase, by cos and sin (several times faster than a complex exp)."""
    phi = phi.astype(np.finfo(dtype).dtype, copy=False)
    out = np.empty(phi.shape, dtype)
    np.cos(phi, out=out.real)
    np.sin(phi, out=out.imag)
    return out


def _fft_size(n):
    """Smallest even FFT-friendly size ≥ n."""
    m = scipy.fft.next_fast_len(n)
    while m % 2:
        m = scipy.fft.next_fast_len(m + 1)
    return m


_FFT_COST = 15.0  # time of an FFT per N²·log₂N over that of the matrix FT per operation, from the benchmark


def _step(u):
    """Spacing of uniform coordinates."""
    return (u[-1] - u[0]) / (len(u) - 1)


def _on_axis(u, step):
    """Whether u is (i − len(u) // 2)·step, the axis on index len(u) // 2."""
    return np.allclose(u, (np.arange(len(u)) - len(u) // 2) * step, rtol=1e-9, atol=1e-9 * abs(step))


def _mft_cost(X, Y, x, y):
    """Operations of the two matrix products of the matrix FT, in the cheaper order."""
    nx, ny, mx, my = len(X), len(Y), len(x), len(y)
    return min(my * nx * (ny + mx), mx * ny * (nx + my))


def _fft_size_of(X, Y, x, y, wavelength, f):
    """Side N of the FFT that samples the SLM on (x, y), or None where `focus` takes the matrix FT.

    The FFT needs the grids of `slm_grid` and `focus_grid`, or a window of them, and is taken only if it costs less.
    """
    sizes = len(X), len(Y), len(x), len(y)
    if min(sizes) < 2:
        return None
    pitch, d = _step(X), _step(x)
    N = round(wavelength * f / (pitch * d)) if pitch * d > 0 else 0
    if N % 2 or N < max(sizes) or N**2 * np.log2(N) * _FFT_COST > _mft_cost(X, Y, x, y):
        return None
    d = wavelength * f / (N * pitch)
    return N if _on_axis(X, pitch) and _on_axis(Y, pitch) and _on_axis(x, d) and _on_axis(y, d) else None


def _axis(X, x, N, k, c, dtype):
    """Along one axis of an FFT of side N: slices of the SLM and of the focal samples, and their phase factors."""
    n, m = len(X), len(x)
    a, b = N // 2 - n // 2, N // 2 - m // 2  # first SLM pixel and first focal sample in the grid of N
    sign = (-1.0) ** np.arange(a, a + n)  # with the signs after the FFT, puts the axis on index N // 2 in both planes
    after = ((-1.0) ** (np.arange(b, b + m) + N // 2) * np.exp(1j * k * c * x**2)).astype(dtype)
    return slice(a, a + n), slice(b, b + m), sign, after


def _geometry(X, Y, x, y, wavelength, f, slm_distance, N, dtype):
    """Slices, signs and phase factors that `focus` and `focus_inverse` share on an FFT of side N, and the scale."""
    k = 2 * np.pi / wavelength
    c = (1 - (f if slm_distance is None else slm_distance) / f) / (2 * f)  # curvature exp(ikc·x²)
    return _axis(Y, y, N, k, c, dtype), _axis(X, x, N, k, c, dtype), _step(X) ** 2 / (1j * wavelength * f)


def _transform(X, Y, x, y, wavelength, f, slm_distance):
    """`focus` and `focus_inverse` on these grids as two functions of the field, with the matrix FT built once."""
    if _fft_size_of(X, Y, x, y, wavelength, f) is None:
        mft = MatrixFourierTransform(X, Y, x, y, wavelength, f, slm_distance)
        return mft.focus, mft.focus_inverse
    grids = (X, Y, x, y, wavelength, f, slm_distance)
    return (lambda E: focus(E, *grids)), (lambda G: focus_inverse(G, *grids))


def focus(
    E: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    wavelength: float,
    f: float,
    slm_distance: float | None = None,
) -> np.ndarray:
    """Field in the back focal plane of the lens.

    The FT of the field on the SLM, with the prefactor 1/(iλf) and the curvature exp[ik(1 − L/f)(x² + y²)/(2f)]. On the
    grids of `fourierslm.slm_grid` and `fourierslm.focus_grid`, it takes one FFT of the SLM field zero-padded to N × N,
    with N read from the pitch λf/(N·pitch) of x, so the padding is chosen once. On any other grids, such as a fine
    focal window, or where it costs less, as on a small window of a large N, it takes the matrix FT of
    `MatrixFourierTransform`, better built once for many fields. Both give the same field.

    Parameters
    ----------
    E : ndarray
        Field on the SLM [√(W/m²)], shape (len(Y), len(X)).
    X, Y : ndarray
        Coordinates on the SLM [m], from `fourierslm.slm_grid`.
    x, y : ndarray
        Coordinates at the focus [m], from `fourierslm.focus_grid` or any uniform grid.
    wavelength : float
        Wavelength [m].
    f : float
        Focal length of the lens [m].
    slm_distance : float, optional
        Distance L from the SLM to the lens [m], f by default.

    Returns
    -------
    ndarray
        Field [√(W/m²)], shape (len(y), len(x)).
    """
    N = _fft_size_of(X, Y, x, y, wavelength, f)
    if N is None:
        return MatrixFourierTransform(X, Y, x, y, wavelength, f, slm_distance).focus(E)
    dtype = _dtype(E)
    (sy, ty, sign_y, after_y), (sx, tx, sign_x, after_x), scale = _geometry(
        X, Y, x, y, wavelength, f, slm_distance, N, dtype
    )
    G = np.zeros((N, N), dtype)
    view = G[sy, sx]
    np.multiply(E, sign_y[:, None], out=view)
    view *= (sign_x * scale).astype(dtype)
    G = scipy.fft.fft2(G, overwrite_x=True, workers=-1)[ty, tx]
    return G * after_y[:, None] * after_x


def focus_inverse(
    G: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    wavelength: float,
    f: float,
    slm_distance: float | None = None,
) -> np.ndarray:
    """Field on the SLM that `focus` maps to the field G.

    The inverse of `focus` when (x, y) is the whole focal plane (``pad=1``, no window). With a larger pad or a window,
    it keeps what `focus` can see of the field on the SLM, so that ``focus_inverse(focus(E))`` is E without the spatial
    frequencies the window leaves out. It is the adjoint of `focus` times the area of a focal sample over that of an
    SLM pixel, which makes the two inverse of each other in the first case. Like `focus`, it takes one FFT or the
    matrix FT, depending on the grids.

    Parameters
    ----------
    G : ndarray
        Field in the back focal plane [√(W/m²)], shape (len(y), len(x)).
    X, Y, x, y, wavelength, f, slm_distance
        As in `focus`.

    Returns
    -------
    ndarray
        Field [√(W/m²)] on the SLM, shape (len(Y), len(X)).
    """
    N = _fft_size_of(X, Y, x, y, wavelength, f)
    if N is None:
        return MatrixFourierTransform(X, Y, x, y, wavelength, f, slm_distance).focus_inverse(G)
    dtype = _dtype(G)
    (sy, ty, sign_y, after_y), (sx, tx, sign_x, after_x), scale = _geometry(
        X, Y, x, y, wavelength, f, slm_distance, N, dtype
    )
    H = np.zeros((N, N), dtype)
    np.multiply(G, np.conj(after_y)[:, None] * np.conj(after_x), out=H[ty, tx])
    E = scipy.fft.ifft2(H, overwrite_x=True, workers=-1)[sy, sx]
    E *= sign_y[:, None]
    E *= (sign_x / scale).astype(dtype)
    return E


class MatrixFourierTransform:
    """`focus` and `focus_inverse` on any grids by two matrix products, with the kernels built once for many fields.

    The matrix Fourier transform of Soummer et al., Opt. Express 15, 15935 (2007), with kernels that carry the
    prefactor and the curvature of `focus`, so that a window of a few hundred µm can be sampled every µm. `focus` uses
    it by itself where the FFT cannot go or costs more. Build it once to propagate many fields through the same grids.
    A call costs about len(y)·len(X)·(len(Y) + len(x)) operations, so the FFT of `focus` stays faster for the whole
    focal plane.

    Parameters
    ----------
    X, Y : ndarray
        Coordinates on the SLM [m], uniformly spaced, of any lengths.
    x, y : ndarray
        Coordinates at the focus [m], uniformly spaced, of any lengths and spacing.
    wavelength : float
        Wavelength [m].
    f : float
        Focal length of the lens [m].
    slm_distance : float, optional
        Distance L from the SLM to the lens [m], f by default.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        wavelength: float,
        f: float,
        slm_distance: float | None = None,
    ):
        k = 2 * np.pi / wavelength
        c = (1 - (f if slm_distance is None else slm_distance) / f) / (2 * f)  # curvature exp(ikc·x²)
        area = abs(_step(X) * _step(Y))  # of an SLM pixel
        Kx = _expi(k * (c * x**2 - np.outer(X, x) / f), np.complex128) * (area / (1j * wavelength * f))
        Ky = _expi(k * (c * y[:, None] ** 2 - np.outer(y, Y) / f), np.complex128)
        self._kernels = Ky, Kx
        self._inverse = abs(_step(x) * _step(y)) / area * Ky.conj().T, Kx.conj().T

    def focus(self, E: np.ndarray) -> np.ndarray:
        """Field in the back focal plane, as `fourierslm.propagate.focus`.

        Parameters
        ----------
        E : ndarray
            Field on the SLM [√(W/m²)], shape (len(Y), len(X)).

        Returns
        -------
        ndarray
            Field [√(W/m²)], shape (len(y), len(x)).
        """
        Ky, Kx = (K.astype(_dtype(E), copy=False) for K in self._kernels)
        return np.linalg.multi_dot([Ky, E, Kx])  # in the cheaper order

    def focus_inverse(self, G: np.ndarray) -> np.ndarray:
        """Field on the SLM that `focus` maps to G, as `fourierslm.propagate.focus_inverse`.

        The adjoint of `focus` times the area of a focal sample over that of an SLM pixel. ``focus_inverse(focus(E))``
        is E when the window holds the whole focal field, with samples at most λf/(n·pitch) apart.

        Parameters
        ----------
        G : ndarray
            Field in the back focal plane [√(W/m²)], shape (len(y), len(x)).

        Returns
        -------
        ndarray
            Field [√(W/m²)] on the SLM, shape (len(Y), len(X)).
        """
        Ky, Kx = (K.astype(_dtype(G), copy=False) for K in self._inverse)
        return np.linalg.multi_dot([Ky, G, Kx])


def _transfer(shape, pitch, wavelength, zs, bandlimit, dtype):
    """Yield the transfer function of `free`, on the FFT grid of an array of this shape, for each distance in zs."""
    ny, nx = shape
    k = 2 * np.pi / wavelength
    fx, fy = scipy.fft.fftfreq(nx, pitch)[None, :], scipy.fft.fftfreq(ny, pitch)[:, None]
    s2 = (wavelength * fx) ** 2 + (wavelength * fy) ** 2
    propagating = s2 < 1
    kz_minus_k = -k * s2 / (1 + np.sqrt(np.where(propagating, 1 - s2, 1)))  # without the cancellation of k_z − k
    for z in zs:
        keep = propagating
        if bandlimit:
            keep = keep & (wavelength * np.abs(fx) * np.hypot(1, 2 * z / (nx * pitch)) <= 1)
            keep &= wavelength * np.abs(fy) * np.hypot(1, 2 * z / (ny * pitch)) <= 1
        H = _expi(z * kz_minus_k, dtype)
        H *= keep
        yield H


def free(E: np.ndarray, pitch: float, wavelength: float, z: float | np.ndarray, bandlimit: bool = True) -> np.ndarray:
    """Free-space propagation by z, angular spectrum on a fixed grid.

    The transfer function is exp[iz(k_z − k)], exact beyond the paraxial approximation, with the evanescent waves
    dropped. The grid is periodic, so keep the field away from its edges. A scan reuses the FFT of E, so it costs one
    inverse FFT per plane.

    Parameters
    ----------
    E : ndarray
        Field [√(W/m²)].
    pitch : float
        Pixel pitch [m].
    wavelength : float
        Wavelength [m].
    z : float or ndarray
        Distance [m], negative to propagate backward, one value or a 1D scan.
    bandlimit : bool, default True
        Cut the spatial frequencies the grid cannot sample at this distance, above 1/(λ√(1 + (2z/(N·pitch))²)) along
        each axis, Matsushima and Shimobaba, Opt. Express 17, 19662 (2009).

    Returns
    -------
    ndarray
        Field [√(W/m²)] on the same grid, shape (ny, nx) like E, or (len(z), ny, nx) for a scan.
    """
    zs = np.atleast_1d(z)
    dtype = _dtype(E)
    G = scipy.fft.fft2(E, workers=-1)
    out = np.empty((len(zs), *E.shape), dtype)
    for i, H in enumerate(_transfer(E.shape, pitch, wavelength, zs, bandlimit, dtype)):
        H *= G
        out[i] = scipy.fft.ifft2(H, overwrite_x=True, workers=-1)
    return out[0] if np.ndim(z) == 0 else out
