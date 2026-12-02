import numpy as np
import pytest

from fourierslm import focus_grid, intensity, phase, propagate, slm_field, slm_grid

LAM, F, PITCH, W, P = 1030e-9, 0.2, 8e-6, 0.4e-3, 2.0
X, Y = slm_grid(n=512, pitch=PITCH)  # SLM edge at 5.1w
x, y = focus_grid(X, Y, LAM, F)
W0 = LAM * F / (np.pi * W)  # waist at the focus
ZR = np.pi * W0**2 / LAM
I0 = 2 * P / (np.pi * W0**2)


@pytest.fixture(autouse=True)
def fft_where_it_can(monkeypatch):
    """Take the FFT on every focal pair of grids, whatever its cost, so that the tests choose the method."""
    monkeypatch.setattr(propagate, "_FFT_COST", 0.0)


@pytest.fixture(scope="module")
def E():
    return slm_field(intensity.gaussian(X, Y, W, P), 0)


def analytic(x, y, z, L):
    """Gaussian beam, radius W0 and curvature (1 − L/F)/F in the back focal plane, then q0 → q0 + z."""
    k = 2 * np.pi / LAM
    q0 = 1 / ((1 - L / F) / F + 2j / (k * W0**2))
    return np.sqrt(I0) / 1j * q0 / (q0 + z) * np.exp(1j * k * (x[None, :] ** 2 + y[:, None] ** 2) / (2 * (q0 + z)))


def scan(E, z, half_width=1.6e-3, **kw):
    """Focal plane by focus on ±half_width, then free to the planes z, with its coordinates."""
    u, _ = focus_grid(X, Y, LAM, F, window=2 * half_width)
    return propagate.free(propagate.focus(E, X, Y, u, u, LAM, F, **kw), u[1] - u[0], LAM, z), u


@pytest.mark.parametrize("slm_distance", [None, 0.12])
def test_gaussian_focus(E, slm_distance):
    u, v = focus_grid(X, Y, LAM, F, window=6 * W0)
    G = propagate.focus(E, X, Y, u, v, LAM, F, slm_distance)
    ref = analytic(u, u, 0.0, F if slm_distance is None else slm_distance)
    assert np.allclose(G, ref, rtol=0, atol=1e-11 * np.abs(ref).max())


def test_window_is_the_crop_of_the_plane(E):
    G = propagate.focus(E, X, Y, x, y, LAM, F, 0.12)
    assert G.shape == (len(y), len(x)) == E.shape
    u, v = focus_grid(X, Y, LAM, F, window=2e-3)
    keep = np.abs(x) <= 1e-3
    assert np.array_equal(u, x[keep]) and u[len(u) // 2] == 0
    assert np.array_equal(propagate.focus(E, X, Y, u, v, LAM, F, 0.12), G[np.ix_(keep, keep)])


def test_pad_changes_the_sampling_not_the_field(E):
    """pad 1 has twice the pitch of pad 2, so every other sample of pad 2 is a sample of pad 1."""
    x1, y1 = focus_grid(X, Y, LAM, F, pad=1)
    G1, G2 = propagate.focus(E, X, Y, x1, y1, LAM, F), propagate.focus(E, X, Y, x, y, LAM, F)
    n = len(X)
    s1, s2 = slice(n // 4, 3 * n // 4), slice(0, n, 2)
    assert np.allclose(x1[s1], x[s2], rtol=1e-12, atol=0)
    assert np.allclose(G1[s1, s1], G2[s2, s2], rtol=0, atol=1e-12 * np.abs(G2).max())


def test_focus_takes_the_matrix_ft_on_other_grids(E):
    """Grids that are not a focal pair, an SLM grid centered between two pixels among them, take the matrix FT."""
    x_other, _ = focus_grid(X, Y, 800e-9, F)
    centered = X + PITCH / 2
    for Xs, Ys, xs, ys in ((X, Y, x_other, x_other), (X, Y, x, -y), (X, Y, x[:200], y[:200]), (centered, Y, x, y)):
        assert propagate._fft_size_of(Xs, Ys, xs, ys, LAM, F) is None
        mft = propagate.MatrixFourierTransform(Xs, Ys, xs, ys, LAM, F, 0.12)
        G = propagate.focus(E, Xs, Ys, xs, ys, LAM, F, 0.12)
        assert np.array_equal(G, mft.focus(E))
        assert np.array_equal(propagate.focus_inverse(G, Xs, Ys, xs, ys, LAM, F, 0.12), mft.focus_inverse(G))


def test_focus_takes_the_cheaper_of_fft_and_matrix_ft(E, monkeypatch):
    """The whole plane goes through the FFT and a window of a few samples through the matrix FT, to the same field."""
    monkeypatch.undo()
    assert propagate._fft_size_of(X, Y, x, y, LAM, F) == 2 * 512
    s = np.abs(x) <= 0.4e-3
    assert propagate._fft_size_of(X, Y, x[s], y[s], LAM, F) is None
    G = propagate.focus(E, X, Y, x, y, LAM, F, 0.12)[np.ix_(s, s)]
    assert np.allclose(propagate.focus(E, X, Y, x[s], y[s], LAM, F, 0.12), G, rtol=0, atol=1e-12 * np.abs(G).max())
    big, _ = focus_grid(X, Y, LAM, F, pad=16)
    assert propagate._fft_size_of(X, Y, big, big, LAM, F) is None  # an FFT of 8192 × 8192 for 512 × 512 samples


def test_focus_on_a_rectangular_slm_by_fft():
    """A panel of 128 × 96 is the square one with rows of zeros, on windows of different sides along x and y."""
    Xs, Ys = slm_grid(n=128, pitch=PITCH)
    Xr, Yr = slm_grid(n=(128, 96), pitch=PITCH)
    u, v = focus_grid(Xr, Yr, LAM, F)
    assert np.array_equal(u, focus_grid(Xs, Ys, LAM, F)[0])
    Er = random_field(128)[16:112]
    square = np.zeros((128, 128), complex)
    square[16:112] = Er
    for su, sv in ((slice(None), slice(None)), (slice(34, 95), slice(54, 75))):  # windows about the axis
        assert propagate._fft_size_of(Xr, Yr, u[su], v[sv], LAM, F) == 256
        ref = propagate.focus(square, Xs, Ys, u, v, LAM, F, 0.12)[sv, su]
        G = propagate.focus(Er, Xr, Yr, u[su], v[sv], LAM, F, 0.12)
        assert np.allclose(G, ref, rtol=0, atol=1e-12 * np.abs(ref).max())
        mft = propagate.MatrixFourierTransform(Xr, Yr, u[su], v[sv], LAM, F, 0.12)
        back = propagate.focus_inverse(G, Xr, Yr, u[su], v[sv], LAM, F, 0.12)
        assert np.allclose(back, mft.focus_inverse(G), rtol=0, atol=1e-12 * np.abs(back).max())
    Xt, Yt = slm_grid(n=(96, 128), pitch=PITCH)  # taller than wide
    G = propagate.focus(Er.T, Xt, Yt, u, v, LAM, F, 0.12)
    assert np.allclose(G, propagate.focus(square.T, Xs, Ys, u, v, LAM, F, 0.12), rtol=0, atol=1e-12 * np.abs(G).max())


def test_odd_n():
    Xo, Yo = slm_grid(n=301, pitch=PITCH)
    w, w0 = 0.2e-3, LAM * F / (np.pi * 0.2e-3)
    for pad in (2, 1.5):
        xo, yo = focus_grid(Xo, Yo, LAM, F, pad)
        I = np.abs(propagate.focus(slm_field(intensity.gaussian(Xo, Yo, w), 0), Xo, Yo, xo, yo, LAM, F)) ** 2
        assert I.shape == (301, 301)
        assert np.allclose(I, I.max() * np.exp(-2 * (xo[None, :] ** 2 + yo[:, None] ** 2) / w0**2), atol=1e-6 * I.max())


@pytest.mark.parametrize("pad", [1, 2])
def test_focus_conserves_power(E, pad):
    xp, yp = focus_grid(X, Y, LAM, F, pad)
    G = propagate.focus(E, X, Y, xp, yp, LAM, F, 0.12)
    p_slm = np.sum(np.abs(E) ** 2) * PITCH**2
    assert np.isclose(np.sum(np.abs(G) ** 2) * (xp[1] - xp[0]) ** 2, p_slm, rtol=1e-12)
    assert np.isclose(p_slm, P, rtol=1e-6)


def test_focus_matches_free_space_and_lens():
    """SLM at L ≠ f: FT with curvature against angular spectrum, thin lens, angular spectrum."""
    lam, L, n, N = 1e-6, 0.03, 2048, 900
    f = N * PITCH**2 / lam  # the pitch λf/(N·pitch) at the focus is then the SLM pitch
    Xs, Ys = slm_grid(n=n, pitch=PITCH)
    E = slm_field(intensity.gaussian(Xs, Ys, 0.25e-3), phase.vortex(Xs, Ys, 1))
    G = propagate.free(E, PITCH, lam, L) * np.exp(1j * phase.lens(Xs, Ys, lam, f))
    G = propagate.free(G, PITCH, lam, f)
    c = slice(n // 2 - 128, n // 2 + 128)  # the beam is zero outside
    s = slice(n // 2 - 40, n // 2 + 41)
    M = propagate.focus(E[c, c], Xs[c], Ys[c], Xs[s], Ys[s], lam, f, slm_distance=L)
    assert np.abs(G[s, s] - M).max() < 1e-3 * np.abs(M).max()


@pytest.mark.parametrize("slm_distance", [None, 0.12])
def test_free_scan_continues_focus(E, slm_distance):
    """A z scan by free from the focal window, against the analytic beam."""
    z = np.linspace(-2, 2, 5) * ZR
    fields, u = scan(E, z, slm_distance=slm_distance)
    s = np.abs(u) <= 3 * W0
    ref = np.array([analytic(u[s], u[s], zi, F if slm_distance is None else slm_distance) for zi in z])
    assert np.abs(fields[:, s][:, :, s] - ref).max() < 2e-6 * np.abs(ref).max()


def test_z_scan_intensity_and_gouy_phase(E):
    z = np.linspace(-3 * ZR, 3 * ZR, 13)
    fields, u = scan(E, z, half_width=2e-3)
    on_axis = fields[:, len(u) // 2, len(u) // 2]
    assert np.allclose(np.abs(on_axis) ** 2, I0 / (1 + (z / ZR) ** 2), rtol=5e-6)  # free is not paraxial
    assert np.allclose(np.angle(on_axis * np.exp(1j * (np.pi / 2 + np.arctan(z / ZR)))), 0, atol=2e-6)


def test_lens_on_the_slm_moves_the_focus(E):
    """A lens of focal length f_slm on the SLM moves the focus to z = −f²/f_slm."""
    f_slm = 20.0
    z = np.linspace(-6, 4, 201) * ZR
    fields, u = scan(E * np.exp(1j * phase.lens(X, Y, LAM, f_slm)), z, half_width=4e-3)
    on_axis = fields[:, len(u) // 2, len(u) // 2]
    assert abs(z[np.argmax(np.abs(on_axis))] + F**2 / f_slm) <= z[1] - z[0]


def test_free_is_unitary_and_reversible(E):
    G = propagate.free(E, PITCH, LAM, 0.05, bandlimit=False)
    assert np.isclose(np.sum(np.abs(G) ** 2), np.sum(np.abs(E) ** 2), rtol=1e-12)
    assert np.allclose(propagate.free(G, PITCH, LAM, -0.05, bandlimit=False), E, rtol=0, atol=1e-12 * np.abs(E).max())


def test_free_scan_and_single_planes_agree(E):
    z = np.array([-0.02, 0.0, 0.05])
    fields = propagate.free(E, PITCH, LAM, z)
    for i, zi in enumerate(z):
        assert np.array_equal(fields[i], propagate.free(E, PITCH, LAM, zi))


def test_free_zero_distance(E):
    assert np.allclose(propagate.free(E, PITCH, LAM, 0.0), E, rtol=0, atol=1e-12 * np.abs(E).max())


def test_complex64(E):
    E32 = E.astype(np.complex64)
    M = propagate.focus(E32, X, Y, x, y, LAM, F, slm_distance=0.12)
    assert M.dtype == np.complex64
    ref = propagate.focus(E, X, Y, x, y, LAM, F, slm_distance=0.12)
    assert np.abs(M - ref).max() < 1e-5 * np.abs(ref).max()
    assert propagate.free(E32, PITCH, LAM, 0.01).dtype == np.complex64


def random_field(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))


def test_focus_inverse_inverts_focus_on_the_whole_plane():
    Xs, Ys = slm_grid(n=128, pitch=PITCH)
    u, _ = focus_grid(Xs, Ys, LAM, F, pad=1)
    E = random_field(128)
    G = propagate.focus(E, Xs, Ys, u, u, LAM, F, 0.12)
    back = propagate.focus_inverse(G, Xs, Ys, u, u, LAM, F, 0.12)
    assert np.allclose(back, E, rtol=0, atol=1e-12 * np.abs(E).max())


@pytest.mark.parametrize(("pad", "window"), [(2, None), (1.5, 3e-3)])
def test_focus_inverse_is_the_adjoint_of_focus(pad, window):
    Xs, Ys = slm_grid(n=128, pitch=PITCH)
    u, _ = focus_grid(Xs, Ys, LAM, F, pad=pad, window=window)
    E, g = random_field(128), random_field(len(u), seed=1)
    lhs = np.vdot(g, propagate.focus(E, Xs, Ys, u, u, LAM, F))
    rhs = ((Xs[1] - Xs[0]) / (u[1] - u[0])) ** 2 * np.vdot(propagate.focus_inverse(g, Xs, Ys, u, u, LAM, F), E)
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)


@pytest.mark.parametrize("slm_distance", [None, 0.12])
def test_matrix_ft_matches_focus_and_focus_inverse(slm_distance):
    Xs, Ys = slm_grid(n=128, pitch=PITCH)
    u, _ = focus_grid(Xs, Ys, LAM, F)
    mft = propagate.MatrixFourierTransform(Xs, Ys, u, u, LAM, F, slm_distance)
    E, G = random_field(128), random_field(128, seed=1)
    ref = propagate.focus(E, Xs, Ys, u, u, LAM, F, slm_distance)
    assert np.allclose(mft.focus(E), ref, rtol=0, atol=1e-12 * np.abs(ref).max())
    ref = propagate.focus_inverse(G, Xs, Ys, u, u, LAM, F, slm_distance)
    assert np.allclose(mft.focus_inverse(G), ref, rtol=0, atol=1e-12 * np.abs(ref).max())


def test_matrix_ft_on_a_rectangular_slm_and_window():
    """A rectangular SLM is the square one with rows of zeros, and a rectangular window is a crop of its focal grid."""
    Xs, Ys = slm_grid(n=128, pitch=PITCH)
    Yr, _ = slm_grid(n=96, pitch=PITCH)
    assert np.array_equal(Yr, Ys[16:112])
    u, _ = focus_grid(Xs, Ys, LAM, F)
    E = random_field(128)[16:112]
    square = np.zeros((128, 128), complex)
    square[16:112] = E
    ref = propagate.focus(square, Xs, Ys, u, u, LAM, F, 0.12)[40:70, 10:100]
    G = propagate.MatrixFourierTransform(Xs, Yr, u[10:100], u[40:70], LAM, F, 0.12).focus(E)
    assert np.allclose(G, ref, rtol=0, atol=1e-12 * np.abs(ref).max())


def test_matrix_ft_samples_the_focus_finely(E):
    """Samples of 1 µm, 25 times finer than focus_grid, against the analytic beam."""
    u, v = np.arange(-300, 301) * 1e-6, np.arange(-100, 201) * 1e-6
    G = propagate.MatrixFourierTransform(X, Y, u, v, LAM, F, 0.12).focus(E)
    ref = analytic(u, v, 0.0, 0.12)
    assert np.allclose(G, ref, rtol=0, atol=1e-11 * np.abs(ref).max())


def test_matrix_ft_inverse_is_the_adjoint_of_focus():
    Xs, _ = slm_grid(n=64, pitch=PITCH)
    Yr, _ = slm_grid(n=48, pitch=PITCH)
    u, v = np.linspace(-1e-3, 1e-3, 37), np.linspace(-0.5e-3, 0.7e-3, 29)
    mft = propagate.MatrixFourierTransform(Xs, Yr, u, v, LAM, F, 0.12)
    E, g = random_field(64)[:48], random_field(37, seed=1)[:29]
    lhs = np.vdot(g, mft.focus(E))
    rhs = PITCH**2 / ((u[1] - u[0]) * (v[1] - v[0])) * np.vdot(mft.focus_inverse(g), E)
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)


def test_matrix_ft_round_trip_keeps_the_field_and_its_power():
    """A beam whose focus fits in a window sampled every λf/(n·pitch) or finer comes back whole."""
    Xs, _ = slm_grid(n=128, pitch=PITCH)
    Yr, _ = slm_grid(n=96, pitch=PITCH)
    w = 80e-6  # SLM edge at 4.8w
    w0, du = LAM * F / (np.pi * w), LAM * F / (128 * PITCH)
    u, v = np.arange(-6 * w0, 6 * w0, du), np.arange(-6 * w0, 6 * w0, du / 2)
    mft = propagate.MatrixFourierTransform(Xs, Yr, u, v, LAM, F, 0.12)
    E = slm_field(intensity.gaussian(Xs, Yr, w), 0)
    G = mft.focus(E)
    assert np.isclose(np.sum(np.abs(G) ** 2) * du * du / 2, np.sum(np.abs(E) ** 2) * PITCH**2, rtol=1e-10)
    assert np.allclose(mft.focus_inverse(G), E, rtol=0, atol=1e-10 * np.abs(E).max())


def test_matrix_ft_complex64(E):
    u = np.arange(-100, 101) * 1e-6
    mft = propagate.MatrixFourierTransform(X, Y, u, u, LAM, F, 0.12)
    G, ref = mft.focus(E.astype(np.complex64)), mft.focus(E)
    assert G.dtype == np.complex64 and mft.focus_inverse(G).dtype == np.complex64 and ref.dtype == np.complex128
    assert np.abs(G - ref).max() < 1e-5 * np.abs(ref).max()
