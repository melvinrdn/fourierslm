import numpy as np
import pytest

from fourierslm import focus_grid, intensity, phase, propagate, retrieval, slm_field, slm_grid

LAM, F, PITCH = 1030e-9, 0.2, 8e-6
X, Y = slm_grid(n=512, pitch=PITCH)


def test_lens_sign():
    """A converging lens delays the edge, −k r²/(2f)."""
    p = phase.lens(X, Y, LAM, F, center=(1e-4, 0.0))
    assert p.shape == (512, 512)
    assert np.isclose(p[256, 256 + 100], -np.pi / (LAM * F) * (100 * PITCH - 1e-4) ** 2)


@pytest.mark.parametrize(("azimuth", "axis"), [(0.0, "x"), (np.pi / 2, "y")])
def test_grating_steers_the_focus(azimuth, axis):
    angle = 2e-4
    E = slm_field(intensity.gaussian(X, Y, 0.4e-3), phase.grating(X, Y, LAM, angle, azimuth))
    x, y = focus_grid(X, Y, LAM, F)
    I = np.abs(propagate.focus(E, X, Y, x, y, LAM, F)) ** 2
    centroid = np.sum(I * (x[None, :] if axis == "x" else y[:, None])) / I.sum()
    assert np.isclose(centroid, F * np.sin(angle), rtol=1e-3)


def test_vortex_winds_once_per_charge():
    p = phase.vortex(X, Y, 3)
    t = np.linspace(0, 2 * np.pi, 400)
    ring = p[(256 + 50 * np.sin(t)).astype(int), (256 + 50 * np.cos(t)).astype(int)]
    assert np.isclose(np.sum(np.angle(np.exp(1j * np.diff(ring)))), 6 * np.pi)


def test_vortex_rotation_moves_the_step():
    p = phase.vortex(X, Y, 0.5, rotation=np.pi / 2)
    assert np.isclose(p[256 - 50, 256], 0.5 * np.pi, atol=1e-12) or np.isclose(p[256 - 50, 256], -0.5 * np.pi)
    assert np.isclose(p[256 + 50, 256], 0.0, atol=1e-12)


def test_axicon():
    p = phase.axicon(X, Y, LAM, 1e-3)
    assert np.isclose(p[256 + 30, 256 - 40], -2 * np.pi / LAM * np.sin(1e-3) * 50 * PITCH)


def test_binary():
    p = phase.binary(X, Y, period=10 * PITCH, depth=2.0)
    assert set(np.unique(p)) == {0.0, 2.0}
    assert np.array_equal(p[0, 256:266], [0, 0, 0, 0, 0, 2, 2, 2, 2, 2])
    assert np.array_equal(phase.binary(X, Y, 10 * PITCH, azimuth=np.pi / 2), phase.binary(X, Y, 10 * PITCH).T)


def test_radial_step():
    p = phase.radial_step(X, Y, 20 * PITCH, inner=1.0, outer=3.0)
    assert p[256, 256 + 20] == 1.0 and p[256, 256 + 21] == 3.0


def test_wrap():
    p = phase.wrap(np.array([-0.5, 0.0, 2 * np.pi, 7.0]))
    assert np.allclose(p, [2 * np.pi - 0.5, 0.0, 0.0, 7.0 - 2 * np.pi])


def test_quantize():
    p = phase.quantize(np.linspace(-10, 10, 10001), bits=3)
    assert np.allclose(np.unique(p), 2 * np.pi / 8 * np.arange(8))
    assert phase.quantize(np.array([2 * np.pi - 1e-3]), bits=8)[0] == 0.0


def test_multiplex_shares_follow_the_square_root_of_the_powers():
    p = phase.multiplex(X, Y, [0.0, 1.0, 2.0], powers=[1, 4, 0], seed=3)  # patches of one pixel
    assert set(np.unique(p)) == {0.0, 1.0}
    assert np.isclose(np.mean(p == 1.0), 2 / 3, atol=0.01)
    with pytest.raises(ValueError, match="power"):
        phase.multiplex(X, Y, [0.0, 1.0], powers=[1, -1])


def test_multiplex_gives_each_focus_its_power():
    angle = 3e-3  # foci at ±0.6 mm, 15 waists apart
    patterns = [phase.grating(X, Y, LAM, angle, azimuth) for azimuth in (0.0, np.pi)]
    p = phase.multiplex(X, Y, patterns, powers=[1, 3], seed=1)
    x, y = focus_grid(X, Y, LAM, F)
    I = np.abs(propagate.focus(slm_field(intensity.gaussian(X, Y, 0.8e-3), p), X, Y, x, y, LAM, F)) ** 2
    spot = [I[np.ix_(np.abs(y) < 0.25e-3, np.abs(x - s * F * np.sin(angle)) < 0.25e-3)].sum() for s in (1, -1)]
    assert np.isclose(spot[1] / spot[0], 3, rtol=0.1)


def test_multiplex_grid_turns_with_its_draws():
    """Turned by 90°, the patches keep their patterns, so the map turns with them."""
    c = np.arange(-20, 20) + 0.5  # maps onto itself when turned by 90°, with no pixel on an edge of a patch
    m0 = phase.multiplex(c, c, [0.0, 1.0, 2.0], patch=4.0, seed=2)
    assert np.array_equal(
        phase.multiplex(c, c, [0.0, 1.0, 2.0], patch=4.0, rotation=np.pi / 2, seed=2), np.rot90(m0, -1)
    )


def test_multiplex_mean_is_the_mean_transmission():
    t = np.exp(1j * phase.multiplex(X, Y, [0.0, np.pi / 2], [1, 4], seed=5))
    assert np.isclose(phase.multiplex_mean([0.0, np.pi / 2], [1, 4]), (1 + 2j) / 3)
    assert np.isclose(t.mean(), (1 + 2j) / 3, atol=0.01)


def test_double_phase_makes_the_wanted_field_at_the_focus():
    beam = intensity.gaussian(X, Y, 0.8e-3)
    envelope = np.exp(-(X[None, :] ** 2 + Y[:, None] ** 2) / 0.3e-3**2)
    wanted = 5 * np.sqrt(beam) * envelope * np.exp(1j * phase.vortex(X, Y, 2))  # any scale
    p = phase.double_phase(wanted, beam, cell=2)  # orders 6.4 mm off axis
    x, y = focus_grid(X, Y, LAM, F, window=2e-3)
    made = propagate.focus(slm_field(beam, p), X, Y, x, y, LAM, F)
    assert retrieval.complex_fidelity(made, propagate.focus(wanted, X, Y, x, y, LAM, F)) > 0.99
